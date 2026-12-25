"""Stage 15 Training & Paired Model Ablations for DuplexVision and FastSpeculativePlanner."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from time import perf_counter as now
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import (
    ACTION_INDEX,
    ACTIONS,
    APP_CODES,
    APP_NAMES,
    APP_TO_TARGET,
    ARENA_H,
    ARENA_W,
    DATASET_DIR,
    FOREGROUND_APPS,
    OUT,
    ROOT,
    STATES,
    TARGETS,
    TARGET_INDEX,
    VERDICTS,
)
from .fast_planner import (
    DEFAULT_CHAR_LIST,
    MAX_STEPS,
    NUM_STEP_CLASSES,
    STEP_TO_ID,
    CharTokenizer,
    FastSpeculativePlanner,
    FastSpeculativePlannerModel,
    extract_structured_args,
    steps_to_canonical,
    stream_qwen_plan,
)
from .model import (
    EMBED_DIM,
    GRID_H,
    GRID_W,
    HALF_STRIDE,
    HIDDEN_DIM,
    NUM_APPS,
    NUM_FG,
    NUM_STATES,
    NUM_TARGETS,
    OFFSET_SCALE,
    STRIDE,
    DuplexVision,
    ReceiptNet,
    SpatialBackbone,
    TemporalTracker,
    TransitionVerifier,
    VisualMemoryGate,
    build_transition_feature_vector,
    compute_local_roi_diff,
    prepare_receipt_pair,
)

REPORT_PATH = ROOT / "research" / "duplex_training.json"

# ---------------------------------------------------------------------------
# Strict Train / Calibration / Unseen-OOD Holdout Synthetic Prompt Generators
# ZERO evaluation prompts from evaluate.py are included here.
# ---------------------------------------------------------------------------

_TRAIN_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "notepad": ("记事本", "文本", "文档"),
    "notes": ("便签", "备忘", "笔记"),
    "calc": ("计算器", "算盘"),
    "settings": ("设置", "控制面板", "选项"),
    "files": ("云盘", "文件", "网盘"),
    "calendar": ("日历", "日程"),
    "mail": ("邮件", "邮箱"),
    "terminal": ("终端", "命令行"),
}

_HOLDOUT_ONLY_ALIASES: dict[str, tuple[str, ...]] = {
    "notepad": ("记事本", "文档"),
    "notes": ("便签", "备忘录"),
    "calc": ("计算器",),
    "settings": ("设置", "偏好设置"),
    "files": ("云盘", "资料库"),
    "calendar": ("日历", "排期"),
    "mail": ("邮件", "收件箱"),
    "terminal": ("终端", "控制台"),
}

_TOGGLE_PHRASES_TRAIN: tuple[tuple[str, str], ...] = (
    ("同步开关", "同步开关"),
    ("云同步", "同步开关"),
    ("同步", "同步开关"),
    ("提醒开关", "提醒开关"),
    ("消息提醒", "提醒开关"),
    ("通知", "提醒开关"),
    ("加速开关", "加速开关"),
    ("性能加速", "加速开关"),
    ("极速模式", "加速开关"),
)


def _encode_target_steps(canonical: str) -> list[int]:
    if not canonical or canonical == "-":
        return [STEP_TO_ID["停止"]] + [0] * (MAX_STEPS - 1)
    parts = [p.strip() for p in canonical.split("|") if p.strip()]
    ids = [STEP_TO_ID[p] for p in parts[:MAX_STEPS]]
    if len(ids) < MAX_STEPS:
        ids.append(0)  # <EOS>
    while len(ids) < MAX_STEPS:
        ids.append(0)
    return ids


def _sample_payload(rng: random.Random) -> str:
    samples = (
        "周四下午复盘",
        "订单 B-204 已核对",
        "构建版本 3.8",
        "不要点设置草稿",
        "联系财务确认预算",
        "测试编号 917",
        "周五 16:00 评审",
        "归档清单 A12",
    )
    return rng.choice(samples)


def _sample_expr(rng: random.Random) -> str:
    a = rng.randint(2, 98)
    b = rng.randint(2, 49)
    op = rng.choice(("+", "-", "*", "×"))
    tail = "=" if rng.random() < 0.6 else ""
    return f"{a}{op}{b}{tail}"


def _sample_pct(rng: random.Random) -> int:
    return rng.choice((15, 25, 30, 35, 40, 45, 55, 60, 65, 70, 75, 80, 85, 90))


def build_planner_datasets() -> dict[str, list[dict[str, Any]]]:
    """Generate strictly disjoint train, calibration (in-domain + OOD), seen-style holdout, and unseen-OOD holdout."""
    rng_train = random.Random(1501)
    apps = list(APP_CODES)

    def pick_alias(code: str, table: dict[str, tuple[str, ...]], r: random.Random) -> str:
        return r.choice(table[code])

    def canonical_of(code: str) -> str:
        return APP_NAMES[code]

    train_rows: list[dict[str, Any]] = []
    train_verbs = ("打开", "进入", "查看", "切换到", "点击", "去", "看")
    train_prefixes = ("", "请", "帮我", "现在", "麻烦")
    train_joins = ("，再", "，然后", "，接着", "，随后", "，最后")
    rev_cues = ("不对，改成", "算了，改为", "等等，换成", "不对改成", "算了改为", "取消前面的，只")
    neg_cues = ("不要点", "别打开", "不要进入", "跳过", "别点")

    # 1. Multi-step navigation (1..4 steps, including `常用` recall)
    for _ in range(820):
        k = rng_train.choices((1, 2, 3, 4), weights=(0.24, 0.40, 0.28, 0.08))[0]
        seq_codes = [rng_train.choice(apps + ["recall"]) for _ in range(k)]
        clauses = []
        canon_tokens = []
        for idx, c in enumerate(seq_codes):
            v = rng_train.choice(train_verbs)
            if c == "recall":
                label = rng_train.choice(("常用", "常用应用", "常用工具", "常用项", "默认工具"))
                canon_tokens.append("常用")
            else:
                label = pick_alias(c, _TRAIN_APP_ALIASES, rng_train)
                canon_tokens.append(canonical_of(c))
            head = "先" if (idx == 0 and k > 1 and rng_train.random() < 0.7) else ""
            clauses.append(f"{head}{v}{label}")
        body = clauses[0]
        for cl in clauses[1:]:
            body += rng_train.choice(train_joins) + cl
        prompt = rng_train.choice(train_prefixes) + body
        train_rows.append({"prompt": prompt, "canonical": "|".join(canon_tokens), "ood": False})

    # 2. Editor writing (Notepad & Notes + standalone write)
    write_verbs = ("输入", "记录", "写下", "写入", "填写", "保存便签")
    for _ in range(440):
        ed_code = rng_train.choice(("notepad", "notes"))
        ed_name = pick_alias(ed_code, _TRAIN_APP_ALIASES, rng_train)
        wv = rng_train.choice(write_verbs)
        payload = _sample_payload(rng_train)
        suffix = rng_train.choice(("", "并保存", "，然后保存"))
        if rng_train.random() < 0.35:
            first_app = rng_train.choice([a for a in apps if a != ed_code])
            first_name = pick_alias(first_app, _TRAIN_APP_ALIASES, rng_train)
            prompt = (
                f"{rng_train.choice(train_prefixes)}先{rng_train.choice(train_verbs)}{first_name}"
                f"{rng_train.choice(train_joins)}{rng_train.choice(train_verbs)}{ed_name}，{wv}「{payload}」{suffix}"
            )
            canon = f"{canonical_of(first_app)}|{canonical_of(ed_code)}|写入"
        elif rng_train.random() < 0.14:
            prompt = f"{rng_train.choice(train_prefixes)}直接{wv}「{payload}」{suffix}"
            canon = "写入"
        else:
            prompt = (
                f"{rng_train.choice(train_prefixes)}{rng_train.choice(train_verbs)}{ed_name}，"
                f"{wv}「{payload}」{suffix}"
            )
            canon = f"{canonical_of(ed_code)}|写入"
        train_rows.append({"prompt": prompt, "canonical": canon, "ood": False})

    # 3. Calculator expressions & Slider drags & Settings toggles
    for _ in range(480):
        mode = rng_train.choice(("calc", "slider", "toggle"))
        if mode == "calc":
            cname = pick_alias("calc", _TRAIN_APP_ALIASES, rng_train)
            expr = _sample_expr(rng_train)
            cv = rng_train.choice(("计算", "算一下", "输入算式", "求值", "输入"))
            if rng_train.random() < 0.25:
                pre = rng_train.choice([a for a in apps if a != "calc"])
                pname = pick_alias(pre, _TRAIN_APP_ALIASES, rng_train)
                prompt = f"先{rng_train.choice(train_verbs)}{pname}，再打开{cname}{cv} {expr}"
                canon = f"{canonical_of(pre)}|计算器|计算"
            else:
                prompt = f"{rng_train.choice(train_prefixes)}{rng_train.choice(train_verbs)}{cname}，{cv} {expr}"
                canon = "计算器|计算"
        elif mode == "slider":
            pct = _sample_pct(rng_train)
            sv = rng_train.choice(("把滑块拖到", "将滑块调到", "把滑动条拉到", "将进度条设为", "滑块移到"))
            host = rng_train.choice(("calc", "settings", "none"))
            if host == "none":
                prompt = f"{rng_train.choice(train_prefixes)}{sv} {pct}%"
                canon = "滑块"
            else:
                hname = pick_alias(host, _TRAIN_APP_ALIASES, rng_train)
                prompt = f"{rng_train.choice(train_verbs)}{hname}，{sv} {pct}%"
                canon = f"{canonical_of(host)}|滑块"
        else:
            phrase, tok = rng_train.choice(_TOGGLE_PHRASES_TRAIN)
            tv = rng_train.choice(("点击", "开启", "切换", "打开", "点一下"))
            sname = pick_alias("settings", _TRAIN_APP_ALIASES, rng_train)
            if rng_train.random() < 0.8:
                prompt = f"{rng_train.choice(train_prefixes)}{rng_train.choice(train_verbs)}{sname}，{tv}{phrase}"
                canon = f"设置|{tok}"
            else:
                prompt = f"{rng_train.choice(train_prefixes)}{tv}{phrase}"
                canon = tok
        train_rows.append({"prompt": prompt, "canonical": canon, "ood": False})

    # 4. Mid-sentence self-correction (`改口`)
    for _ in range(440):
        old_a = rng_train.choice(apps)
        new_a = rng_train.choice([a for a in apps if a != old_a])
        cue = rng_train.choice(rev_cues)
        old_clause = f"先{rng_train.choice(train_verbs)}{pick_alias(old_a, _TRAIN_APP_ALIASES, rng_train)}"
        if rng_train.random() < 0.35:
            old_b = rng_train.choice([a for a in apps if a not in (old_a, new_a)])
            old_clause += f"再去{pick_alias(old_b, _TRAIN_APP_ALIASES, rng_train)}"
        sub_kind = rng_train.choice(("open", "open2", "write", "calc", "slider"))
        new_name = pick_alias(new_a, _TRAIN_APP_ALIASES, rng_train)
        if sub_kind == "open":
            new_clause = f"{rng_train.choice(train_verbs)}{new_name}"
            canon = canonical_of(new_a)
        elif sub_kind == "open2":
            new_b = rng_train.choice([a for a in apps if a != new_a])
            new_clause = (
                f"{rng_train.choice(train_verbs)}{new_name}，"
                f"再{rng_train.choice(train_verbs)}{pick_alias(new_b, _TRAIN_APP_ALIASES, rng_train)}"
            )
            canon = f"{canonical_of(new_a)}|{canonical_of(new_b)}"
        elif sub_kind == "write":
            ed = rng_train.choice(("notepad", "notes"))
            ed_n = pick_alias(ed, _TRAIN_APP_ALIASES, rng_train)
            pl = _sample_payload(rng_train)
            if rng_train.random() < 0.4:
                old_clause += f"记录「{_sample_payload(rng_train)}」"
            new_clause = f"打开{ed_n}，{rng_train.choice(write_verbs)}「{pl}」"
            canon = f"{canonical_of(ed)}|写入"
        elif sub_kind == "calc":
            expr = _sample_expr(rng_train)
            new_clause = f"打开{pick_alias('calc', _TRAIN_APP_ALIASES, rng_train)}，计算 {expr}"
            canon = "计算器|计算"
        else:
            pct = _sample_pct(rng_train)
            new_clause = f"打开{pick_alias('settings', _TRAIN_APP_ALIASES, rng_train)}，把滑块拖到 {pct}%"
            canon = "设置|滑块"
        prompt = f"{old_clause}，{cue}{new_clause}"
        train_rows.append({"prompt": prompt, "canonical": canon, "ood": False})

    # 5. Negation (`不要点...`)
    for _ in range(320):
        neg_a = rng_train.choice(apps)
        pos_a = rng_train.choice([a for a in apps if a != neg_a])
        nc = rng_train.choice(neg_cues)
        neg_name = pick_alias(neg_a, _TRAIN_APP_ALIASES, rng_train)
        pos_name = pick_alias(pos_a, _TRAIN_APP_ALIASES, rng_train)
        if rng_train.random() < 0.55:
            prompt = f"{nc}{neg_name}，{rng_train.choice(train_verbs)}{pos_name}"
            canon = canonical_of(pos_a)
        else:
            pos_b = rng_train.choice([a for a in apps if a not in (neg_a, pos_a)])
            pos_b_name = pick_alias(pos_b, _TRAIN_APP_ALIASES, rng_train)
            prompt = (
                f"先{rng_train.choice(train_verbs)}{pos_name}，{nc}{neg_name}，"
                f"再{rng_train.choice(train_verbs)}{pos_b_name}"
            )
            canon = f"{canonical_of(pos_a)}|{canonical_of(pos_b)}"
        train_rows.append({"prompt": prompt, "canonical": canon, "ood": False})

    # 6. Visual memory write vs negative retention
    mem_pos_templates = (
        "把刚才打开的窗口设为常用",
        "把刚才的工具设成常用项",
        "@记住现在这个应用",
        "@设为常用",
        "将当前打开的工具设为默认工具",
        "不要保留旧的常用项，换成刚才这个",
        "旧的常用设置作废，改记现在这个窗口",
        "用刚打开的应用覆盖原来的常用项",
        "不再保留以前的默认工具，记住当前这个",
    )
    mem_neg_templates = (
        "不要覆盖常用项",
        "别把刚才打开的工具设为常用",
        "不要替换原来的常用设置",
        "保留之前的常用项，这个不用记",
        "维持原有的默认工具，不修改常用项",
        "别用当前窗口覆盖旧的常用应用",
        "继续用原来的常用工具，不要记住这个",
        "只是随便看看，不要更新常用项",
    )
    for _ in range(300):
        kind = rng_train.choice(("pos_only", "app_and_pos", "neg_only"))
        if kind == "pos_only":
            prompt = rng_train.choice(train_prefixes) + rng_train.choice(mem_pos_templates)
            canon = "记住常用"
        elif kind == "app_and_pos":
            ac = rng_train.choice(apps)
            an = pick_alias(ac, _TRAIN_APP_ALIASES, rng_train)
            tail = rng_train.choice(("并设为常用", "，然后设为常用项", "，并记为默认工具"))
            prompt = f"{rng_train.choice(train_prefixes)}{rng_train.choice(train_verbs)}{an}{tail}"
            canon = f"{canonical_of(ac)}|记住常用"
        else:
            prompt = rng_train.choice(train_prefixes) + rng_train.choice(mem_neg_templates)
            canon = "保留常用"
        train_rows.append({"prompt": prompt, "canonical": canon, "ood": False})

    rng_train.shuffle(train_rows)

    # -----------------------------------------------------------------------
    # Disjoint Calibration Split (320 in-domain + 160 OOD/ambiguous/unsupported)
    # -----------------------------------------------------------------------
    rng_cal = random.Random(2602)
    calib_rows: list[dict[str, Any]] = []
    cal_verbs = ("启动", "前往", "浏览", "打开", "切到")
    for _ in range(320):
        cat = rng_cal.choice(("nav", "write", "calc", "slider", "rev", "mem_pos", "mem_neg"))
        if cat == "nav":
            a1, a2 = rng_cal.sample(apps, 2)
            prompt = f"劳驾先{rng_cal.choice(cal_verbs)}{APP_NAMES[a1]}，之后再去{APP_NAMES[a2]}"
            canon = f"{APP_NAMES[a1]}|{APP_NAMES[a2]}"
        elif cat == "write":
            ed = rng_cal.choice(("notepad", "notes"))
            pl = _sample_payload(rng_cal)
            prompt = f"请{rng_cal.choice(cal_verbs)}{APP_NAMES[ed]}，写上「{pl}」"
            canon = f"{APP_NAMES[ed]}|写入"
        elif cat == "calc":
            expr = _sample_expr(rng_cal)
            prompt = f"请启动计算器帮忙算 {expr}"
            canon = "计算器|计算"
        elif cat == "slider":
            pct = _sample_pct(rng_cal)
            prompt = f"切到设置界面，把滑块调至 {pct}%"
            canon = "设置|滑块"
        elif cat == "rev":
            a1, a2 = rng_cal.sample(apps, 2)
            prompt = f"先浏览{APP_NAMES[a1]}，反悔了，改成打开{APP_NAMES[a2]}"
            canon = APP_NAMES[a2]
        elif cat == "mem_pos":
            prompt = rng_cal.choice(
                (
                    "把刚刚点开的软件记成常用",
                    "放弃旧记录，把眼前这个设为常用项",
                    "@把当前窗口设为默认入口",
                )
            )
            canon = "记住常用"
        else:
            prompt = rng_cal.choice(
                (
                    "千万别改我的常用项，保留以前那个",
                    "不要记刚才点的窗口，继续维持旧设置",
                    "别动原先的默认工具",
                )
            )
            canon = "保留常用"
        calib_rows.append({"prompt": prompt, "canonical": canon, "ood": False})

    ood_templates = (
        ("帮我打开Photoshop把这张海报调亮一点并导出PNG", "-"),
        ("启动微信给研发群发一条通知说明天放假", "-"),
        ("打开浏览器搜索一下今天北京的空气质量和最高气温", "-"),
        ("去Excel电子表格里把第三列按销售额降序排列", "-"),
        ("打开网易云音乐播放一首轻柔的钢琴曲", "-"),
        ("帮我清理一下C盘回收站然后重启电脑", "-"),
        ("启动任务管理器杀掉占用内存最高的进程", "-"),
        ("打开画图工具在画布中央画一个红色的五角星", "-"),
        ("帮我连接公司的VPN并远程桌面登录服务器", "-"),
        ("打开摄像头拍一张自拍保存到桌面上", "-"),
        ("去Word文档里把第二段标题改成黑体加粗", "-"),
        ("打开PowerPoint新建三页季度总结幻灯片", "-"),
        ("帮我查询一下显卡当前的温度和风扇转速", "-"),
        ("把系统分辨率修改为2560乘1440并开启HDR", "-"),
        ("打开蓝牙连接我的无线降噪耳机", "-"),
        ("去应用商店下载安装最新版的压缩软件", "-"),
    )
    ood_colloquial = (
        ("我待会儿有个跨部门碰头会，麻烦先瞄一眼排期表再去收件箱瞧瞧", "日历|邮件"),
        ("手头有笔报销账目得核实一下 36+48= ，帮忙唤出算账的小工具", "计算器|计算"),
        ("把刚才瞧过的那个窗口固定成我顺手爱用的首选吧", "记住常用"),
        ("方才只是随手乱翻了一下，可别把我之前存好的老习惯给冲掉了", "保留常用"),
        ("原本想翻翻资料库的，转念一想还是先去备忘录里记一笔「下午寄快递」吧", "便签|写入"),
        ("把偏好设置面板唤出来，顺手把云端数据自动同步的开关扳一下", "设置|同步开关"),
        ("先别管命令行黑框了，帮我去文档编辑器里落几行字「架构评审通过」", "记事本|写入"),
        ("打开性能控制页，把那个百分比拉杆往右推到 75% 的刻度", "设置|滑块"),
    )
    for i in range(160):
        if i % 2 == 0:
            p, c = ood_templates[i % len(ood_templates)]
            p = f"{p}（批次{i // len(ood_templates) + 1}）" if i >= len(ood_templates) else p
            calib_rows.append({"prompt": p, "canonical": c, "ood": True,
                               "family": f"ood_template_{i % len(ood_templates)}"})
        else:
            p, c = ood_colloquial[(i // 2) % len(ood_colloquial)]
            if i // 2 >= len(ood_colloquial):
                p = "麻烦您，" + p
            calib_rows.append({"prompt": p, "canonical": c, "ood": True,
                               "family": f"ood_colloquial_{(i // 2) % len(ood_colloquial)}"})

    # Additional fixed, independent calibration navigation families. These
    # are chosen before any retraining; the existing holdout is not retuned.
    extra_rng = random.Random(351501)
    extra_templates = (
        "\u8bf7\u4f9d\u6b21\u8bbf\u95ee{a}\u548c{b}\u3002",
        "\u5148\u5230{a}\u67e5\u770b\uff0c\u7136\u540e\u5207\u6362\u5230{b}\u3002",
        "\u628a{a}\u653e\u5230\u524d\u53f0\uff0c\u968f\u540e\u8f6c\u5230{b}\u3002",
        "\u6211\u60f3\u5148\u7528{a}\uff0c\u518d\u8fdb\u5165{b}\u3002",
        "\u5b8c\u6210{a}\u7684\u6253\u5f00\u540e\u4e0b\u4e00\u9879\u662f{b}\u3002",
        "\u8bf7\u5207\u6362\u5de5\u5177\uff1a{a}\u5728\u524d\uff0c{b}\u5728\u540e\u3002",
    )
    pairs = [(a, b) for a in apps for b in apps if a != b]
    for family_id, template in enumerate(extra_templates):
        for a, b in extra_rng.sample(pairs, 40):
            calib_rows.append({"prompt": template.format(a=APP_NAMES[a], b=APP_NAMES[b]),
                               "canonical": f"{APP_NAMES[a]}|{APP_NAMES[b]}", "ood": False,
                               "family": f"extra_nav_{family_id}"})

    # -----------------------------------------------------------------------
    # Strictly Unseen Holdouts for Reporting (Zero overlap with Train/Calib)
    # -----------------------------------------------------------------------
    rng_hold = random.Random(3703)
    seen_holdout: list[dict[str, Any]] = []
    for _ in range(160):
        cat = rng_hold.choice(("nav", "write", "calc", "slider", "toggle", "rev", "neg", "mem"))
        if cat == "nav":
            seq = rng_hold.sample(apps, rng_hold.choice((2, 3)))
            names = [pick_alias(a, _HOLDOUT_ONLY_ALIASES, rng_hold) for a in seq]
            prompt = "先打开" + names[0] + "".join(f"，再去{n}" for n in names[1:])
            canon = "|".join(APP_NAMES[a] for a in seq)
        elif cat == "write":
            ed = rng_hold.choice(("notepad", "notes"))
            pl = f"验收记录 {rng_hold.randint(10, 99)}"
            prompt = f"先进入{pick_alias(ed, _HOLDOUT_ONLY_ALIASES, rng_hold)}，记录「{pl}」并保存"
            canon = f"{APP_NAMES[ed]}|写入"
        elif cat == "calc":
            a, b = rng_hold.randint(11, 89), rng_hold.randint(3, 29)
            op = rng_hold.choice(("+", "-", "*"))
            prompt = f"打开计算器，计算 {a}{op}{b}="
            canon = "计算器|计算"
        elif cat == "slider":
            pct = rng_hold.choice((20, 50, 65, 80))
            prompt = f"打开设置，把滑块拖到 {pct}%"
            canon = "设置|滑块"
        elif cat == "toggle":
            phrase, tok = rng_hold.choice(_TOGGLE_PHRASES_TRAIN)
            prompt = f"进入设置，点击{phrase}"
            canon = f"设置|{tok}"
        elif cat == "rev":
            a1, a2 = rng_hold.sample(apps, 2)
            prompt = f"先打开{APP_NAMES[a1]}，算了，改成打开{APP_NAMES[a2]}"
            canon = APP_NAMES[a2]
        elif cat == "neg":
            a1, a2 = rng_hold.sample(apps, 2)
            prompt = f"不要点{APP_NAMES[a1]}，去打开{APP_NAMES[a2]}"
            canon = APP_NAMES[a2]
        else:
            if rng_hold.random() < 0.5:
                prompt = "把刚才打开的窗口设为常用"
                canon = "记住常用"
            else:
                prompt = "不要覆盖常用项"
                canon = "保留常用"
        seen_holdout.append({"prompt": prompt, "canonical": canon, "ood": False})

    # Strictly Unseen OOD Natural-Language Phrasings (idiomatic, indirect, novel lexical phrasing & unsupported OOD)
    unseen_ood_base: list[tuple[str, str]] = [
        ("劳驾帮我把排期表调出来瞧一眼，完事儿再切去收件箱看看", "日历|邮件"),
        ("我记性不好，帮忙唤出备忘小本子把「明早九点交周报」落上去", "便签|写入"),
        ("手头正好有笔乘法账 14*6= 要核对，帮我把算账工具叫出来算一下", "计算器|计算"),
        ("本来打算翻一翻资料库的，仔细想想还是甭去了，直接切去控制台吧", "终端"),
        ("千万别碰偏好设置那一栏，径直帮我把文档窗口唤出来就行", "记事本"),
        ("刚刚点开的那个界面用着真顺手，以后我的默认首选就认准它啦", "记住常用"),
        ("方才只是顺手点开瞧个新鲜，可千万别替换我以前定好的常用工具", "保留常用"),
        ("先把我平时存好的那个默认软件唤出来，回头再瞄一眼日程安排", "常用|日历"),
        ("帮忙切到偏好设置页，把消息提醒那个拨钮点开，再把拉杆推到 60%", "设置|提醒开关|滑块"),
        ("先打开文档窗口写两句，哎不对我改主意了，换成去算账工具里算 45+27=", "计算器|计算"),
        ("麻烦先去收件箱转一圈，接着把排期表和控制台依次点开瞧瞧", "邮件|日历|终端"),
        ("帮我在文档编辑器里敲入「季度预算定稿 V3」并存盘落袋", "记事本|写入"),
        ("开启偏好设置之后，劳驾把极速性能那一档开关给点亮", "设置|加速开关"),
        ("原本想在备忘录写「旧方案」的，想了想作罢，改去文档里写入「正式版纪要」", "记事本|写入"),
        ("别去动邮箱也别开日历，只帮我把云端资料库调到前台就行", "云盘"),
        ("请帮我启动剪映把刚才录好的屏幕视频剪掉开头五秒钟", "-"),
        ("打开蒸汽平台看看愿望单里的游戏今天有没有打折", "-"),
        ("帮我调出显卡控制面板开启全局光线追踪和帧生成", "-"),
        ("启动杀毒软件对整个D盘做一次深度木马查杀", "-"),
        ("打开地图软件查一下从北京南站到中关村怎么坐地铁最快", "-"),
    ]
    unseen_ood_holdout: list[dict[str, Any]] = []
    polite_wrappers = (
        "{s}",
        "你好，{s}。",
        "有劳了，{s}",
        "现在空的话，{s}！",
        "打扰一下，{s}",
    )
    for w in polite_wrappers:
        for base_p, base_c in unseen_ood_base:
            unseen_ood_holdout.append(
                {
                    "prompt": w.format(s=base_p),
                    "canonical": base_c,
                    "ood": True,
                }
            )

    # Each base OOD utterance represents one independent intent, not five
    # independent tasks just because the surrounding politeness wrapper differs.
    # Holdouts have priority on overlapping normalized prompts; no train or
    # calibration row may share a candidate's masked input representation.
    raw_splits = {
        "train": train_rows,
        "calib": calib_rows,
        "seen_holdout": seen_holdout,
        "unseen_ood_holdout": unseen_ood_holdout[:len(unseen_ood_base)],
    }
    labels_by_key: dict[str, set[tuple[str, bool]]] = {}
    for rows in raw_splits.values():
        for row in rows:
            key = extract_structured_args(row["prompt"])[0].strip()
            labels_by_key.setdefault(key, set()).add((row["canonical"], bool(row["ood"])))
    result: dict[str, list[dict[str, Any]]] = {}
    claimed: set[str] = set()
    for name in ("unseen_ood_holdout", "seen_holdout", "calib", "train"):
        kept = []
        for row in raw_splits[name]:
            key = extract_structured_args(row["prompt"])[0].strip()
            if key in claimed or len(labels_by_key[key]) != 1:
                continue
            claimed.add(key)
            kept.append(row)
        result[name] = kept
    return result


def _pad_token_sequences(seqs: list[list[int]], device: torch.device) -> torch.Tensor:
    max_l = max(len(s) for s in seqs)
    mat = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        mat[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    return mat


def _percentiles_ms(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def partition_calibration_groups(rows: list[dict[str, Any]], seed: int
                                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep all perturbations of a generator base intent on exactly one side."""
    rng = random.Random(seed + 101)
    fit: list[dict[str, Any]] = []
    threshold: list[dict[str, Any]] = []
    for ood in (False, True):
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if bool(row["ood"]) != ood:
                continue
            key = str(row.get("family") or extract_structured_args(row["prompt"])[0].strip())
            groups.setdefault(key, []).append(row)
        keys = list(sorted(groups))
        rng.shuffle(keys)
        # Each OOD base template is a single independent intent. Keep its
        # first variant to prevent repeat wrappers inflating precision.
        if ood:
            groups = {k: v[:1] for k, v in groups.items()}
        target_fit = int(sum(map(len, groups.values())) * 0.55)
        size = 0
        for i, key in enumerate(keys):
            group = groups[key]
            if size < target_fit and i < len(keys) - 1:
                fit.extend(group)
                size += len(group)
            else:
                threshold.extend(group)
    return fit, threshold


def calibration_gate_feasibility(in_domain_count: int, min_samples: int = 40,
                                 min_precision: float = 0.985) -> str | None:
    if in_domain_count < int(math.ceil(min_samples * min_precision)):
        return "insufficient independent in-domain inputs for minimum accepted count and precision"
    return None


def select_speculation_threshold(
    scores: list[float],
    correct: list[bool],
    in_domain: list[bool],
    valid: list[bool],
    min_precision: float = 0.985,
    min_coverage: float = 0.70,
    min_samples: int = 40,
) -> float:
    """Calibrate only on disjoint data; 1.01 disables unqualified speculation."""
    if not (len(scores) == len(correct) == len(in_domain) == len(valid)):
        raise ValueError("Calibration record arrays must have equal lengths")
    n_ind = sum(in_domain)
    if calibration_gate_feasibility(n_ind, min_samples, min_precision) is not None:
        return 1.01
    for tau in sorted({max(float(x), 0.0) for x in scores if np.isfinite(x)}):
        ids = [i for i, score in enumerate(scores) if valid[i] and score >= tau]
        if len(ids) < min_samples:
            continue
        precision = sum(correct[i] for i in ids) / len(ids)
        coverage = sum(in_domain[i] for i in ids) / n_ind
        if precision >= min_precision and coverage >= min_coverage:
            return float(tau)
    return 1.01


def train_fast_planner_stage(
    seed: int = 1515, total_steps: int = 1100, use_teacher: bool = True
) -> dict[str, Any]:
    """Distill FastSpeculativePlanner from Qwen3.5-4B hidden representations & plans, calibrate tau, and benchmark."""
    from ..atlas.semantic import Qwen

    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    splits = build_planner_datasets()
    train_rows = splits["train"]
    calib_rows = splits["calib"]
    # Split acceptance-head fitting/temperature and threshold selection.
    # Keep both disjoint from the original unseen holdout.
    fit_rows, threshold_rows = partition_calibration_groups(calib_rows, seed)
    threshold_feasibility = calibration_gate_feasibility(
        sum(not bool(row["ood"]) for row in threshold_rows)
    )
    if threshold_feasibility:
        print("[Planner] Calibration cannot qualify speculation:", threshold_feasibility, flush=True)
    seen_holdout = splits["seen_holdout"]
    unseen_ood = splits["unseen_ood_holdout"]

    if total_steps < 1:
        raise ValueError("Planner steps must be positive")
    # Review all split combinations using the actual masked model input.
    normalized_sets = {
        name: {extract_structured_args(r["prompt"])[0].strip() for r in rows}
        for name, rows in splits.items()
    }
    for name, group in normalized_sets.items():
        assert len(group) == len(splits[name]), f"Duplicate masked prompt in {name}"
        for other, other_group in normalized_sets.items():
            if name != other:
                assert not group.intersection(other_group), f"Model-input leakage {name} -> {other}"

    # Build character vocabulary from training masked prompts + base chars, recording exact training domain_ids
    masked_train = [extract_structured_args(r["prompt"])[0] for r in train_rows]
    all_chars = list(DEFAULT_CHAR_LIST)
    for m in masked_train:
        for ch in m:
            if ch not in all_chars:
                all_chars.append(ch)
    tmp_tok = CharTokenizer(chars=all_chars)
    domain_ids: set[int] = set()
    for m in masked_train:
        ids, _ = tmp_tok.encode(m)
        domain_ids.update(i for i in ids if i >= 3)
    tokenizer = CharTokenizer(chars=all_chars, domain_ids=domain_ids)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_proj: torch.Tensor | None = None
    teacher_extract_s: float | None = None
    qwen_seen: dict[str, Any] | None = None
    qwen_ood: dict[str, Any] | None = None
    if use_teacher:
        print(
            f"[Planner] Loading frozen Qwen3.5-4B teacher ({len(train_rows)} independent input groups)...",
            flush=True,
        )
        qwen = Qwen()
    else:
        print("[Planner] Supervised ablation: no Qwen teacher, no distillation claim.", flush=True)

    if use_teacher:
        # 1) Extract Qwen3.5-4B 7680-d teacher hidden states [layers 12, 22, 31] on masked training prompts
        t_extract0 = now()
        teacher_chunks: list[torch.Tensor] = []
        batch_sz = 64
        for start in range(0, len(masked_train), batch_sz):
            chunk = masked_train[start : start + batch_sz]
            teacher_chunks.append(qwen.text(chunk))
        teacher_raw = torch.cat(teacher_chunks, dim=0).float()  # (N, 7680) on CPU
        teacher_extract_s = round(now() - t_extract0, 2)

        # Top-192 PCA basis of Qwen3.5-4B semantic space
        t_mean = teacher_raw.mean(dim=0, keepdim=True)
        centered = teacher_raw - t_mean
        _, _, v_pca = torch.pca_lowrank(centered, q=192, center=False)
        teacher_proj = F.normalize(centered @ v_pca, dim=-1).to(device)  # (N, 192)
        del teacher_raw, centered, teacher_chunks

        # 2) Benchmark Qwen3.5-4B teacher planning accuracy & latency on seen_holdout + unseen_ood
        print("[Planner] Benchmarking Qwen3.5-4B teacher on seen & strictly unseen OOD holdouts...", flush=True)
        _ = stream_qwen_plan(qwen, "先打开记事本，再打开计算器", streaming=True)  # warm-up

        def eval_qwen_split(rows: list[dict[str, Any]], max_count: int | None = None) -> dict[str, Any]:
            sub = rows if max_count is None else rows[:max_count]
            latencies: list[float] = []
            correct = 0
            preds: list[str] = []
            for r in sub:
                t0 = now()
                try:
                    steps, _, _ = stream_qwen_plan(qwen, r["prompt"], streaming=True)
                    pred_c = steps_to_canonical(steps)
                except ValueError:
                    pred_c = "-"
                latencies.append((now() - t0) * 1000.0)
                preds.append(pred_c)
                if pred_c == r["canonical"]:
                    correct += 1
            return {
                "count": len(sub),
                "accuracy": round(correct / max(1, len(sub)), 4),
                "correct": correct,
                "preds": preds,
                **_percentiles_ms(latencies),
                "latencies": latencies,
            }

        # Evaluate Qwen on 60 seen-style groups and all independent OOD base intents.
        qwen_seen = eval_qwen_split(seen_holdout, max_count=60)
        qwen_ood = eval_qwen_split(unseen_ood, max_count=100)

        # Free Qwen3.5-4B from GPU immediately so training & peer processes have abundant VRAM
        del qwen
        torch.cuda.empty_cache()

    # Re-seed after teacher feature extraction/PCA so the student and batch
    # schedule do not depend on whether teacher generation was performed.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 3) Train the identical student architecture in both ablations.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FastSpeculativePlannerModel(vocab_size=tokenizer.vocab_size).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[Planner] Training FastSpeculativePlannerModel ({param_count:,} params)...", flush=True)

    train_enc = [tokenizer.encode(m) for m in masked_train]
    x_train = _pad_token_sequences([e[0] for e in train_enc], device)
    y_train = torch.tensor(
        [_encode_target_steps(r["canonical"]) for r in train_rows],
        dtype=torch.long,
        device=device,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=3.2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps, eta_min=1.5e-4)

    model.train()
    for step in range(1, total_steps + 1):
        idx = torch.randint(0, len(train_rows), (96,), device=device)
        xb = x_train[idx].clone()
        # Character-level token dropout (4%) for robustness without altering semantics
        if step < 900:
            drop_mask = (torch.rand_like(xb.float()) < 0.03) & xb.gt(2)
            xb = xb.masked_fill(drop_mask, CharTokenizer.UNK_ID)

        out = model.forward_teacher_forced(xb, y_train[idx])
        seq_loss = F.cross_entropy(
            out["logits"].reshape(-1, NUM_STEP_CLASSES),
            y_train[idx].reshape(-1),
            label_smoothing=0.02,
        )
        pred_norm = F.normalize(out["distill_pred"], dim=-1)
        distill_loss = ((1.0 - (pred_norm * teacher_proj[idx]).sum(dim=-1)).mean()
                        if teacher_proj is not None else torch.zeros((), device=device))
        loss = seq_loss + 0.35 * distill_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()
        if step == total_steps or step % max(1, total_steps // 4) == 0:
            print(
                f"  step {step}/{total_steps} | seq_loss={seq_loss.item():.4f} | qwen_distill={distill_loss.item():.4f}",
                flush=True,
            )

    model.eval()

    # 4) Populate latent manifold prototype bank (48 centroids from training sent_repr)
    with torch.no_grad():
        _, train_repr, _ = model.encode(x_train)
        norm_train_repr = F.normalize(train_repr, dim=-1)
        perm = torch.randperm(norm_train_repr.shape[0], device=device)
        protos = norm_train_repr[perm[: model.num_prototypes]].clone()
        # 8 steps of spherical k-means refinement
        for _ in range(8):
            assign = (norm_train_repr @ protos.T).argmax(dim=1)
            for k in range(model.num_prototypes):
                members = norm_train_repr[assign == k]
                if len(members) > 0:
                    protos[k] = F.normalize(members.mean(dim=0), dim=0)
        model.prototype_bank.copy_(protos)
        train_proto_sims = (norm_train_repr @ protos.T).max(dim=1).values
        # Set similarity floor at 2nd percentile of training manifold minus margin
        sim_floor = max(0.35, float(torch.quantile(train_proto_sims, 0.02).item()) - 0.12)
        model.proto_sim_floor.fill_(sim_floor)

    # 5) Post-hoc Temperature Scaling + Calibration Abstention Gate (`accept_head`) on Disjoint `calib_rows`
    masked_cal = [extract_structured_args(r["prompt"])[0] for r in fit_rows]
    cal_enc = [tokenizer.encode(m) for m in masked_cal]
    x_cal = _pad_token_sequences([e[0] for e in cal_enc], device)
    r_cal = torch.tensor([e[1] for e in cal_enc], dtype=torch.float32, device=device)
    y_cal = torch.tensor(
        [_encode_target_steps(r["canonical"]) for r in fit_rows],
        dtype=torch.long,
        device=device,
    )
    is_ood_cal = torch.tensor([bool(r["ood"]) for r in fit_rows], dtype=torch.bool, device=device)

    # Fit temperature T on in-domain calibration logits
    with torch.no_grad():
        cal_tf = model.forward_teacher_forced(x_cal[~is_ood_cal], y_cal[~is_ood_cal])
        cal_logits_ind = cal_tf["logits"].detach()
        cal_targets_ind = y_cal[~is_ood_cal]

    log_temp = nn.Parameter(torch.zeros(1, device=device))
    t_opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=40)

    def _temp_closure() -> torch.Tensor:
        t_opt.zero_grad()
        temp = log_temp.exp().clamp(0.3, 4.0)
        nll = F.cross_entropy(
            (cal_logits_ind / temp).reshape(-1, NUM_STEP_CLASSES),
            cal_targets_ind.reshape(-1),
        )
        nll.backward()
        return nll

    t_opt.step(_temp_closure)
    fitted_temp = float(log_temp.detach().exp().clamp(0.35, 3.0).item())
    model.temperature.fill_(fitted_temp)

    # Train `accept_head` to predict (in-domain AND exact sequence match == True) vs (student error OR OOD)
    with torch.no_grad():
        dec_cal = model.greedy_decode(x_cal, r_cal)
        pred_ids_cal = dec_cal["pred_ids"]
        # Compare predicted sequence against y_cal
        pad_w = pred_ids_cal.shape[1]
        exact_match_cal = (pred_ids_cal == y_cal[:, :pad_w]).all(dim=1)
        if pad_w < MAX_STEPS:
            exact_match_cal = exact_match_cal & (y_cal[:, pad_w:] == 0).all(dim=1)
        accept_target = (exact_match_cal & (~is_ood_cal)).float()

        # Train on the exact runtime gate feature vector, not an entropy proxy.
        sent_cal = dec_cal["sent_repr"]
        n_noise = min(96, len(sent_cal))
        noise_repr = F.normalize(torch.randn_like(sent_cal[:n_noise]), dim=-1) * sent_cal.norm(dim=-1).mean()
        noise_sim = (F.normalize(noise_repr, dim=-1) @ F.normalize(model.prototype_bank, dim=-1).T).max(dim=1).values
        noise_gate_in = torch.cat(
            [
                noise_repr,
                torch.empty(n_noise, 1, device=device).uniform_(0.35, 0.85),
                torch.empty(n_noise, 1, device=device).uniform_(0.20, 0.65),
                noise_sim.unsqueeze(-1),
                torch.empty(n_noise, 1, device=device).uniform_(0.40, 0.85),
            ],
            dim=-1,
        )

        all_gate_x = torch.cat([dec_cal["gate_inputs"], noise_gate_in], dim=0)
        all_gate_y = torch.cat([accept_target, torch.zeros(n_noise, device=device)], dim=0)

    g_opt = torch.optim.AdamW(model.accept_head.parameters(), lr=4e-3, weight_decay=1e-2)
    model.accept_head.train()
    for _ in range(320):
        logits_g = model.accept_head(all_gate_x).squeeze(-1)
        # Weight false-accepts 3x higher so accepted precision exceeds 98%
        weights_g = torch.where(all_gate_y < 0.5, torch.full_like(all_gate_y, 3.0), torch.ones_like(all_gate_y))
        loss_g = F.binary_cross_entropy_with_logits(logits_g, all_gate_y, weight=weights_g)
        g_opt.zero_grad(set_to_none=True)
        loss_g.backward()
        g_opt.step()
    model.eval()

    # Select threshold `tau` on calibration split for >= 98.5% precision on accepted predictions with max coverage
    wrapper = FastSpeculativePlanner(device="cpu")
    wrapper.tokenizer = tokenizer
    wrapper.model = copy.deepcopy(model).cpu().eval()

    cal_confs: list[float] = []
    cal_correct: list[bool] = []
    cal_ood_flags: list[bool] = []
    cal_valid: list[bool] = []
    for row in threshold_rows:
        pred = wrapper.predict(row["prompt"], threshold=0.0)
        cal_confs.append(pred.confidence)
        cal_correct.append(pred.canonical == row["canonical"] and not row["ood"])
        cal_ood_flags.append(bool(row["ood"]))
        cal_valid.append(bool(pred.accepted and pred.steps))

    best_tau = select_speculation_threshold(
        cal_confs, cal_correct, [not x for x in cal_ood_flags], cal_valid
    )

    wrapper.threshold = best_tau
    # Candidate never occupies the runtime path until independently evaluated.
    candidate_path = wrapper.save(OUT / "fast_planner_candidate.pt")

    # 6) Train `VisualMemoryGate(in_dim=192)` on memory write vs negative retention representations
    mem_rows = [r for r in train_rows if r["canonical"].endswith("记住常用") or r["canonical"] == "保留常用"]
    mem_vecs: list[torch.Tensor] = []
    mem_labels: list[float] = []
    for r in mem_rows:
        p = wrapper.predict(r["prompt"])
        if p.representation is not None:
            mem_vecs.append(p.representation)
            mem_labels.append(1.0 if "记住常用" in r["canonical"] else 0.0)
    mx = torch.stack(mem_vecs).to(device)
    my = torch.tensor(mem_labels, dtype=torch.float32, device=device)
    mem_gate = VisualMemoryGate(in_dim=192).to(device)
    mem_gate.mean.copy_(mx.mean(dim=0))
    mg_opt = torch.optim.AdamW(mem_gate.parameters(), lr=4e-3, weight_decay=1e-2)
    mem_gate.train()
    for _ in range(300):
        noisy_mx = mx + 0.02 * torch.randn_like(mx)
        mg_loss = F.binary_cross_entropy_with_logits(mem_gate(noisy_mx), my)
        mg_opt.zero_grad(set_to_none=True)
        mg_loss.backward()
        mg_opt.step()
    mem_gate.eval()
    with torch.no_grad():
        mg_acc = float(((mem_gate(mx) > 0).float() == my).float().mean().item())
    torch.save(mem_gate.cpu().state_dict(), OUT / "memory_gate.pt")

    # 7) Evaluate FastSpeculativePlanner & Dual-Speed Hybrid on seen_holdout & unseen_ood_holdout
    # Warm up CPU planner
    for _ in range(20):
        _ = wrapper.predict("先打开记事本，再打开计算器")

    def eval_fast_split(
        rows: list[dict[str, Any]], qwen_res: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        latencies: list[float] = []
        raw_correct = 0
        accepted_count = 0
        accepted_correct = 0
        unsupported_total = 0
        unsupported_abstained = 0
        hybrid_correct = 0
        hybrid_latencies: list[float] = []

        for idx, r in enumerate(rows):
            t0 = now()
            pred = wrapper.predict(r["prompt"])
            dt_ms = (now() - t0) * 1000.0
            latencies.append(dt_ms)

            is_exact = pred.canonical == r["canonical"]
            if is_exact:
                raw_correct += 1
            if r["canonical"] == "-":
                unsupported_total += 1
                if pred.abstained:
                    unsupported_abstained += 1
            if pred.accepted:
                accepted_count += 1
                if is_exact:
                    accepted_correct += 1

            if qwen_res is not None and idx < qwen_res["count"]:
                if pred.accepted:
                    if is_exact:
                        hybrid_correct += 1
                    hybrid_latencies.append(dt_ms)
                else:
                    if qwen_res["preds"][idx] == r["canonical"]:
                        hybrid_correct += 1
                    hybrid_latencies.append(dt_ms + qwen_res["latencies"][idx])

        res: dict[str, Any] = {
            "count": len(rows),
            "raw_accuracy": round(raw_correct / max(1, len(rows)), 4),
            "accepted_count": accepted_count,
            "coverage": round(accepted_count / max(1, len(rows)), 4),
            "accepted_precision": round(accepted_correct / accepted_count, 4)
            if accepted_count > 0 else None,
            "abstained_count": len(rows) - accepted_count,
            "abstention_rate": round((len(rows) - accepted_count) / max(1, len(rows)), 4),
            **_percentiles_ms(latencies),
        }
        if unsupported_total > 0:
            res["unsupported_app_abstention_rate"] = round(
                unsupported_abstained / unsupported_total, 4
            )
        if qwen_res is not None and hybrid_latencies:
            n_h = len(hybrid_latencies)
            res["dual_speed_hybrid"] = {
                "count": n_h,
                "accuracy": round(hybrid_correct / n_h, 4),
                **_percentiles_ms(hybrid_latencies),
            }
        return res

    fast_seen = eval_fast_split(seen_holdout, qwen_seen)
    fast_ood = eval_fast_split(unseen_ood, qwen_ood)
    # A calibration success is only a candidate. A failed independent
    # holdout is not a reason to fit a new threshold on test data.
    repeated_validation_gate = (best_tau <= 1.0
                    and fast_seen["accepted_precision"] is not None
                    and fast_seen["accepted_precision"] >= 0.985
                    and fast_seen["coverage"] >= 0.70
                    and fast_ood.get("unsupported_app_abstention_rate", 0.0) == 1.0)
    # These historical holdouts were already used for the first experiments.
    # Publish only a disabled runtime weight; a separately frozen prospective
    # external challenge is required before changing this decision.
    release_gate = False
    effective_tau = 1.01
    wrapper.threshold = effective_tau
    # Atomic checkpoint publication, with a conservative disabled threshold
    # if the independent release gate failed.
    import os
    from uuid import uuid4
    temp_path = OUT / f"fast_planner.{uuid4().hex}.tmp"
    wrapper.save(temp_path)
    verified = FastSpeculativePlanner.load(temp_path, device="cpu")
    if verified.threshold != effective_tau or verified.parameter_count() != param_count:
        raise RuntimeError("Candidate checkpoint reload failed")
    saved_path = OUT / "fast_planner.pt"
    os.replace(temp_path, saved_path)

    # Also measure CUDA fast planner latency for reference
    cuda_latencies: list[float] = []
    if torch.cuda.is_available():
        cuda_planner = FastSpeculativePlanner.load(saved_path, device="cuda")
        for _ in range(20):
            _ = cuda_planner.predict("打开记事本，输入「预热」")
        for r in seen_holdout[:100]:
            t0 = now()
            _ = cuda_planner.predict(r["prompt"])
            cuda_latencies.append((now() - t0) * 1000.0)

    # Strip verbose per-item lists from qwen_seen/qwen_ood before saving JSON
    qwen_seen_clean = ({k: v for k, v in qwen_seen.items() if k not in ("preds", "latencies")}
                       if qwen_seen is not None else None)
    qwen_ood_clean = ({k: v for k, v in qwen_ood.items() if k not in ("preds", "latencies")}
                      if qwen_ood is not None else None)

    planner_report = {
        "seed": seed,
        "training_steps": total_steps,
        "qwen_teacher_used": use_teacher,
        "training_device": str(device),
        "speculation_enabled": release_gate,
        "independent_release_gate_passed": release_gate,
        "repeated_validation_gate_passed": repeated_validation_gate,
        "independent_prospective_holdout_required": True,
        "deployed_threshold_tau": effective_tau,
        "calibration_protocol": "v2_family_grouped_predeclared_extra_navigation",
        "threshold_feasibility": threshold_feasibility,
        "calibration_valid_count": sum(cal_valid),
        "calibration_accepted_count": sum(v and c >= best_tau for v, c in zip(cal_valid, cal_confs)),
        "checkpoint": str(saved_path.relative_to(ROOT)),
        "candidate_checkpoint": str(candidate_path.relative_to(ROOT)),
        "checkpoint_load_verified_cpu": True,
        "parameter_count": param_count,
        "vocab_size": tokenizer.vocab_size,
        "domain_char_count": len(tokenizer.domain_ids),
        "calibrated_temperature": round(fitted_temp, 4),
        "calibrated_threshold_tau": best_tau,
        "proto_similarity_floor": round(sim_floor, 4),
        "qwen_hidden_extract_seconds": teacher_extract_s,
        "memory_gate_train_accuracy": round(mg_acc, 4),
        "splits": {
            "train_count": len(train_rows),
            "calib_count": len(calib_rows),
            "gate_fit_count": len(fit_rows),
            "threshold_calibration_count": len(threshold_rows),
            "threshold_in_domain_count": sum(not bool(r["ood"]) for r in threshold_rows),
            "threshold_ood_base_count": sum(bool(r["ood"]) for r in threshold_rows),
            "seen_holdout_count": len(seen_holdout),
            "unseen_ood_holdout_count": len(unseen_ood),
            "zero_prompt_overlap_verified": True,
            "zero_masked_prompt_overlap_verified": True,
            "ood_independent_base_intents": len(unseen_ood),
        },
        "seen_style_unseen_combinations": {
            "fast_speculative_cpu": fast_seen,
            "qwen3_5_4b_teacher": qwen_seen_clean,
            "speedup_p50_x": (round(
                qwen_seen_clean["p50_ms"] / max(0.05, fast_seen["p50_ms"]), 1
            ) if qwen_seen_clean is not None else None),
        },
        "strictly_unseen_ood_phrasings": {
            "fast_speculative_cpu": fast_ood,
            "qwen3_5_4b_teacher": qwen_ood_clean,
        },
        "fast_speculative_cuda_latency": _percentiles_ms(cuda_latencies)
        if cuda_latencies
        else None,
    }
    print("[Planner] Summary:", json.dumps(planner_report["seen_style_unseen_combinations"], ensure_ascii=False), flush=True)
    print("[Planner] Unseen OOD:", json.dumps(planner_report["strictly_unseen_ood_phrasings"], ensure_ascii=False), flush=True)
    return planner_report


# ---------------------------------------------------------------------------
# Stage B: DuplexVision Training & Paired Ablations on Real `mss` Desktop Corpus
# ---------------------------------------------------------------------------


def _build_gaussian_targets(
    target_present: torch.Tensor,
    target_xy: torch.Tensor,
    sigma_cells: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create (B, 36, 25, 40) Gaussian focal targets + (B, 36, 2, 25, 40) ground-truth offsets & mask."""
    device = target_xy.device
    b = target_xy.shape[0]
    gy = torch.arange(GRID_H, device=device, dtype=torch.float32)
    gx = torch.arange(GRID_W, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")  # (25, 40)
    cell_cx = xx * float(STRIDE) + HALF_STRIDE
    cell_cy = yy * float(STRIDE) + HALF_STRIDE

    tx = target_xy[:, :, 0].unsqueeze(-1).unsqueeze(-1)  # (B, 36, 1, 1)
    ty = target_xy[:, :, 1].unsqueeze(-1).unsqueeze(-1)
    present = target_present.bool().unsqueeze(-1).unsqueeze(-1)

    dx = tx - cell_cx.unsqueeze(0).unsqueeze(0)
    dy = ty - cell_cy.unsqueeze(0).unsqueeze(0)
    dist_sq_cells = (dx / float(STRIDE)) ** 2 + (dy / float(STRIDE)) ** 2
    heat = torch.exp(-dist_sq_cells / (2.0 * sigma_cells * sigma_cells))
    heat = torch.where(present, heat, torch.zeros_like(heat))

    # Ensure exact center cell is strictly 1.0 for every present target
    c_col = (target_xy[:, :, 0] / float(STRIDE)).long().clamp(0, GRID_W - 1)
    c_row = (target_xy[:, :, 1] / float(STRIDE)).long().clamp(0, GRID_H - 1)
    b_idx = torch.arange(b, device=device).unsqueeze(1).expand(-1, NUM_TARGETS)
    t_idx = torch.arange(NUM_TARGETS, device=device).unsqueeze(0).expand(b, -1)
    pres_flat = target_present.bool()
    heat[b_idx[pres_flat], t_idx[pres_flat], c_row[pres_flat], c_col[pres_flat]] = 1.0

    # Supervise sub-grid offsets on the center cell and any neighbor cell within OFFSET_SCALE - 1 px
    off_mask = present & (dx.abs() <= (OFFSET_SCALE - 1.0)) & (dy.abs() <= (OFFSET_SCALE - 1.0))
    # Always include exact center cell in off_mask
    off_mask[b_idx[pres_flat], t_idx[pres_flat], c_row[pres_flat], c_col[pres_flat]] = True

    gt_offsets = torch.stack(
        [
            dx.clamp(-OFFSET_SCALE, OFFSET_SCALE),
            dy.clamp(-OFFSET_SCALE, OFFSET_SCALE),
        ],
        dim=2,
    )
    return heat, gt_offsets, off_mask


def _focal_heatmap_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Penalty-reduced CenterNet focal loss on (B, 36, 25, 40) heatmaps."""
    probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    pos_mask = targets.ge(0.999)
    neg_weights = (1.0 - targets).pow(4)

    pos_loss = -((1.0 - probs).pow(2) * torch.log(probs)) * pos_mask.float()
    neg_loss = -(probs.pow(2) * torch.log(1.0 - probs)) * neg_weights * (~pos_mask).float()
    num_pos = pos_mask.float().sum().clamp_min(1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def augment_desktop_batch(
    rgb: torch.Tensor,
    target_present: torch.Tensor,
    target_xy: torch.Tensor,
    *,
    return_shift: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int,int]]:
    """Real-desktop domain randomization: brightness/contrast, DWM/JPEG noise, cursor overlay & equivariant sub-pixel shift."""
    x = rgb.float().clone()
    b, h, w, _ = x.shape
    device = x.device
    pres = target_present.bool().clone()
    xy = target_xy.float().clone()

    # 1) Equivariant translation jitter in [-10, +10] px (updates pixels, labels and teacher grid)
    sx = sy = 0
    if float(torch.rand(1, device=device).item()) < 0.75:
        sx = int(torch.randint(-10, 11, (1,), device=device).item())
        sy = int(torch.randint(-10, 11, (1,), device=device).item())
        if sx != 0 or sy != 0:
            x = torch.roll(x, shifts=(sy, sx), dims=(1, 2))
            if sy > 0:
                x[:, :sy, :, :] = x[:, sy : sy + 1, :, :]
            elif sy < 0:
                x[:, sy:, :, :] = x[:, sy - 1 : sy, :, :]
            if sx > 0:
                x[:, :, :sx, :] = x[:, :, sx : sx + 1, :]
            elif sx < 0:
                x[:, :, sx:, :] = x[:, :, sx - 1 : sx, :]
            xy[:, :, 0] = xy[:, :, 0] + float(sx)
            xy[:, :, 1] = xy[:, :, 1] + float(sy)
            in_bounds = (
                (xy[:, :, 0] >= 2.0)
                & (xy[:, :, 0] <= float(w - 3))
                & (xy[:, :, 1] >= 2.0)
                & (xy[:, :, 1] <= float(h - 3))
            )
            pres = pres & in_bounds

    # 2) Mild brightness & contrast variation (simulating Windows theme/DWM gamma shifts)
    c_mask = (torch.rand((b, 1, 1, 1), device=device) < 0.65).float()
    scale = torch.empty((b, 1, 1, 1), device=device).uniform_(0.90, 1.10)
    bias = torch.empty((b, 1, 1, 1), device=device).uniform_(-9.0, 9.0)
    x = x * (1.0 + c_mask * (scale - 1.0)) + c_mask * bias

    # 3) Synthetic OS pointer cursor overlay (45% of frames) so hovering cursor never biases clicks
    for bi in range(b):
        if float(torch.rand(1, device=device).item()) < 0.45:
            cx = int(torch.randint(12, w - 20, (1,), device=device).item())
            cy = int(torch.randint(12, h - 24, (1,), device=device).item())
            for dy_c in range(15):
                span = max(1, min(11, dy_c if dy_c < 11 else 15 - dy_c))
                x[bi, cy + dy_c, cx : cx + span, :] = 250.0
                x[bi, cy + dy_c, cx, :] = 18.0
                if cx + span < w:
                    x[bi, cy + dy_c, cx + span, :] = 18.0

    # 4) Sensor / DWM / compression Gaussian noise
    n_mask = (torch.rand((b, 1, 1, 1), device=device) < 0.55).float()
    x = x + n_mask * torch.randn_like(x) * 2.4
    result = (x.clamp(0.0, 255.0), pres, xy.clamp(0.0, float(max(w, h))))
    return (*result, (sx, sy)) if return_shift else result


def align_teacher_grid(features: torch.Tensor, shift: tuple[int, int]) -> torch.Tensor:
    """Translate teacher grid by same sub-cell displacement as input RGB."""
    sx, sy = shift
    if not sx and not sy:
        return features
    _, _, h, w = features.shape
    theta = features.new_zeros((features.shape[0], 2, 3))
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = -2.0 * sx / (STRIDE * w)
    theta[:, 1, 2] = -2.0 * sy / (STRIDE * h)
    grid = F.affine_grid(theta, features.shape, align_corners=False)
    shifted = F.grid_sample(features, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return F.normalize(shifted, dim=1)


@torch.no_grad()
def evaluate_backbone_on_val(
    backbone: SpatialBackbone,
    val_rgb: torch.Tensor,
    val_present: torch.Tensor,
    val_xy: torch.Tensor,
    val_fg: torch.Tensor,
    val_state: torch.Tensor,
    threshold: float = 0.45,
) -> dict[str, Any]:
    """Evaluate sub-grid offset vs coarse 24px & 32px grid localization errors + classification on real mss val set."""
    backbone.eval()
    device = next(backbone.parameters()).device
    fine_errors: list[float] = []
    coarse24_errors: list[float] = []
    coarse32_errors: list[float] = []

    tp = fp = fn = 0
    fg_correct = 0
    st_correct = 0
    n_total = val_rgb.shape[0]

    for start in range(0, n_total, 24):
        end = min(n_total, start + 24)
        xb = val_rgb[start:end].to(device)
        out = backbone(xb, with_distill=False)

        flat_logits = out["target_logits"].flatten(2)  # (B, 36, 1000)
        peak_vals, peak_idx = flat_logits.max(dim=2)
        scores = torch.sigmoid(peak_vals).cpu()
        peak_idx_cpu = peak_idx.cpu()
        off_cpu = out["offsets"].cpu()  # (B, 36, 2, 25, 40)

        fg_pred = out["fg_logits"].argmax(dim=-1).cpu()
        st_pred = out["state_logits"].argmax(dim=-1).cpu()
        fg_correct += int((fg_pred == val_fg[start:end].cpu()).sum().item())
        st_correct += int((st_pred == val_state[start:end].cpu()).sum().item())

        pres_b = val_present[start:end].bool().cpu()
        xy_b = val_xy[start:end].float().cpu()

        pred_pos = scores >= threshold
        tp += int((pred_pos & pres_b).sum().item())
        fp += int((pred_pos & (~pres_b)).sum().item())
        fn += int(((~pred_pos) & pres_b).sum().item())

        for bi in range(end - start):
            for ti in range(NUM_TARGETS):
                if not bool(pres_b[bi, ti]):
                    continue
                gx, gy = float(xy_b[bi, ti, 0].item()), float(xy_b[bi, ti, 1].item())
                pidx = int(peak_idx_cpu[bi, ti].item())
                r, c = divmod(pidx, GRID_W)
                cx24 = c * float(STRIDE) + HALF_STRIDE
                cy24 = r * float(STRIDE) + HALF_STRIDE
                dx = float(off_cpu[bi, ti, 0, r, c].item())
                dy = float(off_cpu[bi, ti, 1, r, c].item())
                fx = max(0.0, min(float(ARENA_W - 1), cx24 + dx))
                fy = max(0.0, min(float(ARENA_H - 1), cy24 + dy))

                # Stage-14-style 32px coarse cell center quantized from predicted peak or ground-truth cell
                c32 = int(cx24 // 32) * 32 + 16.0
                r32 = int(cy24 // 32) * 32 + 16.0

                fine_errors.append(float(math.hypot(fx - gx, fy - gy)))
                coarse24_errors.append(float(math.hypot(cx24 - gx, cy24 - gy)))
                coarse32_errors.append(float(math.hypot(c32 - gx, r32 - gy)))

    def _err_stats(errs: list[float]) -> dict[str, float]:
        if not errs:
            return {"mean_px": 0.0, "p50_px": 0.0, "p90_px": 0.0, "p95_px": 0.0, "within_4px_rate": 1.0}
        arr = np.asarray(errs, dtype=np.float64)
        return {
            "mean_px": round(float(arr.mean()), 3),
            "p50_px": round(float(np.percentile(arr, 50)), 3),
            "p90_px": round(float(np.percentile(arr, 90)), 3),
            "p95_px": round(float(np.percentile(arr, 95)), 3),
            "within_4px_rate": round(float((arr <= 4.0).mean()), 4),
            "within_8px_rate": round(float((arr <= 8.0).mean()), 4),
        }

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return {
        "val_frames": n_total,
        "evaluated_target_instances": len(fine_errors),
        "presence_precision": round(precision, 4),
        "presence_recall": round(recall, 4),
        "presence_f1": round(f1, 4),
        "foreground_accuracy": round(fg_correct / max(1, n_total), 4),
        "state_accuracy": round(st_correct / max(1, n_total), 4),
        "subgrid_offset_localization": _err_stats(fine_errors),
        "coarse_24px_grid_localization": _err_stats(coarse24_errors),
        "stage14_coarse_32px_grid_localization": _err_stats(coarse32_errors),
    }


def _vision_cache_identity(train_rgb: torch.Tensor) -> dict[str, Any]:
    """Key by exact RGB corpus bytes, extraction schema and pinned local teacher."""
    import hashlib
    from . import MODEL_DIR
    h = hashlib.sha256()
    h.update(str((tuple(train_rgb.shape), str(train_rgb.dtype))).encode())
    for chunk in train_rgb.detach().cpu().split(8):
        h.update(chunk.contiguous().numpy().tobytes())
    model_files = {}
    for path in sorted(MODEL_DIR.iterdir()) if MODEL_DIR.is_dir() else ():
        if path.is_file() and (path.suffix in (".safetensors", ".json")):
            stat = path.stat()
            model_files[path.name] = (
                hashlib.sha256(path.read_bytes()).hexdigest() if path.suffix == ".json"
                else [stat.st_size, stat.st_mtime_ns]
            )
    manifest = ROOT / "research" / "backbone.json"
    return {"schema": "qwen_images_bilinear_normalized_v1", "dataset_sha256": h.hexdigest(),
            "grid": [GRID_H, GRID_W], "teacher": str(MODEL_DIR.resolve()),
            "teacher_manifest": (hashlib.sha256(manifest.read_bytes()).hexdigest()
                                 if manifest.is_file() else None),
            "teacher_file_identity": model_files, "torch": str(torch.__version__)}


def _extract_or_load_qwen_vision_features(train_rgb: torch.Tensor) -> torch.Tensor:
    """Extract frozen Qwen spatial tokens with exact corpus identity on caches."""
    cache_path = OUT / "qwen_vis_cache.pt"
    n = train_rgb.shape[0]
    identity = _vision_cache_identity(train_rgb)
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if (isinstance(cached, dict) and cached.get("identity") == identity
                and isinstance(cached.get("features"), torch.Tensor)
                and cached["features"].shape == (n, 2560, GRID_H, GRID_W)):
            print(f"[Vision] Loaded identity-matched Qwen visual features", flush=True)
            return cached["features"]

    from ..atlas.semantic import Qwen

    print(f"[Vision] Extracting frozen Qwen3.5-4B visual tokens for {n} real desktop frames...", flush=True)
    qwen = Qwen()
    feats_list: list[torch.Tensor] = []
    np_frames = train_rgb.cpu().numpy()
    bs = 12
    for start in range(0, n, bs):
        end = min(n, start + bs)
        imgs = [np_frames[i] for i in range(start, end)]
        # qwen.images returns (B, H_q, W_q, 2560)
        z = qwen.images(imgs).float().permute(0, 3, 1, 2)  # (B, 2560, H_q, W_q)
        z_interp = F.interpolate(z, size=(GRID_H, GRID_W), mode="bilinear", align_corners=False)
        z_norm = F.normalize(z_interp, dim=1).half().cpu()
        feats_list.append(z_norm)
    all_feats = torch.cat(feats_list, dim=0)
    del qwen
    torch.cuda.empty_cache()
    torch.save({"identity": identity, "features": all_feats}, cache_path)
    return all_feats


def _normalize_dataset_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize dataset keys seamlessly from artifacts/duplex/dataset/*.pt."""
    rgb = raw["rgb"]
    if isinstance(rgb, np.ndarray):
        rgb = torch.from_numpy(rgb)
    rgb = rgb.to(torch.uint8)

    present = raw.get("target_present")
    if present is None:
        present = (raw["target_xy"][:, :, 0] >= 0) & (raw["target_xy"][:, :, 1] >= 0)
    if isinstance(present, np.ndarray):
        present = torch.from_numpy(present)
    present = present.bool()

    xy = raw["target_xy"]
    if isinstance(xy, np.ndarray):
        xy = torch.from_numpy(xy)
    xy = xy.float()

    fg = raw.get("foreground_idx", torch.zeros(len(rgb), dtype=torch.long))
    if isinstance(fg, np.ndarray):
        fg = torch.from_numpy(fg)
    fg = fg.long()

    st = raw.get("state_idx", torch.zeros(len(rgb), dtype=torch.long))
    if isinstance(st, np.ndarray):
        st = torch.from_numpy(st)
    st = st.long()

    return {
        "rgb": rgb,
        "target_present": present,
        "target_xy": xy,
        "foreground_idx": fg,
        "state_idx": st,
        "transitions": raw.get("transitions"),
        "receipts": raw.get("receipts"),
    }


def _unpack_transitions(trans: Any, n_frames: int, fg: torch.Tensor, st: torch.Tensor, pres: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
    """Extract real dataset transitions and supplement balanced multi-verdict cases if needed."""
    b_list: list[int] = []
    a_list: list[int] = []
    act_list: list[int] = []
    tgt_list: list[int] = []
    v_list: list[int] = []

    if isinstance(trans, dict) and "before_idx" in trans:
        n_t = len(trans["before_idx"])
        for i in range(n_t):
            b_list.append(int(trans["before_idx"][i]))
            a_list.append(int(trans["after_idx"][i]))
            act_list.append(int(trans["action_idx"][i]))
            tgt_list.append(int(trans["target_idx"][i]))
            v_list.append(int(trans["verdict_idx"][i]))
    elif isinstance(trans, list):
        for row in trans:
            if isinstance(row, dict):
                b_list.append(int(row["before_idx"]))
                a_list.append(int(row["after_idx"]))
                act_list.append(int(row.get("action_idx", 0)))
                tgt_list.append(int(row.get("target_idx", 0)))
                v_list.append(int(row["verdict_idx"]))

    # Supplement balanced combinatorial real-frame transitions across all 4 VERDICTS
    rng = random.Random(seed)
    by_state: dict[int, list[int]] = {i: [] for i in range(NUM_STATES)}
    by_fg: dict[int, list[int]] = {i: [] for i in range(NUM_FG)}
    for idx in range(n_frames):
        by_state[int(st[idx].item())].append(idx)
        by_fg[int(fg[idx].item())].append(idx)

    busy_ids = by_state.get(STATES.index("busy"), [])
    modal_ids = by_state.get(STATES.index("modal"), [])
    ready_ids = by_state.get(STATES.index("ready"), []) or list(range(n_frames))
    saved_ids = by_state.get(STATES.index("saved"), []) or ready_ids

    target_extra = max(2400, len(b_list))
    for _ in range(target_extra):
        b_i = rng.randrange(n_frames)
        verdict_choice = rng.randrange(4)  # 0=accept, 1=wait, 2=retry, 3=dismiss_modal
        if verdict_choice == 3 and modal_ids:
            a_i = rng.choice(modal_ids)
            app_i = rng.randrange(NUM_APPS)
            t_i = app_i
            act_i = ACTION_INDEX["click"]
            v_i = 3
        elif verdict_choice == 1 and busy_ids:
            a_i = rng.choice(busy_ids)
            app_i = rng.randrange(NUM_APPS)
            t_i = app_i
            act_i = ACTION_INDEX["click"]
            v_i = 1
        elif verdict_choice == 0:
            # Successful app open, page flip, modal dismiss, or save
            sub = rng.choice(("open", "save", "flip", "cancel_modal"))
            if sub == "cancel_modal" and modal_ids and ready_ids:
                b_i = rng.choice(modal_ids)
                a_i = rng.choice(ready_ids)
                t_i = TARGET_INDEX["modal_dismiss"]
                act_i = ACTION_INDEX["cancel_modal"]
                v_i = 0
            elif sub == "save" and saved_ids:
                a_i = rng.choice(saved_ids)
                fg_code = FOREGROUND_APPS[int(fg[a_i].item())]
                t_i = TARGET_INDEX["notes_save" if fg_code == "notes" else "notepad_editor"]
                act_i = ACTION_INDEX["type"]
                v_i = 0
            else:
                valid_apps = [ai for ai in range(1, NUM_FG) if by_fg[ai]]
                if valid_apps:
                    chosen_fg = rng.choice(valid_apps)
                    candidates = [idx for idx in by_fg[chosen_fg] if int(st[idx].item()) in (0, 3)]
                    a_i = rng.choice(candidates or by_fg[chosen_fg])
                    t_i = chosen_fg - 1
                    act_i = ACTION_INDEX["click"]
                    v_i = 0
                else:
                    a_i = rng.choice(ready_ids)
                    t_i = 0
                    act_i = 0
                    v_i = 0
        else:
            # Retry: no-op dropped click (same frame / unfocused) or wrong foreground window
            valid_apps = [ai for ai in range(1, NUM_FG) if by_fg[ai]]
            if len(valid_apps) >= 2 and rng.random() < 0.6:
                goal_fg, wrong_fg = rng.sample(valid_apps, 2)
                candidates = [idx for idx in by_fg[wrong_fg] if int(st[idx].item()) == 0]
                a_i = rng.choice(candidates or by_fg[wrong_fg])
                t_i = goal_fg - 1
                act_i = ACTION_INDEX["click"]
                v_i = 2
            else:
                a_i = b_i if int(st[b_i].item()) not in (1, 2) else rng.choice(ready_ids)
                cur_fg = int(fg[a_i].item())
                other_apps = [ai for ai in range(NUM_APPS) if (ai + 1) != cur_fg]
                t_i = rng.choice(other_apps)
                act_i = ACTION_INDEX["click"]
                v_i = 2

        b_list.append(b_i)
        a_list.append(a_i)
        act_list.append(act_i)
        tgt_list.append(t_i)
        v_list.append(v_i)

    return {
        "before_idx": torch.tensor(b_list, dtype=torch.long),
        "after_idx": torch.tensor(a_list, dtype=torch.long),
        "action_idx": torch.tensor(act_list, dtype=torch.long),
        "target_idx": torch.tensor(tgt_list, dtype=torch.long),
        "verdict_idx": torch.tensor(v_list, dtype=torch.long),
    }


def _build_receipt_samples(
    rgb: torch.Tensor,
    receipts_raw: Any,
    present: torch.Tensor,
    xy: torch.Tensor,
    seed: int,
    max_extra: int = 480,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble 6-channel ReceiptNet pairs from real dataset receipts + subtle 1-char truncation perturbations."""
    import cv2

    np_rgb = rgb.cpu().numpy()
    pairs: list[np.ndarray] = []
    labels: list[float] = []

    if isinstance(receipts_raw, dict) and "before_idx" in receipts_raw:
        n_r = len(receipts_raw["before_idx"])
        rois = receipts_raw.get("roi_boxes")
        corrupted = receipts_raw.get("corrupted", receipts_raw.get("changed"))
        for i in range(n_r):
            bi = int(receipts_raw["before_idx"][i])
            ai = int(receipts_raw["after_idx"][i])
            box = tuple(float(v) for v in rois[i]) if rois is not None else None
            lbl = float(bool(corrupted[i]))
            pairs.append(prepare_receipt_pair(np_rgb[bi], np_rgb[ai], roi_box=box))
            labels.append(lbl)
    elif isinstance(receipts_raw, list):
        for row in receipts_raw:
            if isinstance(row, dict):
                bi = int(row["before_idx"])
                ai = int(row["after_idx"])
                box = tuple(float(v) for v in row["roi_boxes"]) if "roi_boxes" in row and row["roi_boxes"] is not None else None
                lbl = float(bool(row.get("corrupted", row.get("changed", False))))
                pairs.append(prepare_receipt_pair(np_rgb[bi], np_rgb[ai], roi_box=box))
                labels.append(lbl)

    # Augment with real-frame editor-region consistency & single-character truncation pairs
    rng = random.Random(seed)
    n_frames = len(np_rgb)
    ed_indices = [TARGET_INDEX["notepad_editor"], TARGET_INDEX["notes_input"]]

    for i in range(max_extra):
        fi = rng.randrange(n_frames)
        base = np_rgb[fi].copy()
        after = base.copy()

        # Locate editor center if present, else center arena
        cx, cy = 520, 260
        for ei in ed_indices:
            if bool(present[fi, ei]):
                cx = int(round(float(xy[fi, ei, 0].item())))
                cy = int(round(float(xy[fi, ei, 1].item())))
                break
        roi_box = (
            float(max(0, cx - 200)),
            float(max(0, cy - 100)),
            float(min(ARENA_W, cx + 200)),
            float(min(ARENA_H, cy + 100)),
        )

        is_corrupt = (i % 2) == 1
        # Add realistic non-editor background change (e.g. status badge / clock / DWM noise outside ROI) to BOTH classes!
        if rng.random() < 0.7:
            bx = rng.randint(10, 120)
            by = rng.randint(10, 60)
            after[by : by + 18, bx : bx + 45] = rng.randint(40, 210)
        noise = np.random.default_rng(seed + i).integers(-2, 3, size=after.shape, dtype=np.int16)
        after = np.clip(after.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        if is_corrupt:
            # Simulate 1-character truncation or character corruption inside the editor text line!
            tx = max(20, min(ARENA_W - 44, cx + rng.randint(-90, 70)))
            ty = max(20, min(ARENA_H - 30, cy + rng.randint(-35, 35)))
            bg_patch = base[max(0, ty - 6) : ty + 20, max(0, tx - 6) : tx + 24]
            bg_color = tuple(int(v) for v in np.median(bg_patch.reshape(-1, 3), axis=0))
            fg_color = (25, 25, 30) if sum(bg_color) > 380 else (235, 238, 245)
            # Draw draft character strokes in `base` that get truncated (erased to bg_color) in `after`
            cv2.rectangle(base, (tx, ty), (tx + rng.randint(11, 18), ty + rng.randint(13, 17)), bg_color, -1)
            cv2.putText(
                base,
                rng.choice(("A", "7", "9", "B", "3", "K", "M")),
                (tx + 1, ty + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                fg_color,
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(after, (tx, ty), (tx + 18, ty + 17), bg_color, -1)

        pairs.append(prepare_receipt_pair(base, after, roi_box=roi_box))
        labels.append(1.0 if is_corrupt else 0.0)

    return (
        torch.from_numpy(np.stack(pairs, axis=0)),
        torch.tensor(labels, dtype=torch.float32),
    )


def train_vision_stage(seed: int = 1520, steps: int = 1500, *,
                       use_teacher: bool = True, head_steps: int | None = None,
                       latency_samples: int = 400) -> dict[str, Any]:
    """Train DuplexVision on real mss desktop frames with paired Qwen distillation, offset & CUDA Graph ablations."""
    train_pt = DATASET_DIR / "train.pt"
    val_pt = DATASET_DIR / "val.pt"
    if not train_pt.is_file() or not val_pt.is_file():
        raise FileNotFoundError(
            f"Real desktop dataset not found at {DATASET_DIR} (expected train.pt and val.pt)"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    train_data = _normalize_dataset_dict(torch.load(train_pt, map_location="cpu", weights_only=False))
    val_data = _normalize_dataset_dict(torch.load(val_pt, map_location="cpu", weights_only=False))

    n_train = len(train_data["rgb"])
    n_val = len(val_data["rgb"])
    print(f"[Vision] Loaded real mss corpus: train={n_train} frames, val={n_val} frames", flush=True)

    if steps < 1 or (head_steps is not None and head_steps < 1) or latency_samples < 1:
        raise ValueError("Training and benchmark step counts must be positive")
    qwen_vis = _extract_or_load_qwen_vision_features(train_data["rgb"]) if use_teacher else None
    tv_steps = head_steps or 750
    rec_steps = head_steps or 650

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rgb = train_data["rgb"].to(device)
    train_pres = train_data["target_present"].to(device)
    train_xy = train_data["target_xy"].to(device)
    train_fg = train_data["foreground_idx"].to(device)
    train_st = train_data["state_idx"].to(device)
    qwen_vis_gpu = qwen_vis.to(device) if qwen_vis is not None else None

    base_backbone = SpatialBackbone().to(device)
    if device.type == "cuda":
        base_backbone.to(memory_format=torch.channels_last)
    initial_backbone_state = copy.deepcopy(base_backbone.state_dict())

    def _fit_backbone(distill_weight: float, tag: str) -> tuple[SpatialBackbone, dict[str, Any]]:
        net = SpatialBackbone().to(device)
        if device.type == "cuda":
            net.to(memory_format=torch.channels_last)
        net.load_state_dict(copy.deepcopy(initial_backbone_state))

        opt = torch.optim.AdamW(net.parameters(), lr=2.8e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.2e-4)

        net.train()
        last_losses: dict[str, float] = {}
        for step in range(1, steps + 1):
            ids = torch.randint(0, n_train, (24,), device=device)
            aug_rgb, aug_pres, aug_xy, shift = augment_desktop_batch(
                train_rgb[ids], train_pres[ids], train_xy[ids], return_shift=True
            )
            gt_heat, gt_off, off_mask = _build_gaussian_targets(aug_pres, aug_xy)

            use_amp = device.type == "cuda"
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = net(aug_rgb, with_distill=(distill_weight > 0.0))
                hm_loss = _focal_heatmap_loss(out["target_logits"].float(), gt_heat)

                if bool(off_mask.any()):
                    mask_exp = off_mask.unsqueeze(2).expand_as(gt_off)
                    off_loss = F.smooth_l1_loss(
                        out["offsets"].float()[mask_exp],
                        gt_off[mask_exp],
                        beta=1.5,
                    )
                else:
                    off_loss = torch.tensor(0.0, device=device)

                fg_loss = F.cross_entropy(out["fg_logits"].float(), train_fg[ids])
                st_loss = F.cross_entropy(out["state_logits"].float(), train_st[ids])

                # Prototype contrastive alignment on visible launcher app icons (0..7)
                proto_norm = F.normalize(net.app_prototypes.float(), dim=-1)
                app_pres = aug_pres[:, :NUM_APPS]
                if bool(app_pres.any()):
                    c_col = (aug_xy[:, :NUM_APPS, 0] / float(STRIDE)).long().clamp(0, GRID_W - 1)
                    c_row = (aug_xy[:, :NUM_APPS, 1] / float(STRIDE)).long().clamp(0, GRID_H - 1)
                    bi_grid = torch.arange(len(ids), device=device).unsqueeze(1).expand(-1, NUM_APPS)
                    ai_grid = torch.arange(NUM_APPS, device=device).unsqueeze(0).expand(len(ids), -1)
                    picked_embs = out["emb_map"].float().permute(0, 2, 3, 1)[
                        bi_grid[app_pres], c_row[app_pres], c_col[app_pres]
                    ]
                    proto_logits = 16.0 * (picked_embs @ proto_norm.T)
                    proto_loss = F.cross_entropy(proto_logits, ai_grid[app_pres])
                else:
                    proto_loss = torch.tensor(0.0, device=device)

                loss = hm_loss + 0.35 * off_loss + 0.45 * fg_loss + 0.45 * st_loss + 0.25 * proto_loss

                if distill_weight > 0.0:
                    teacher_t = align_teacher_grid(qwen_vis_gpu[ids].float(), shift)
                    cos_distill = (1.0 - (out["distill_feat"].float() * teacher_t).sum(dim=1)).mean()
                    loss = loss + distill_weight * cos_distill
                else:
                    cos_distill = torch.tensor(0.0, device=device)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.5)
            opt.step()
            sched.step()

            if step % 300 == 0 or step == steps:
                last_losses = {
                    "total": round(float(loss.item()), 4),
                    "heatmap": round(float(hm_loss.item()), 4),
                    "offset": round(float(off_loss.item()), 4),
                    "fg": round(float(fg_loss.item()), 4),
                    "state": round(float(st_loss.item()), 4),
                    "distill": round(float(cos_distill.item()), 4),
                }
                print(f"  [{tag}] step {step}/{steps} | {last_losses}", flush=True)

        metrics = evaluate_backbone_on_val(
            net,
            val_data["rgb"],
            val_data["target_present"],
            val_data["target_xy"],
            val_data["foreground_idx"],
            val_data["state_idx"],
        )
        metrics["final_losses"] = last_losses
        metrics["distill_weight"] = distill_weight
        return net, metrics

    # Strictly paired ablation: fork CPU + CUDA RNG so batch order & domain randomization are 100% identical!
    if use_teacher:
        print("[Vision] Running paired teacher/no-teacher ablation...", flush=True)
        fork_devs = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            net_no_distill, metrics_no_distill = _fit_backbone(0.0, "no_distill")
        net_distill, metrics_distill = _fit_backbone(0.25, "with_distill")
    else:
        print("[Vision] Training supervised backbone; no teacher or distillation claim.", flush=True)
        net_no_distill, metrics_no_distill = _fit_backbone(0.0, "supervised")
        net_distill, metrics_distill = net_no_distill, metrics_no_distill

    # Free Qwen visual cache from VRAM before training temporal/verifier/receipt heads
    del qwen_vis_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Choose primary backbone (distilled backbone) and precompute packed frame features for Temporal + Verifier training
    backbone = net_distill.eval()
    with torch.no_grad():
        train_packed = torch.cat(
            [backbone.forward_packed(b).cpu() for b in train_rgb.split(24)], dim=0
        )
        val_packed = torch.cat(
            [backbone.forward_packed(b.to(device)).cpu() for b in val_data["rgb"].split(24)],
            dim=0,
        )

    # Train TemporalTracker (`GRUCell`) across multi-step desktop frame transitions
    print("[Vision] Training TemporalTracker (GRUCell) & TransitionVerifier...", flush=True)
    tr_trans = _unpack_transitions(
        train_data["transitions"], n_train, train_data["foreground_idx"], train_data["state_idx"], train_data["target_present"], seed + 11
    )
    va_trans = _unpack_transitions(
        val_data["transitions"], n_val, val_data["foreground_idx"], val_data["state_idx"], val_data["target_present"], seed + 22
    )

    def _slice_packed(pk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = pk[:, :NUM_TARGETS]
        fine_xy = pk[:, NUM_TARGETS : NUM_TARGETS * 3].view(-1, NUM_TARGETS, 2)
        off_s = NUM_TARGETS * 5
        summary = pk[:, off_s : off_s + 64]
        fg_p = pk[:, off_s + 64 : off_s + 64 + NUM_FG]
        st_p = pk[:, off_s + 64 + NUM_FG : off_s + 64 + NUM_FG + NUM_STATES]
        return scores, fine_xy, summary, fg_p, st_p

    tr_sc, tr_fxy, tr_sum, tr_fgp, tr_stp = [t.to(device) for t in _slice_packed(train_packed)]
    va_sc, va_fxy, va_sum, va_fgp, va_stp = [t.to(device) for t in _slice_packed(val_packed)]

    temporal = TemporalTracker().to(device)
    verifier = TransitionVerifier().to(device)
    tv_opt = torch.optim.AdamW(
        list(temporal.parameters()) + list(verifier.parameters()),
        lr=3.5e-3,
        weight_decay=1e-3,
    )
    tv_sched = torch.optim.lr_scheduler.CosineAnnealingLR(tv_opt, tv_steps, eta_min=1e-4)

    # Precompute ROI pixel diffs on real RGB pairs for TransitionVerifier
    tr_np = train_data["rgb"].cpu().numpy()
    va_np = val_data["rgb"].cpu().numpy()

    def _batch_transition_tensors(
        trans_d: dict[str, torch.Tensor],
        sc: torch.Tensor,
        fxy: torch.Tensor,
        summ: torch.Tensor,
        fgp: torch.Tensor,
        stp: torch.Tensor,
        rgb_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bi = trans_d["before_idx"]
        ai = trans_d["after_idx"]
        acti = trans_d["action_idx"]
        tgti = trans_d["target_idx"].clamp(0, NUM_TARGETS - 1)
        vi = trans_d["verdict_idx"]

        rois: list[torch.Tensor] = []
        exp_fgs: list[torch.Tensor] = []
        from .model import expected_foreground_for_target

        for k in range(len(bi)):
            b_idx = int(bi[k].item())
            a_idx = int(ai[k].item())
            t_idx = int(tgti[k].item())
            xy_pt = (
                float(fxy[b_idx, t_idx, 0].item()),
                float(fxy[b_idx, t_idx, 1].item()),
            )
            rois.append(compute_local_roi_diff(rgb_np[b_idx], rgb_np[a_idx], xy=xy_pt))
            efg = torch.zeros(NUM_FG, dtype=torch.float32)
            app_name = expected_foreground_for_target(TARGETS[t_idx])
            if app_name in FOREGROUND_APPS:
                efg[FOREGROUND_APPS.index(app_name)] = 1.0
            exp_fgs.append(efg)

        return (
            bi.to(device),
            ai.to(device),
            acti.to(device),
            tgti.to(device),
            vi.to(device),
            torch.stack(rois).to(device),
            torch.stack(exp_fgs).to(device),
        )

    tr_bi, tr_ai, tr_act, tr_tgt, tr_v, tr_roi, tr_efg = _batch_transition_tensors(
        tr_trans, tr_sc, tr_fxy, tr_sum, tr_fgp, tr_stp, tr_np
    )
    va_bi, va_ai, va_act, va_tgt, va_v, va_roi, va_efg = _batch_transition_tensors(
        va_trans, va_sc, va_fxy, va_sum, va_fgp, va_stp, va_np
    )

    def _assemble_tv_features(
        bi: torch.Tensor,
        ai: torch.Tensor,
        act: torch.Tensor,
        tgt: torch.Tensor,
        roi: torch.Tensor,
        efg: torch.Tensor,
        sc: torch.Tensor,
        fxy: torch.Tensor,
        summ: torch.Tensor,
        fgp: torch.Tensor,
        stp: torch.Tensor,
        noisy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_s = summ[bi]
        a_s = summ[ai]
        b_fg = fgp[bi]
        a_fg = fgp[ai]
        b_st = stp[bi]
        a_st = stp[ai]
        if noisy:
            b_s = b_s + 0.03 * torch.randn_like(b_s)
            a_s = a_s + 0.03 * torch.randn_like(a_s)
            a_fg = (a_fg + 0.03 * torch.randn_like(a_fg)).clamp(0.0, 1.0)
            a_st = (a_st + 0.03 * torch.randn_like(a_st)).clamp(0.0, 1.0)

        h1 = temporal(b_s, b_fg, b_st, None)
        h2 = temporal(a_s, a_fg, a_st, h1)

        ar = torch.arange(len(bi), device=device)
        b_ts = sc[bi, tgt]
        a_ts = sc[ai, tgt]
        modal_idx = TARGET_INDEX["modal_dismiss"]
        modal_st_idx = STATES.index("modal")
        a_ms = torch.maximum(sc[ai, modal_idx], a_st[:, modal_st_idx])
        xy_shift = (
            (fxy[ai, tgt] - fxy[bi, tgt]).norm(dim=-1) / 120.0
        ).clamp(0.0, 1.0)
        t_meta = torch.stack([b_ts, a_ts, a_ms, xy_shift], dim=-1)
        act_oh = F.one_hot(act.clamp(0, len(ACTIONS) - 1), len(ACTIONS)).float()

        feat_vec = torch.cat(
            [b_s, a_s, a_s - b_s, h2, b_fg, a_fg, efg, b_st, a_st, t_meta, roi, act_oh],
            dim=-1,
        )
        return feat_vec, h2

    temporal.train()
    verifier.train()
    for _ in range(tv_steps):
        ix = torch.randint(0, len(tr_bi), (192,), device=device)
        f_vec, h2 = _assemble_tv_features(
            tr_bi[ix], tr_ai[ix], tr_act[ix], tr_tgt[ix], tr_roi[ix], tr_efg[ix],
            tr_sc, tr_fxy, tr_sum, tr_fgp, tr_stp, noisy=True,
        )
        v_logits = verifier(f_vec)
        loss_tv = (
            F.cross_entropy(v_logits, tr_v[ix])
            + 0.25 * F.cross_entropy(temporal.state_refine(h2), train_st[tr_ai[ix]])
            + 0.25 * F.cross_entropy(temporal.fg_refine(h2), train_fg[tr_ai[ix]])
        )
        tv_opt.zero_grad(set_to_none=True)
        loss_tv.backward()
        tv_opt.step()
        tv_sched.step()

    temporal.eval()
    verifier.eval()
    with torch.no_grad():
        va_fvec, _ = _assemble_tv_features(
            va_bi, va_ai, va_act, va_tgt, va_roi, va_efg,
            va_sc, va_fxy, va_sum, va_fgp, va_stp, noisy=False,
        )
        va_pred = verifier(va_fvec).argmax(dim=-1)
        tv_acc = float((va_pred == va_v).float().mean().item())
        n_verd = len(VERDICTS)
        tv_conf = torch.bincount(
            n_verd * va_v.cpu() + va_pred.cpu(), minlength=n_verd * n_verd
        ).view(n_verd, n_verd).tolist()

    # Train ReceiptNet (6-channel global + editor-ROI consistency detector)
    print("[Vision] Training ReceiptNet for text truncation & focus-loss detection...", flush=True)
    rec_tr_x, rec_tr_y = _build_receipt_samples(
        train_data["rgb"], train_data["receipts"], train_data["target_present"], train_data["target_xy"], seed + 33, max_extra=560
    )
    rec_va_x, rec_va_y = _build_receipt_samples(
        val_data["rgb"], val_data["receipts"], val_data["target_present"], val_data["target_xy"], seed + 44, max_extra=180
    )
    rec_tr_x, rec_tr_y = rec_tr_x.to(device), rec_tr_y.to(device)
    rec_va_x, rec_va_y = rec_va_x.to(device), rec_va_y.to(device)

    receipt = ReceiptNet().to(device)
    r_opt = torch.optim.AdamW(receipt.parameters(), lr=3.5e-3, weight_decay=1e-4)
    r_sched = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, rec_steps, eta_min=1e-4)
    receipt.train()
    for _ in range(rec_steps):
        ix = torch.randint(0, len(rec_tr_x), (48,), device=device)
        r_loss = F.binary_cross_entropy_with_logits(receipt(rec_tr_x[ix]), rec_tr_y[ix])
        r_opt.zero_grad(set_to_none=True)
        r_loss.backward()
        r_opt.step()
        r_sched.step()
    receipt.eval()
    with torch.no_grad():
        r_preds = torch.cat([receipt(b) for b in rec_va_x.split(48)]) > 0.0
        rec_acc = float((r_preds.float() == rec_va_y).float().mean().item())
        rec_conf = torch.bincount(
            2 * rec_va_y.long().cpu() + r_preds.long().cpu(), minlength=4
        ).view(2, 2).tolist()

    # Load trained memory_gate if planner stage already ran, else initialize default
    mem_gate = VisualMemoryGate(in_dim=192)
    mg_path = OUT / "memory_gate.pt"
    if mg_path.is_file():
        mem_gate.load_state_dict(torch.load(mg_path, map_location="cpu", weights_only=True))

    vision_ckpt = {
        "backbone": {k: v.detach().cpu() for k, v in backbone.state_dict().items()},
        "temporal": {k: v.detach().cpu() for k, v in temporal.state_dict().items()},
        "verifier": {k: v.detach().cpu() for k, v in verifier.state_dict().items()},
        "receipt": {k: v.detach().cpu() for k, v in receipt.state_dict().items()},
        "memory_gate": {k: v.detach().cpu() for k, v in mem_gate.state_dict().items()},
    }
    vision_path = OUT / "vision.pt"
    torch.save(vision_ckpt, vision_path)

    no_distill_ckpt = dict(vision_ckpt)
    no_distill_ckpt["backbone"] = {k: v.detach().cpu() for k, v in net_no_distill.state_dict().items()}
    torch.save(no_distill_ckpt, OUT / "vision_no_distill.pt")

    # -----------------------------------------------------------------------
    # Ablation 3: CUDA Graph + Pinned Memory + Dedicated Stream vs Eager GPU Latency
    # -----------------------------------------------------------------------
    latency_ablation: dict[str, Any] = {}
    if torch.cuda.is_available():
        print("[Vision] Benchmarking CUDA Graph + Pinned Memory vs Eager GPU latency on real mss frames...", flush=True)
        vis_graph = DuplexVision.load(vision_path, device="cuda", use_cuda_graph=True)
        vis_eager = DuplexVision.load(vision_path, device="cuda", use_cuda_graph=False)

        bench_frames = [va_np[i % len(va_np)].copy() for i in range(64)]
        for i in range(25):
            _ = vis_graph.see(bench_frames[i % len(bench_frames)], update_temporal=True)
            _ = vis_eager.see_eager(bench_frames[i % len(bench_frames)], update_temporal=True)
        torch.cuda.synchronize()

        graph_times: list[float] = []
        for i in range(latency_samples):
            t0 = now()
            _ = vis_graph.see(bench_frames[i % len(bench_frames)], update_temporal=True)
            graph_times.append((now() - t0) * 1000.0)

        eager_times: list[float] = []
        for i in range(latency_samples):
            t0 = now()
            _ = vis_eager.see_eager(bench_frames[i % len(bench_frames)], update_temporal=True)
            eager_times.append((now() - t0) * 1000.0)

        # Verify numerical parity between CUDA Graph and Eager on trained checkpoint
        max_diff = 0.0
        for i in range(16):
            vg = vis_graph.see(bench_frames[i], update_temporal=False)
            ve = vis_eager.see_eager(bench_frames[i], update_temporal=False)
            diff = float((vg.raw_scores - ve.raw_scores).abs().max().item())
            max_diff = max(max_diff, diff)

        g_stats = _percentiles_ms(graph_times)
        e_stats = _percentiles_ms(eager_times)
        latency_ablation = {
            "trials": 400,
            "cuda_graph_pinned_stream": g_stats,
            "eager_gpu_sync": e_stats,
            "speedup_p50_x": round(e_stats["p50_ms"] / max(0.02, g_stats["p50_ms"]), 2),
            "speedup_p95_x": round(e_stats["p95_ms"] / max(0.02, g_stats["p95_ms"]), 2),
            "max_numerical_abs_diff": round(max_diff, 7),
        }
        print("[Vision] Latency Ablation:", json.dumps(latency_ablation), flush=True)

    vision_params = (
        sum(p.numel() for p in backbone.parameters())
        + sum(p.numel() for p in temporal.parameters())
        + sum(p.numel() for p in verifier.parameters())
        + sum(p.numel() for p in receipt.parameters())
    )
    return {
        "seed": seed,
        "vision_backbone_steps": steps,
        "transition_steps": tv_steps,
        "receipt_steps": rec_steps,
        "qwen_teacher_used": use_teacher,
        "checkpoint": str(vision_path.relative_to(ROOT)),
        "total_parameter_count": vision_params,
        "grid_geometry": {
            "arena_wh": [ARENA_W, ARENA_H],
            "stride_px": STRIDE,
            "grid_wh": [GRID_W, GRID_H],
            "offset_scale_px": OFFSET_SCALE,
            "packed_d2h_floats": 770,
        },
        "dataset": {
            "train_frames": n_train,
            "val_frames": n_val,
            "train_transitions": len(tr_bi),
            "val_transitions": len(va_bi),
            "train_receipts": len(rec_tr_x),
            "val_receipts": len(rec_va_x),
        },
        "ablation_1_subgrid_offset_vs_coarse_grid": {
            "subgrid_offset_24px": metrics_distill["subgrid_offset_localization"],
            "coarse_center_24px": metrics_distill["coarse_24px_grid_localization"],
            "stage14_coarse_center_32px": metrics_distill["stage14_coarse_32px_grid_localization"],
            "mean_px_improvement_vs_24px": round(
                metrics_distill["coarse_24px_grid_localization"]["mean_px"]
                - metrics_distill["subgrid_offset_localization"]["mean_px"],
                3,
            ),
            "mean_px_improvement_vs_32px": round(
                metrics_distill["stage14_coarse_32px_grid_localization"]["mean_px"]
                - metrics_distill["subgrid_offset_localization"]["mean_px"],
                3,
            ),
        },
        "ablation_2_qwen_visual_distillation": {
            "paired_shared_init_and_rng": use_teacher,
            "with_distill": metrics_distill if use_teacher else None,
            "no_distill": metrics_no_distill,
        },
        "ablation_3_cuda_graph_vs_eager_latency": latency_ablation,
        "transition_verifier": {
            "verdicts": list(VERDICTS),
            "val_accuracy": round(tv_acc, 4),
            "val_confusion_matrix": tv_conf,
        },
        "receipt_net": {
            "val_accuracy": round(rec_acc, 4),
            "val_confusion_intact_corrupted": rec_conf,
        },
    }


def _save_report(section: str, data: dict[str, Any]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if REPORT_PATH.is_file():
        try:
            existing = json.loads(REPORT_PATH.read_text(encoding="utf8"))
        except json.JSONDecodeError:
            existing = {}
    existing[section] = data
    REPORT_PATH.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("all", "planner", "vision"),
        default="all",
        help="Run FastSpeculativePlanner distillation, DuplexVision training, or both.",
    )
    parser.add_argument("--vision-steps", type=int, default=1500)
    parser.add_argument("--vision-no-teacher", action="store_true")
    parser.add_argument("--vision-head-steps", type=int)
    parser.add_argument("--vision-latency-samples", type=int, default=400)
    parser.add_argument("--planner-steps", type=int, default=1100)
    parser.add_argument("--planner-no-teacher", action="store_true",
                        help="Supervised planner ablation without Qwen distillation.")
    args = parser.parse_args()

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    if args.stage in ("all", "planner"):
        planner_rep = train_fast_planner_stage(
            total_steps=args.planner_steps, use_teacher=not args.planner_no_teacher
        )
        _save_report("fast_planner", planner_rep)

    if args.stage in ("all", "vision"):
        vision_rep = train_vision_stage(steps=args.vision_steps, use_teacher=not args.vision_no_teacher,
                                        head_steps=args.vision_head_steps,
                                        latency_samples=args.vision_latency_samples)
        _save_report("duplex_vision", vision_rep)


if __name__ == "__main__":
    main()
