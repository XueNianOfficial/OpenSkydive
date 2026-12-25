"""Unit tests for Stage 15 DuplexVision (CUDA Graph parity, sub-grid offsets, verifiers) and FastSpeculativePlanner."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openskydive.duplex import (
    ARENA_H,
    ARENA_SHAPE,
    ARENA_W,
    FOREGROUND_APPS,
    RECALL,
    STATES,
    TARGETS,
    TARGET_INDEX,
    VERDICTS,
    VERDICT_INDEX,
    ActionCommand,
)
from openskydive.duplex.fast_planner import (
    FastSpeculativePlanner,
    PlanStep,
    expand_step_to_commands,
    extract_structured_args,
    parse_canonical_plan,
    stream_qwen_plan,
)
from openskydive.duplex.model import (
    GRID_H,
    GRID_W,
    HALF_STRIDE,
    OFFSET_SCALE,
    PACKED_OUT_DIM,
    STRIDE,
    DuplexVision,
    ReceiptNet,
    SpatialBackbone,
    build_transition_feature_vector,
)


def _synthetic_frame(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgb = rng.integers(20, 235, size=ARENA_SHAPE, dtype=np.uint8)
    # Draw crisp rectangular desktop-like panels
    rgb[40:520, 40:180] = (38, 44, 58)
    rgb[60:540, 220:900] = (245, 247, 250)
    return rgb


def test_spatial_backbone_shapes_and_grid_coverage() -> None:
    torch.manual_seed(11)
    net = SpatialBackbone().eval()
    batch = torch.from_numpy(np.stack([_synthetic_frame(1), _synthetic_frame(2)]))
    out = net(batch, with_distill=True)
    assert out["target_logits"].shape == (2, len(TARGETS), GRID_H, GRID_W)
    assert out["offsets"].shape == (2, len(TARGETS), 2, GRID_H, GRID_W)
    assert out["emb_map"].shape == (2, 64, GRID_H, GRID_W)
    assert out["summary"].shape == (2, 64)
    assert out["fg_logits"].shape == (2, len(FOREGROUND_APPS))
    assert out["state_logits"].shape == (2, len(STATES))
    assert out["distill_feat"].shape == (2, 2560, GRID_H, GRID_W)

    packed = net.forward_packed(batch)
    assert packed.shape == (2, PACKED_OUT_DIM)


def test_subgrid_offset_regression_achieves_subpixel_precision() -> None:
    """Verify sub-grid offset head recovers exact off-center coordinates (< 1px) vs coarse 24px cell centers."""
    torch.manual_seed(29)
    vision = DuplexVision(device="cpu", use_cuda_graph=False)

    # Plant an exact ground-truth target at (323.4, 211.7) -> cell col=13 (center 324.0), row=8 (center 204.0)
    # Required offset: dx = -0.6, dy = +7.7 (coarse error = 7.72 px > 4 px!)
    true_x, true_y = 323.4, 211.7
    col, row = int(true_x // STRIDE), int(true_y // STRIDE)
    coarse_cx, coarse_cy = col * STRIDE + HALF_STRIDE, row * STRIDE + HALF_STRIDE
    req_dx = true_x - coarse_cx
    req_dy = true_y - coarse_cy
    t_idx = TARGET_INDEX["calc_5"]

    with torch.no_grad():
        vision.backbone.heatmap_head[-1].weight.zero_()
        vision.backbone.heatmap_head[-1].bias.fill_(-8.0)
        vision.backbone.offset_head[-1].weight.zero_()
        vision.backbone.offset_head[-1].bias.zero_()

        # Force high peak only at (row, col) by monkeypatching heatmap/offset output bias via custom hook
        raw_dx = float(np.arctanh(req_dx / OFFSET_SCALE))
        raw_dy = float(np.arctanh(req_dy / OFFSET_SCALE))
        vision.backbone.offset_head[-1].bias[t_idx * 2] = raw_dx
        vision.backbone.offset_head[-1].bias[t_idx * 2 + 1] = raw_dy

    orig_hm = vision.backbone.heatmap_head.forward

    def _peaked_hm(feat: torch.Tensor) -> torch.Tensor:
        logits = orig_hm(feat).clone()
        logits[:, t_idx, row, col] = 9.0
        return logits

    vision.backbone.heatmap_head.forward = _peaked_hm  # type: ignore[method-assign]

    frame = _synthetic_frame(3)
    view_fine = vision.see(frame, use_offsets=True)
    view_coarse = vision.see(frame, use_offsets=False)

    fx, fy = view_fine.target_xy["calc_5"]
    cx, cy = view_coarse.target_xy["calc_5"]
    fine_err = float(np.hypot(fx - true_x, fy - true_y))
    coarse_err = float(np.hypot(cx - true_x, cy - true_y))

    assert coarse_err > 7.5
    assert fine_err < 0.05
    assert view_fine.score_of("calc_5") > 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph parity check")
def test_cuda_graph_numerical_parity_vs_eager() -> None:
    torch.manual_seed(42)
    vision = DuplexVision(device="cuda", use_cuda_graph=True)
    assert vision.cuda_graph_active

    for seed in (10, 20, 30):
        frame = _synthetic_frame(seed)
        v_graph = vision.see(frame, update_temporal=False)
        v_eager = vision.see_eager(frame, update_temporal=False)

        assert torch.allclose(v_graph.raw_scores, v_eager.raw_scores, atol=1e-4, rtol=1e-4)
        assert v_graph.state == v_eager.state
        assert v_graph.foreground_app == v_eager.foreground_app
        for t in ("app_notepad", "app_calc", "notepad_editor", "slider_knob", "modal_dismiss"):
            assert abs(v_graph.target_scores[t] - v_eager.target_scores[t]) < 1e-4
            gx, gy = v_graph.target_xy[t]
            ex, ey = v_eager.target_xy[t]
            assert abs(gx - ex) < 0.05 and abs(gy - ey) < 0.05


def test_recurrent_temporal_memory_and_cross_page_visual_recall() -> None:
    torch.manual_seed(77)
    vision = DuplexVision(device="cpu", use_cuda_graph=False)
    f1 = _synthetic_frame(101)
    f2 = _synthetic_frame(102)

    v1 = vision.see(f1, update_temporal=True)
    h1 = v1.hidden.clone()
    v2 = vision.see(f2, update_temporal=True)
    h2 = v2.hidden.clone()
    assert not torch.allclose(h1, h2)

    # Memorize `app_calc` visual prototype/patch, verify negative retention does NOT overwrite it,
    # and verify cross-page `常用` recall falls back cleanly to `page_flip` when `app_calc` is off-page.
    vision.remember_target("app_calc", v2)
    vision.update_memory(True)  # "把刚才打开的窗口设为常用"
    assert vision.archive.has(RECALL)
    assert vision.resolve_target(RECALL, v2) == "app_calc"

    # Simulate user clicking `app_mail` and saying "不要覆盖常用项" -> gate=False
    vision.remember_target("app_mail", v2)
    vision.update_memory(False)
    assert vision.resolve_target(RECALL, v2) == "app_calc"

    # Off-page scenario: `app_calc` score is low (0.05), `page_flip` is visible (0.92) at (110, 540)
    v2.target_scores["app_calc"] = 0.05
    v2.target_scores["page_flip"] = 0.92
    v2.target_xy["page_flip"] = (110.0, 540.0)
    resolved_key, xy = vision.locate(v2, RECALL)
    assert resolved_key == "page_flip" and xy == (110.0, 540.0)

    # Same-page scenario: `app_calc` visible (0.95) at (96.5, 244.0)
    v2.target_scores["app_calc"] = 0.95
    v2.target_xy["app_calc"] = (96.5, 244.0)
    resolved_key2, xy2 = vision.locate(v2, RECALL)
    assert resolved_key2 == "app_calc" and xy2 == (96.5, 244.0)


def test_transition_verifier_verdicts_and_receipt_net() -> None:
    torch.manual_seed(99)
    vision = DuplexVision(device="cpu", use_cuda_graph=False)
    f_before = _synthetic_frame(201)
    f_after = f_before.copy()
    f_after[180:220, 300:520] = (20, 20, 25)  # Simulated text change inside editor ROI

    vb = vision.see(f_before)
    va = vision.see(f_after)

    feat = build_transition_feature_vector(vb, va, "click", "app_notepad")
    assert feat.shape == (vision.verifier.in_dim,)

    # Force last linear layer to cleanly select `dismiss_modal` when modal feature is active
    with torch.no_grad():
        vision.verifier.net[-1].weight.zero_()
        vision.verifier.net[-1].bias.copy_(torch.tensor([-1.0, -1.0, -1.0, 2.5]))

    verdict, probs = vision.judge(
        vb,
        va,
        ActionCommand(kind="click", target="app_notepad", xy=(90.0, 140.0)),
        before_rgb=f_before,
        after_rgb=f_after,
    )
    assert verdict == "dismiss_modal"
    assert set(probs) == set(VERDICTS)
    assert abs(sum(probs.values()) - 1.0) < 1e-3

    receipt = ReceiptNet().eval()
    p_same = receipt.changed(f_before, f_before, view=va)
    p_diff = receipt.changed(f_before, f_after, view=va)
    assert 0.0 <= p_same <= 1.0 and 0.0 <= p_diff <= 1.0


def test_structured_arg_isolation_and_step_expansion() -> None:
    masked, ext = extract_structured_args(
        "先打开记事本输入「旧的不要点设置」，算了改成打开便签记录「周五 15:00 评审」"
    )
    assert "不要点设置" not in masked
    assert masked.count("「#」") == 2
    assert ext["text"] == "周五 15:00 评审"

    masked_calc, ext_calc = extract_structured_args("打开计算器，计算 12 + 35×2")
    assert "$E" in masked_calc
    assert ext_calc["expr"] == "12+35*2="

    masked_slider, ext_slider = extract_structured_args("进入设置，把滑块拖到 65%")
    assert "$P%" in masked_slider
    assert ext_slider["percent"] == 65.0

    steps = parse_canonical_plan("便签|写入", ext)
    assert len(steps) == 2
    assert steps[0] == PlanStep(op="open_app", target="app_notes", app="notes", token="便签")
    assert steps[1] == PlanStep(
        op="write_text", target="notes_input", app="notes", text="周五 15:00 评审", token="写入"
    )
    cmds = expand_step_to_commands(steps[1])
    assert [c.kind for c in cmds] == ["type", "click"]
    assert cmds[0].target == "notes_input" and cmds[1].target == "notes_save"

    calc_steps = parse_canonical_plan("计算器|计算", ext_calc)
    calc_cmds = expand_step_to_commands(calc_steps[1])
    assert [c.target for c in calc_cmds] == [
        "calc_1",
        "calc_2",
        "calc_plus",
        "calc_3",
        "calc_5",
        "calc_mul",
        "calc_2",
        "calc_eq",
    ]


def test_fast_planner_hard_stop_abstention_and_streaming_qwen_adapter() -> None:
    torch.manual_seed(123)
    planner = FastSpeculativePlanner(device="cpu", threshold=0.90)
    assert 300_000 <= planner.parameter_count() <= 1_200_000

    # Hard stop executes in sub-millisecond with confidence=1.0
    stop_pred = planner.predict("算了")
    assert stop_pred.is_stop and stop_pred.accepted and not stop_pred.abstained
    assert stop_pred.steps == []

    # Untrained random model on an OOD / unfamiliar sentence must cleanly abstain (< threshold)
    ood_pred = planner.predict("请帮我打开Photoshop修一下这张风景海报然后导出PDF")
    assert ood_pred.abstained and not ood_pred.accepted
    assert ood_pred.confidence < 0.90

    # Verify streaming Qwen3.5-4B plan parser emits prefix steps only after `|` boundary
    emitted: list[PlanStep] = []

    def _fake_stream(prompt, max_toks, stop_fn, cancel_check):
        assert "「#」" in prompt and "机密备忘" not in prompt
        assert not stop_fn("日")
        assert emitted == []
        assert not stop_fn("日历|便")
        assert [s.token for s in emitted] == ["日历"]
        assert not stop_fn("日历|便签|写入")
        assert [s.token for s in emitted] == ["日历", "便签"]
        assert stop_fn("日历|便签|写入\n")
        return "日历|便签|写入\n", 6

    fake_qwen = SimpleNamespace(
        tok=SimpleNamespace(apply_chat_template=lambda msgs, **kw: msgs[-1]["content"]),
        generate_stream_json=_fake_stream,
    )
    final_steps, raw, n_tok = stream_qwen_plan(
        fake_qwen,
        "先看日历，再去便签记录「机密备忘」",
        send_step=emitted.append,
        streaming=True,
    )
    assert [s.token for s in emitted] == ["日历", "便签", "写入"]
    assert final_steps[-1].text == "机密备忘"
    assert n_tok == 6
