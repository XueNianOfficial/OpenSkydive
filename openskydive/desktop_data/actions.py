"""Static label extraction. Never import, compile, evaluate or execute corpus actions."""

from __future__ import annotations

import ast
import math
import re
import unicodedata
from dataclasses import dataclass

from .common import HEIGHT, WIDTH

CLASSES = ("click", "double_click", "right_click", "drag", "scroll", "type", "key", "move", "stop")
COORDINATE = frozenset(("click", "double_click", "right_click", "drag", "scroll", "move"))
HISTORY = 8
POINT_CALLS = {
    "click": "click", "doubleClick": "double_click", "rightClick": "right_click", "moveTo": "move",
}


@dataclass(frozen=True, slots=True)
class Action:
    action: str = "unknown"
    xy: tuple[float, float] | None = None

    def canvas(self, box: tuple[int, int, int, int]) -> dict:
        pair = [0.0, 0.0]
        if self.xy is not None:
            x, y = self.xy
            left, top, w, h = box
            pair = [(left + w * x) / WIDTH, (top + h * y) / HEIGHT]
        return {"action": self.action, "xy": pair, "xy_valid": self.xy is not None}


UNKNOWN = Action()


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError


def _number(node: ast.expr) -> float:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    _require(isinstance(node, ast.Constant) and type(node.value) in (int, float))
    value = sign * float(node.value)
    _require(math.isfinite(value))
    return value


def _text(node: ast.expr, limit: int = 8192) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is str and len(node.value) <= limit


def _point(call: ast.Call, *, drag: bool = False) -> tuple[float, float]:
    kw = {k.arg: k.value for k in call.keywords}
    _require(not call.args and len(kw) == len(call.keywords))
    if drag:
        button = kw.pop("button")
        _require(_text(button, 6) and button.value in ("left", "middle", "right"))
    _require(set(kw) == {"x", "y"})
    x, y = _number(kw["x"]), _number(kw["y"])
    _require(0 <= x <= 1 and 0 <= y <= 1)
    return x, y


def _key_call(name: str, call: ast.Call) -> None:
    kw = {k.arg: k.value for k in call.keywords}
    _require(len(kw) == len(call.keywords))
    if name == "write":
        _require(not call.args and set(kw) == {"message"} and _text(kw["message"]))
    elif name == "press":
        _require(len(call.args) == 1 and _text(call.args[0], 64) and set(kw) <= {"presses"})
        if kw:
            repeats = _number(kw["presses"])
            _require(1 <= repeats <= 10000 and repeats.is_integer())
    else:
        _require(name == "hotkey" and len(call.args) == 1 and not kw)
        keys = call.args[0]
        _require(isinstance(keys, ast.List) and 1 <= len(keys.elts) <= 12)
        _require(all(_text(key, 64) for key in keys.elts))


def parse_action(code: object) -> Action:
    """Match complete statement shapes. A partial match can never produce a target."""
    if type(code) is not str or not 0 < len(code) <= 8192:
        return UNKNOWN
    try:
        statements = ast.parse(code.strip(), mode="exec").body
        _require(1 <= len(statements) <= 32)
        calls, names = [], []
        for node in statements:
            _require(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call))
            call = node.value
            fun = call.func
            _require(isinstance(fun, ast.Attribute) and isinstance(fun.value, ast.Name))
            if fun.value.id == "computer" and fun.attr == "terminate":
                _require(len(statements) == 1 and not call.args and len(call.keywords) == 1)
                status = call.keywords[0]
                _require(status.arg == "status" and _text(status.value, 32))
                return Action("stop")
            _require(fun.value.id == "pyautogui")
            calls.append(call)
            names.append(fun.attr)
        if len(calls) == 1 and names[0] in POINT_CALLS:
            return Action(POINT_CALLS[names[0]], _point(calls[0]))
        if names == ["moveTo", "dragTo"]:
            _point(calls[1], drag=True)
            return Action("drag", _point(calls[0]))  # pickup point, not release point
        if names[0] == "moveTo" and names[1:] in (["scroll"], ["hscroll"], ["hscroll", "scroll"]):
            for call in calls[1:]:
                _require(len(call.args) == 1 and not call.keywords)
                _require(abs(_number(call.args[0])) <= 100000)
            return Action("scroll", _point(calls[0]))
        for name, call in zip(names, calls, strict=True):
            _key_call(name, call)
        return Action("type" if "write" in names else "key")
    except (SyntaxError, KeyError, TypeError, ValueError, RecursionError, OverflowError):
        return UNKNOWN


# Keep only the task's first sentence. Remove addresses and opaque identifiers.
FIRST_SENTENCE = re.compile(r"(?<=[。！？!?])|(?<=\.)(?=\s|$)|[\r\n]")
REDACTIONS = [
    re.compile(r"(?i)(?:https?://|ftp://|www\.)[^\s<>]+"),
    re.compile(r"(?i)[^\s@<>]+@[^\s@<>]+|(?<!\w)@[\w.-]+"),
    re.compile(r"(?i)(?:[a-z]:[\\/]|\\\\|/(?:home|users|var|mnt)/|~/)[^\r\n]*"),
    re.compile(r"(?i)\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b|\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    re.compile(r"(?i)\b(?:[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{16,})\b"),
    re.compile(r"(?i)\b(?:desktop|laptop|macbook|iphone|ipad|android)[-_][\w.-]+"),
    re.compile(r"\+?(?:\d[\s().-]*){7,}|\b[\w+/=-]{28,}\b", flags=re.ASCII),
    re.compile(r"""["“‘「『《][^"”’」』》\n]{1,512}["”’」』》]"""),
    re.compile(r"(?<!\w)'[^'\n]{1,512}'(?!\w)"),
]
SENSITIVE = re.compile(
    r"(?i)\b(?:password|passcode|passwd|user[-_ ]?name|log[- ]?in|sign[- ]?in|"
    r"account|credential|secret|token|api[-_ ]?key|private[-_ ]?key|phone|"
    r"contact|address|email|e-mail|credit card|social security|passport|"
    r"serial number|device id|verification code|pin code|my name|mobile|street|passphrase|"
    r"zip code|post code|postal code|my profile|pyautogui|computer\.terminate)\b|"
    r"\b(?:thought|action|reflection)\s*:|\b[xy]\s*[:=]\s*-?\d+|"
    r"\(\s*\d{2,4}\s*,\s*\d{2,4}\s*\)|"
    r"密码|密钥|账号|帐号|账户|手机号|电话|身份证|银行卡|收件人|地址|联系人|"
    r"验证码|用户名|电子邮件|邮箱|登录|我的名字|设备名|序列号"
)


def instruction_text(value: object) -> str:
    if type(value) is not str or len(value) > 16384:
        return ""
    text = unicodedata.normalize("NFKC", value.strip())
    text = FIRST_SENTENCE.split(text, maxsplit=1)[0]
    if SENSITIVE.search(text):
        return ""
    for redact in REDACTIONS:
        text = redact.sub(" [redacted] ", text)
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())[:512]
    return text if len(text.replace("[redacted]", "").strip()) >= 3 else ""


def task_key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())
