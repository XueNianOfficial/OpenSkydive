"""Run the unmodified whole-message routes with either live or recorded replies."""

from dataclasses import asdict

from ..duplex import APP_NAMES, RECALL
from ..duplex.streams import (
    DuplexInterrupt,
    PlanStep,
    extract_instruction,
    split_memory_instruction,
    stream_qwen_plan,
)
from ..duplex.v3_language_route import (
    decode_complete_v3,
    decode_contextual_navigation_v3,
    decode_symbolic_v3,
)
from ..paired.evidence import require
from . import ARMS


def never_cancel():
    # These are isolated, complete requests. No runtime cancellation is simulated.
    return False


def chinese(model, text):
    """Same preprocessing and buffered fallback as LanguageStream without the fast planner."""
    steps = []
    try:
        if DuplexInterrupt.is_hard_stop(text):
            return {"status": "stop", "reason": "explicit hard stop", "steps": []}
        sanitized, payloads = extract_instruction(text)
        command, memory = split_memory_instruction(sanitized)
        if not command and memory is not None:
            steps.append(PlanStep("memorize", RECALL, text))
        else:
            raw, _ = stream_qwen_plan(
                model, command, payloads, False, steps.append, never_cancel
            )
            if memory is not None and raw != "-":
                steps.append(PlanStep("memorize", RECALL, text))
    except ValueError as exc:
        require(not steps, "unexpected emission from a failed buffered plan")
        return {"status": "invalid", "reason": str(exc), "steps": []}
    return {
        "status": "ready" if steps else "abstain",
        "reason": "buffered Duplex plan" if steps else "empty Duplex plan",
        "steps": [
            [s.op, s.target, s.text, s.value, s.save if s.op == "write_text" else None]
            for s in steps
        ],
    }


def route(arm, model, source, *, withhold_identity=False):
    require(arm in ARMS, "unknown route")
    text = source.text.strip()
    if arm == "chinese":
        return chinese(model, text)
    if arm == "contextual":
        ctx = source.context
        kwargs = {}
        if ctx is not None and not withhold_identity:
            # A synthetic replay of the supplied caller fields. No independent
            # live identity, guessed predecessor or permission to operate a page.
            kwargs = {
                "request_session": ctx.current_session,
                "request_version": ctx.current_version,
            }
        out = decode_contextual_navigation_v3(
            model, text, never_cancel, revision_context=ctx, **kwargs
        )
    else:
        decode = decode_complete_v3 if arm == "complete" else decode_symbolic_v3
        out = decode(model, text, never_cancel)
    return {
        "status": out.status,
        "reason": out.reason,
        "steps": [list(s) for s in out.steps],
    }


def request(source):
    return asdict(source)


def expected_steps(example):
    return [["open", app, "", None, None] for app in example.expected]


def reference(arm, example):
    """Injected CPU control. Never called by the live collector."""
    require(example.label == "explicit" and example.expected, "reference not defined")
    if arm == "chinese":
        return "|".join(APP_NAMES[a] for a in example.expected)
    tokens = "|".join("OPEN:" + a.upper() for a in example.expected)
    return tokens if arm == "symbolic" else f"PLAN\n{tokens}\nEND"


class Template:
    """Reconstruct the pinned chat template without loading Qwen or any tokenizer."""

    @staticmethod
    def apply_chat_template(
        messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        require(
            not tokenize
            and add_generation_prompt
            and not enable_thinking
            and [m["role"] for m in messages] == ["system", "user"],
            "chat flags changed",
        )
        return (
            "".join(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
            )
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )


class Reply:
    """No GPU. Capture the actual prompt and limit for independent transport replay."""

    tok = Template()

    def __init__(self, raw, tokens=1):
        self.raw, self.tokens = raw, tokens
        self.call = None

    def generate_stream_json(self, prompt, limit, stop, cancelled):
        if self.call is not None or stop is not None or cancelled():
            raise AssertionError("changed one-shot transport")
        self.call = {"prompt": prompt, "limit": limit}
        return self.raw, self.tokens


def control(arm, example, *, withhold_identity=False):
    # On non-explicit cases this probes only whether the route invokes the
    # decoder. The sentinel is never treated as a target or a scored reply.
    sentinel = {"chinese": "-", "symbolic": "ABSTAIN"}.get(arm, "ABSTAIN\nEND")
    raw = reference(arm, example) if example.expected else sentinel
    model = Reply(raw)
    out = route(arm, model, example.source, withhold_identity=withhold_identity)
    return {
        "source_admitted": model.call is not None,
        "reference": raw if example.expected else None,
        "result": out if example.expected or model.call is None else None,
        "reference_accepted": (
            out["status"] == "ready" and out["steps"] == expected_steps(example)
        )
        if example.expected
        else None,
    }
