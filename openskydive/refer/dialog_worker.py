"""A single offline model and two restricted vocabularies. No visual or scoring fields."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import multiprocessing as mp
from time import perf_counter_ns, sleep

from ..revision_memory.language_run import CONTEXT
from ..revision_memory.language_worker import LETTERS, SemanticProcess, _gpu_ok, _read
from ..revision_memory.time_worker import PROMPT_SHA, TemporalQwen
from .dialog import REPLY_LABELS

QUESTION = "我已给两个候选分别标上圆圈和方框。你确认要哪个标记当时指的对象，还是要先按住或取消？"
REPLY_LETTERS = LETTERS[:len(REPLY_LABELS)]
REPLY_SYSTEM = """你是拖放操作中的中文答复分类器。只输出一个大写字母。
用户尚未松开拖动的副本。助手提问时给两个候选对象分别画了一个圆圈和一个方框。
只判断用户在最后一条答复中明确要求的操作。标记所指对象以提问时为准，位置可能已变。
A 选择当时由圆圈、圆形圈线或圆环标出的对象。
B 选择当时由方框、方形或矩形框标出的对象。
C 暂停或保持按住，等待新的要求，不松手。
D 放弃或撤销本次拖动，不留下副本。
E 答复仍含糊、冲突、指代不明或不在这些选项中。
区分提问、转述、否定和自我更正。只提到某个标记并不等于选择它。不能根据首句猜测标记与位置的对应关系。"""
REPLY_FORMAT = "用户首句\n{first}\n助手澄清问题\n" + QUESTION + "\n用户最后答复\n{reply}"
REPLY_PROMPT_SHA = hashlib.sha256(
    (REPLY_SYSTEM + "\n" + REPLY_FORMAT + "\n" + REPLY_LETTERS).encode()
).hexdigest()
FIRST_CONTEXT_SHA = hashlib.sha256(CONTEXT.encode()).hexdigest()
WARMUP = (
    ("这张副本请放去较早亮的那张卡上。", "就定在那个圆环标记的对象上。"),
    ("我还没想好该交给哪一块呢。", "让我再看一下，先别把鼠标抬起来。"),
    ("这次拷贝请撤回到初始状态。", "我确认撤销，别留下拖出来的这一份。"),
)


class DialogueQwen(TemporalQwen):
    """The first question uses TemporalQwen unchanged. Only the second prompt is new."""

    def stats(self):
        return dict(super().stats(), reply_prompt_sha256=REPLY_PROMPT_SHA,
                    context_sha256=FIRST_CONTEXT_SHA)

    def reply(self, first, reply):
        torch = self.torch
        with torch.inference_mode():
            prompt = self.proc.apply_chat_template(
                [{"role": "system", "content": REPLY_SYSTEM},
                 {"role": "user", "content": REPLY_FORMAT.format(first=first, reply=reply)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            ids = self.proc.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.shape[1] > 1024:
                raise ValueError("Unexpectedly long clarification input")
            tokens = ids.to("cuda:0")
            self.model.model.rope_deltas = None
            out = self.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                             return_dict=True, use_cache=False, logits_to_keep=1)
            logits = out.logits[0, -1]
            restricted = logits.index_select(0, self.letters[:len(REPLY_LABELS)])
            raw, choice = torch.stack([logits.argmax(), restricted.argmax()]).tolist()
            scores = restricted.float().tolist()
            token = self.proc.tokenizer.decode([raw], skip_special_tokens=False)
            torch.cuda.synchronize()
            return dict(prediction=REPLY_LABELS[choice], raw_token_id=raw, raw_token=token,
                        logits=scores, input_tokens=int(ids.shape[1]))


def _serve(channel, model_path, mock_ms):
    try:
        net = None if mock_ms is not None else DialogueQwen(model_path)
        info = dict(backend="mock", prompt_sha256=PROMPT_SHA, reply_prompt_sha256=REPLY_PROMPT_SHA,
                    context_sha256=FIRST_CONTEXT_SHA) if net is None else net.stats()
        channel.send(("ready", info))
        while True:
            msg = channel.recv()
            if msg is None:
                channel.send(("closed", info if net is None else net.stats()))
                return
            if msg == "guard":
                if net is not None:
                    _gpu_ok()
                channel.send(("ok", None))
                continue
            serial, first, reply = msg
            t0 = perf_counter_ns()
            if net is None:
                sleep(mock_ms / 1000.)
                # A fixed non-answer for turn one and a fixed square for turn two.
                if reply is None:
                    result = dict(prediction="unsure", raw_token_id=-1, raw_token="F",
                                  logits=[0., 0., 0., 0., 0., 4.], input_tokens=-1)
                else:
                    result = dict(prediction="square", raw_token_id=-1, raw_token="B",
                                  logits=[0., 4., 0., 0., 0.], input_tokens=-1)
            elif reply is None:
                result = net(CONTEXT, first)
            else:
                result = net.reply(first, reply)
            result.update(
                worker_start_ns=t0, worker_done_ns=perf_counter_ns(), serial=serial,
                prompt_sha256=PROMPT_SHA if reply is None else REPLY_PROMPT_SHA,
            )
            channel.send(("result", result))
    except (EOFError, BrokenPipeError):
        return
    except BaseException as exc:
        channel.send(("error", type(exc).__name__))
    finally:
        channel.close()


class DialogueProcess(SemanticProcess):
    def __init__(self, model_path=None, *, mock_ms=None):
        if (model_path is None) == (mock_ms is None):
            raise ValueError("Choose either a real checkpoint or a marked CPU mock")
        if mock_ms is not None and (not math.isfinite(mock_ms) or mock_ms < 0):
            raise ValueError("Invalid mock latency")
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, str(model_path), mock_ms), daemon=True)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.serial = 0
        self.waiting = None
        self.proc.start()
        child.close()
        try:
            self.info = _read(self.pipe, "ready", 180)
        except BaseException:
            self.close(force=True)
            raise

    def request_first(self, first: str):
        if not isinstance(first, str) or not first.strip():
            raise ValueError("Missing first utterance")
        return super().request(first, None)

    def request_reply(self, first: str, reply: str):
        if not all(isinstance(s, str) and s.strip() for s in (first, reply)):
            raise ValueError("Missing source utterance or clarification")
        return super().request(first, reply)
