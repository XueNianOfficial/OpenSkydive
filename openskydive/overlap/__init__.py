"""Isolated Reader/Qwen diagnostics. No live capture or action interface."""

PROTOCOL = "9c61613395b416ef40f3f5f66fb572c657ddf509"
DOCS = {
    "OVERLAP_PROTOCOL.md": "46b54fc640b846cd98de3e168b631726cf47e3399f6092d434c0568cb3efacc2",
    "OVERLAP_PROTOCOL.en.md": "37fcb347ba0c087c4a00e130f3c8dda2138d56699cc4030f6b38c7a5c90c2105",
}
SEEDS = range(78301, 78317)
TEXT = "打开搜索，然后进入邮件"
MODES = ("graph", "native")
PHASES = ("warm1", "warm2", "measure")
SUITE = "short-overlap-v1"
SCOPE = "fixed_synthetic_rgb_live_reader_and_qwen_no_actions"
OBSERVER = "21bd8fc18b235bebf09edc70d2e63f7548423c772d7d16a0e6fbaa5d78a853e1"
NSYS_OPTIONS = (
    "--trace=cuda,nvtx",
    "--sample=none",
    "--cpuctxsw=none",
    "--cuda-trace-scope=process-tree",
    "--cuda-graph-trace=node:host-only",
    "--capture-range=cudaProfilerApi",
    "--capture-range-end=stop",
    "--kill=false",
    "--wait=all",
    "--export=sqlite",
    "--force-overwrite=false",
)


def order(mode, traced):
    if mode not in MODES or type(traced) is not bool:
        raise ValueError("invalid overlap workload")
    return [
        {
            "phase": p,
            "mode": mode,
            "trace_requested": traced,
            "seeds": list(SEEDS),
            "text": TEXT,
        }
        for p in PHASES
    ]
