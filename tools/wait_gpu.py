"""Read-only idle guard. No CUDA context or GPU allocation."""
import argparse
import subprocess
import time
from datetime import datetime


def sample(index=0):
    line = subprocess.check_output(
        ["nvidia-smi", f"--id={index}", "--query-gpu=utilization.gpu,memory.free",
         "--format=csv,noheader,nounits"], text=True, timeout=10
    ).strip()
    return tuple(int(field) for field in line.split(","))


def wait_idle(index=0, max_util=15, min_free=20480, seconds=30, interval=5):
    start = last_log = None
    while True:
        util, free = sample(index)
        now = time.monotonic()
        ok = util <= max_util and free >= min_free
        if not ok:
            start = None
        elif start is None:
            start = now
        idle = 0 if start is None else now - start
        if ok or last_log is None or now - last_log >= 300:
            print(datetime.now().isoformat(timespec="seconds"),
                  f"GPU {index}: {util}% free={free}MiB idle={idle:.1f}s", flush=True)
            last_log = now
        if ok and idle >= seconds:
            return
        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--max-util", type=int, default=15)
    parser.add_argument("--min-free", type=int, default=20480, help="MiB")
    parser.add_argument("--seconds", type=int, default=30)
    wait_idle(**vars(parser.parse_args()))
