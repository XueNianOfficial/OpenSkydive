"""Single-threaded CPU recognizer in a separate process, isolated from VAD pacing."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import multiprocessing as mp
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from .synth import RATE, silence

MODEL = "csukuangfj/sherpa-onnx-streaming-paraformer-zh"
REVISION = "2a7f71bb58885c1b522ed4e683abd397355d9fc4"
SHA256 = {
    "decoder.int8.onnx": "f3cca9f77bb9d93c8fcbfb63ae617b6b1ee96818df3aa3b151c40658fe38594f",
    "encoder.int8.onnx": "81a70226a8934e6ed92aa1d4fc486b428b5398e2f2619ed4897b7294cab90e9a",
    "tokens.txt": "59aba8873a2ed1e122c25fee421e25f283b63290efbde85c1f01a853d83cb6e6",
}
PAD_MS = 660


def load(folder):
    import sherpa_onnx

    for name, digest in SHA256.items():
        with (folder / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed offline speech model file {name}")
    return sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=str(folder / "tokens.txt"),
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        num_threads=1, provider="cpu", sample_rate=RATE, feature_dim=80,
        enable_endpoint_detection=False, decoding_method="greedy_search",
    )


class Decoder:
    def __init__(self, network):
        self.network = network
        self.pad = silence(PAD_MS)
        self.steps = []
        self.segment = 0
        self._reset()

    def _reset(self):
        self.stream = self.network.create_stream()
        self.text = ""

    def _step(self, chunk_ms, samples, final):
        started = now()
        self.stream.accept_waveform(RATE, samples)
        if final:
            self.stream.input_finished()
        accepted = now()
        n = 0
        while self.network.is_ready(self.stream):
            self.network.decode_stream(self.stream)
            n += 1
        text = self.network.get_result(self.stream)
        computed = now()
        self.steps.append([chunk_ms, started, accepted, computed, n, int(final)])
        if final or text != self.text:
            self.text = text
            return dict(kind="final" if final else "partial", text=text, segment=self.segment,
                        chunk_ms=chunk_ms, computed_ns=computed)

    def consume(self, chunk_ms, samples, finish):
        partial = self._step(chunk_ms, samples, False)
        if partial is not None:
            yield partial
        if finish:
            # Pad the decoder only. No new source audio is consumed or timestamped.
            yield self._step(chunk_ms, self.pad, True)
            self.segment += 1
            self._reset()


def _server(folder, incoming, outgoing):
    try:
        start = now()
        network = load(folder)
        outgoing.send(("ready", dict(load_ns=now()-start, sherpa=version("sherpa-onnx"),
                                     sherpa_core=version("sherpa-onnx-core"))))
        decoder = error = None
        while True:
            op, *args = incoming.get()
            if op == "close":
                break
            if op == "arm":
                decoder, error = Decoder(network), None
                outgoing.send(("armed", None))
            elif op == "finish":
                outgoing.send(("done", dict(steps=decoder.steps, error=error)))
                decoder = None
            elif op == "audio":
                if error is not None:
                    continue
                chunk_ms, buf, terminal = args
                try:
                    for event in decoder.consume(chunk_ms, np.frombuffer(buf, np.float32), terminal):
                        outgoing.send(("event", event))
                except Exception as exc:
                    # The front end keeps receiving audio, even on a decoding failure.
                    error = dict(chunk_ms=chunk_ms, type=type(exc).__name__)
            else:
                raise ValueError("Unexpected decoder message")
    except Exception as exc:
        outgoing.send(("error", type(exc).__name__))
    finally:
        outgoing.close()


class CPU:
    """One persistent ASR process. Only the receiver thread blocks on inference."""
    def __init__(self, model_dir):
        ctx = mp.get_context("spawn")
        self.incoming = ctx.Queue()
        self.outgoing, writer = ctx.Pipe(duplex=False)
        self.proc = ctx.Process(target=_server, args=(Path(model_dir), self.incoming, writer),
                                name="local-paraformer", daemon=True)
        self.proc.start()
        writer.close()
        try:
            self.info = self._expect("ready")
        except BaseException:
            self.close()
            raise

    def _receive(self):
        if not self.outgoing.poll(90):
            raise TimeoutError("Speech process stopped responding")
        kind, reply = self.outgoing.recv()
        if kind == "error":
            raise RuntimeError(f"Offline speech process failed ({reply})")
        return kind, reply

    def _expect(self, expected):
        kind, reply = self._receive()
        if kind != expected:
            raise RuntimeError(f"Expected {expected}, received {kind}")
        return reply

    def arm(self):
        self.incoming.put(("arm",))
        self._expect("armed")

    def submit(self, chunk_ms, block, terminal):
        # Queue has its own feeder. No pipe writes and no decoder work in this call.
        self.incoming.put_nowait(("audio", chunk_ms, block.tobytes(), terminal))

    def finish(self):
        self.incoming.put_nowait(("finish",))

    def receive(self, emit):
        while True:
            kind, reply = self._receive()
            if kind == "done":
                return reply
            if kind != "event":
                raise RuntimeError("Unexpected decoder state")
            emit(reply)

    def close(self):
        if self.proc.is_alive():
            self.incoming.put(("close",))
            self.proc.join(5)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()
        self.incoming.cancel_join_thread()
        self.incoming.close()
        self.outgoing.close()
