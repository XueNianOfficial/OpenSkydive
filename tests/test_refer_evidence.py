"""Check relative timing and exact unpacking without accessing any held material."""
import numpy as np
import pytest

from tools import refer_evidence as proof


def fake_arrays(folder, **damage):
    fields = {k: np.zeros(proof.SHAPE, dtype=kind) for k, kind in proof.DTYPES.items()}
    fields["marker"].fill(-2)
    fields["x"].fill(-1)
    fields["y"].fill(-1)
    fields["bind_ns"].fill(731201)
    fields["locate_ns"].fill(11250009)
    fields["memory"].fill(1231)
    fields["margin"].fill(.423456789)
    fields["confidence"].fill(.987654321)
    idx = (1, 0, 2, 2, 0, 1)
    fields["x"][idx] = 163
    fields["y"][idx] = 90
    fields["marker"][idx] = 1
    for k, value in damage.items():
        fields[k].fill(value)
    path = folder/"visual.npz"
    np.savez_compressed(path, **fields)
    return path


def test_relative_times_do_not_keep_host_clocks():
    sample = dict(received_ns=700010028, ready_ns=700014037, worker_start_ns=700010333,
                  elapsed_ns=4009, input_tokens=412)
    relative = proof.relative(dict(id="demo", first=sample, reply=sample))
    assert relative["first"] == relative["reply"]
    assert relative["first"] == dict(received_ns=0, ready_ns=4009, worker_start_ns=305,
                                     elapsed_ns=4009, input_tokens=412)
    assert sample["received_ns"] == 700010028


def test_readout_decodes_actual_measurement_units(tmp_path):
    path = fake_arrays(tmp_path)
    outputs = proof.read_group(tmp_path, "challenge", 1)
    assert len(outputs) == 288
    o = outputs["swap", "ink1", 40211, "learned", 1]
    assert o.xy == (163, 90) and o.marker == 1 and o.memory_bytes == 1231
    assert o.margin == .423456789 and o.confidence == .987654321
    assert o.bind_ns == 731201 and o.locate_ns == 11250009
    silent = outputs["swap", "order", 40211, "learned", 1]
    assert silent.xy is None and silent.marker is None
    times = proof.visual_time(proof.arrays(path, proof.sha(path)))
    assert sum(v["n"] for k, v in times.items() if k.endswith("/bind")) == 27648
    assert sum(v["n"] for k, v in times.items() if k.endswith("/locate")) == 55296
    assert all(v["p95_ms"] == 11.981210 for k, v in times.items() if k.endswith("/total"))


@pytest.mark.parametrize("corrupt", [
    {"bind_ns": 0}, {"locate_ns": -1}, {"x": 384}, {"marker": 0}, {"confidence": np.nan},
])
def test_changed_arrays_cannot_create_new_observations(corrupt, tmp_path):
    path = fake_arrays(tmp_path, **corrupt)
    with pytest.raises(ValueError):
        proof.arrays(path, proof.sha(path))
