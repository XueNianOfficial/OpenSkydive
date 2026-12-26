"""Audit replay and the zero-slack control for a last-moment observation."""

import gzip

from openskydive.flow import predispatch as study


def test_paired_archive_and_microsecond_boundary():
    data = study.run()
    assert study.encode(data) == gzip.decompress(
        study.epoch.ARCHIVE.with_name("predispatch.json.gz").read_bytes()
    )
    assert len(data["phase"]) == 24
    for key, codes in data["phase"].items():
        scene, _, at, order = key.split("/")
        timely = at == "162000" and order == "read_first"
        assert codes == ("H" if scene == "stable" else "V" if timely else "M") * 96


def test_identical_looking_replacement_cannot_be_vetoed():
    # Replacing a widget with a visually identical one changes its semantic ID
    # but no input to this controller. A fresh frame cannot attest to identity.
    for p in study.cancel.proposals():
        # The synthetic renderer sees only position and appearance. Keep
        # identity on the scorer side even after the object is replaced.
        def evaluate(ids, proposal):
            times = (study.cancel.FRAME, study.pixels.PROBE)
            objects = {id_: proposal.current for id_ in ids}
            frames = tuple(
                study.pixels.Sample(
                    t, t, t, study.render(objects[id_], proposal.pointer, "hotspot")
                )
                for t, id_ in zip(times, ids, strict=True)
            )
            action, *_ = study.pixels.decide(frames, 2, 0)
            return (
                tuple(f.pixels.tobytes() for f in frames),
                action,
                action == "dispatch" and ids[0] == ids[1],
            )

        old = evaluate(("a", "a"), p)
        new = evaluate(("a", "b"), p)
        assert old[:2] == new[:2]
        assert old[2] and not new[2]
