"""Synthetic, standard-library-only checks for the offline selection command."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from openskydive.desktop_data import video_selection as selection

SYNTHETIC_DIGEST = "facaeeb754e246653f5b2d5766191bcd5216b14ad34bc2143e2eb6e6fca17efb"


def record(index, app="excel", seconds=100):
    return dict(file_name=f"demo{index:07d}.mp4", category=app,
                num_segments=1, trimmed_duration=seconds)


def jsonl(rows):
    return b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in rows)


class CandidateTests(unittest.TestCase):
    def test_rank_is_seeded_with_the_full_relative_path(self):
        rows = [record(i) for i in range(70)]
        expected = []
        for row in rows:
            path = "data/excel/" + row["file_name"]
            key = hashlib.sha256(("20261228.public.desktop.r1|" + path).encode("utf-8")).hexdigest()
            expected.append((key, path))
        result = selection.select_app("excel", jsonl(reversed(rows)))
        self.assertEqual([(x["key"], x["path"]) for x in result], sorted(expected)[:48])
        self.assertEqual(result, selection.select_app("excel", jsonl(rows)))

    def test_endpoints_and_number_types_are_preserved(self):
        rows = [record(i) for i in range(46)] + [record(46, seconds=75), record(47, seconds=720.0)]
        result = selection.select_app("excel", jsonl(rows))
        times = {x["duration"]: type(x["duration"]) for x in result}
        self.assertEqual(times, {75: int, 100: int, 720: float})

    def test_ineligible_rows_cannot_fill_a_quota(self):
        base = [record(i) for i in range(47)]
        for extra in (record(47, "vscode"), record(47, seconds=74.99), record(47, seconds=720.01),
                      record(47, seconds="100"), record(47) | {"num_segments": 2},
                      record(47) | {"num_segments": True}, {"category": "excel"}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "fewer than 48"):
                selection.select_app("excel", jsonl([*base, extra]))

    def test_rejects_duplicate_or_untrusted_paths(self):
        base = [record(i) for i in range(48)]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            selection.select_app("excel", jsonl([*base, record(0)]))
        name = record(50)["file_name"]
        for filename in ("../" + name, "..\\" + name, "a.mp4", name.replace(".mp4", ".mov")):
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, "unsafe"):
                selection.select_app("excel", jsonl([*base, record(50) | {"file_name": filename}]))


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.output = self.root / "acceptance/video-selection-v1.json"
        self.metadata = self.root / "sources/computer-use-large/data"
        hashes = {}
        for app in selection.METADATA_SHA256:
            path = self.metadata / app / "metadata.jsonl"
            path.parent.mkdir(parents=True)
            contents = jsonl(record(i, app) for i in range(52))
            path.write_bytes(contents)
            hashes[app] = hashlib.sha256(contents).hexdigest()
        self.enterContext(patch.dict(selection.METADATA_SHA256, hashes))
        self.console = self.enterContext(redirect_stdout(io.StringIO()))

    def test_bytes_and_application_order(self):
        data = selection.rebuild(self.root)
        manifest = json.loads(data)
        self.assertEqual([x["app"] for x in manifest["items"]],
                         ["vscode"] * 48 + ["excel"] * 48 + ["blender"] * 48)
        self.assertEqual(manifest["revision"], "b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9")
        self.assertEqual(data, json.dumps(manifest, indent=2).replace("\n", "\r\n").encode())
        self.assertEqual(hashlib.sha256(data).hexdigest(), SYNTHETIC_DIGEST)

    def test_rejects_changed_metadata_before_writing(self):
        with (self.metadata / "blender/metadata.jsonl").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(SystemExit, "metadata SHA-256 mismatch"):
            selection.main([str(self.root)])
        self.assertFalse(self.output.exists())

    def test_rejects_unexpected_output_digest_before_writing(self):
        with self.assertRaisesRegex(SystemExit, "Unexpected selection SHA-256"):
            selection.main([str(self.root)])
        self.assertFalse(self.output.exists())

    def test_oversized_metadata_fails_even_with_matching_pin(self):
        with patch.object(selection, "MAX_METADATA_BYTES", 10):
            with self.assertRaisesRegex(SystemExit, "metadata SHA-256 mismatch"):
                selection.main([str(self.root)])
        self.assertFalse(self.output.exists())

    def test_check_never_creates_files_and_custom_output_is_isolated(self):
        output = self.root / "private/rebuilt.json"
        args = [str(self.root), "--output", str(output)]
        with patch.object(selection, "SELECTION_SHA256", SYNTHETIC_DIGEST):
            with self.assertRaisesRegex(SystemExit, "Cannot access"):
                selection.main([*args, "--check"])
            self.assertFalse(output.parent.exists())
            selection.main(args)
            selection.main([*args, "--check"])
            self.assertFalse(self.output.exists())
            self.assertEqual(output.read_bytes(), selection.rebuild(self.root))

    def test_create_and_read_only_check(self):
        with patch.object(selection, "SELECTION_SHA256", SYNTHETIC_DIGEST):
            args = [str(self.root)]
            selection.main(args)
            self.assertEqual(self.output.read_bytes(), selection.rebuild(self.root))
            selection.main([*args, "--check"])
            self.assertIn("items=144", self.console.getvalue())
            self.assertNotIn(".mp4", self.console.getvalue())
            self.output.write_bytes(b"keep me")
            with self.assertRaisesRegex(SystemExit, "overwrite"):
                selection.main(args)
            with self.assertRaisesRegex(SystemExit, "differs"):
                selection.main([*args, "--check"])
            self.assertEqual(self.output.read_bytes(), b"keep me")


if __name__ == "__main__":
    unittest.main()
