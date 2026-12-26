"""Optional Windows Reader endpoint samples. Never change processor affinity."""

import ctypes
import sys
from collections import Counter
from struct import unpack_from

from ..paired.evidence import require

SCHEMA = "win32_cpu_set_efficiency_class_endpoints_v1"


def cpu_classes(raw):
    """Read variable-size SYSTEM_CPU_SET_INFORMATION records, skipping future kinds."""
    offset = 0
    result = {}
    while offset < len(raw):
        require(len(raw) - offset >= 8, "truncated CPU set record")
        size, kind = unpack_from("<II", raw, offset)
        require(8 <= size <= len(raw) - offset, "invalid CPU set record size")
        if kind == 0:
            require(size >= 24, "truncated CPU set")
            group, number, efficiency = unpack_from("<HB3xB", raw, offset + 12)
            key = group, number
            require(key not in result, "ambiguous CPU set identity")
            result[key] = efficiency
        offset += size
    require(result, "missing CPU set inventory")
    return result


class Placement:
    """Private group/number mapping. Export only classes, counts and endpoint equality."""

    def __init__(self):
        require(sys.platform == "win32", "CPU endpoint study requires Windows")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        query = kernel.GetSystemCpuSetInformation
        word = ctypes.c_uint32
        query.argtypes = [
            ctypes.c_void_p,
            word,
            ctypes.POINTER(word),
            ctypes.c_void_p,
            word,
        ]
        query.restype = ctypes.c_int
        n = word()
        ok = query(None, 0, ctypes.byref(n), None, 0)
        # ERROR_INSUFFICIENT_BUFFER is expected for the initial size query.
        require(
            not ok and ctypes.get_last_error() == 122 and 0 < n.value <= 2**22,
            "CPU set size unavailable",
        )
        buf = ctypes.create_string_buffer(n.value)
        require(
            query(buf, len(buf), ctypes.byref(n), None, 0) and n.value <= len(buf),
            "CPU set inventory unavailable",
        )
        self.classes = cpu_classes(buf.raw[: n.value])
        self._current = kernel.GetCurrentProcessorNumberEx
        self._current.restype = None
        self._current.argtypes = [ctypes.c_void_p]

    def manifest(self):
        return {
            "format": SCHEMA,
            "classes": [
                list(pair) for pair in sorted(Counter(self.classes.values()).items())
            ],
        }

    def current(self):
        processor = ctypes.create_string_buffer(4)
        self._current(processor)
        key = unpack_from("<HB", processor)
        require(key in self.classes, "unknown current processor")
        return key

    def endpoints(self, initial):
        final = self.current()
        return {
            "before_class": self.classes[initial],
            "after_class": self.classes[final],
            "same_processor": initial == final,
        }


def verify_placement(manifest, spans):
    """Validate all endpoint pairs or require the historical timestamp-only format."""
    if "reader_placement" not in manifest:
        require(
            all(set(s) == {"start", "end"} for s in spans), "undeclared CPU endpoints"
        )
        return
    info = manifest["reader_placement"]
    require(
        type(info) is dict
        and set(info) == {"format", "classes"}
        and info["format"] == SCHEMA
        and type(info["classes"]) is list
        and info["classes"],
        "CPU endpoint declaration",
    )
    classes = {}
    for pair in info["classes"]:
        require(
            type(pair) is list
            and len(pair) == 2
            and type(pair[0]) is int
            and 0 <= pair[0] <= 255
            and type(pair[1]) is int
            and pair[1] > 0
            and pair[0] > max(classes, default=-1),
            "invalid CPU class inventory",
        )
        classes[pair[0]] = pair[1]
    for span in spans:
        require(
            set(span)
            == {"start", "end", "before_class", "after_class", "same_processor"},
            "missing or unexpected CPU fields",
        )
        a, b = span["before_class"], span["after_class"]
        same = span["same_processor"]
        require(
            type(a) is int
            and type(b) is int
            and a in classes
            and b in classes
            and type(same) is bool
            and (a == b if same else a != b or classes[a] > 1),
            "impossible CPU endpoints",
        )
