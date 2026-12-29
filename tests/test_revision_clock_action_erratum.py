"""The T3 correction accepts only exact Boolean outcomes represented by integers or CSV text."""
import unittest

from openskydive.revision_memory.clock_audit_action_erratum import FIELD, binary, differences, match


class TestCorrection(unittest.TestCase):
    def test_mixed_wire_types(self):
        self.assertEqual(binary(0),binary("0"))
        self.assertEqual(binary(1),binary("1"))
        self.assertNotEqual(binary(0),binary("1"))

    def test_invalid_effect(self):
        for bad in (True,None,1.0,-1,"01","2"," 1","nan"):
            with self.assertRaises(ValueError):
                binary(bad)

    def test_secondary_change_rejected(self):
        old={FIELD:0,"another":8}
        differences(old,{FIELD:7,"another":8})
        with self.assertRaises(ValueError):
            differences(old,{FIELD:7,"another":9})
        with self.assertRaises(ValueError):
            differences(old,{FIELD:7,"another":8.0})

    def test_corruption_rejected(self):
        row=dict(rank=0,role="onset",truth="time",history=1,clock=0,swap=1,receipt=2,
                 ok="1",issued="0"*16,available=5,target=1)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            match([row,row],"onset")
        with self.assertRaisesRegex(ValueError,"Damaged"):
            match([dict(row,issued="B"*16)],"onset")
        with self.assertRaisesRegex(ValueError,"Missing"):
            match([row],"onset")
