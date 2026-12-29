"""Reachability tests for the offline T3 counterfactual. No policy calls or physical I/O."""
from itertools import product
import unittest

from openskydive.revision_memory.clock_audit_action import earliest


class TestReachability(unittest.TestCase):
    def test_pending_move_is_counted(self):
        prefix=[0]*9+[1]
        tape=earliest(prefix,3,7,4,0,0)
        self.assertEqual(tape[9:14],[1,1,1,1,3])
        self.assertEqual(tape.index(3)+3,16)

    def test_late_effect_infeasible(self):
        self.assertNotIn(3, earliest([0]*10,3,7,4,0,0))

    def test_same_tick_swap_precedes_drop(self):
        self.assertEqual(earliest([1]*4,1,4,5,1,1)[4],3)

    def test_no_second_terminal(self):
        with self.assertRaisesRegex(ValueError,"prior terminal"):
            earliest([0,3],1,6,4,1,0)

    def test_reachability_matches_dynamic_program(self):
        for lag,gate,swap,side,ready,sign in product(range(1,4),range(5,8),range(2),range(2),range(4,17),(1,2)):
            pos=-4 if sign==1 else 4
            positions={pos}
            first=None
            for step in range(ready,16):
                if step>=gate and step+lag<=16 and (4 if side^swap else -4) in positions:
                    first=step
                    break
                positions={max(-5,min(5,x+d)) for x in positions for d in (-1,0,1)}
            prefix=[sign]*4+[0]*(ready-4)
            tape=earliest(prefix,lag,gate,4,swap,side)
            self.assertEqual(len(tape),16)
            self.assertEqual(tape[:ready],prefix)
            self.assertEqual(tape.index(3) if 3 in tape else None,first)
