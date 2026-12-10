import contextlib
import io
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
sys.path.insert(0, PACKAGE_DIR)

import glycan_ring_analysis as drc  # noqa: E402


def run_main(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        drc.main(argv)
    return buf.getvalue()


class SixMemberedRingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_4kyt_phase_inside_widened_half_chair_window_is_half_chair(self):
        stdout = run_main([os.path.join(DATA, "4kyt_carbs_D_1.pdb"), "--ring", "0", "--output", self.out])
        self.assertIn("Found 4 solutions", stdout)
        self.assertIn("['Half-chair', 'Half-chair', 'Half-chair', 'Half-chair']", stdout)

    def test_5gtg_envelope_input_gives_four_envelope_solutions(self):
        stdout = run_main([os.path.join(DATA, "5gtg_carbs_I_2.pdb"), "--ring", "0", "--output", self.out])
        self.assertIn("Found 4 solutions", stdout)
        self.assertIn("['Envelope', 'Envelope', 'Envelope', 'Envelope']", stdout)

    def test_4ret_boat_input_gives_boat_and_chair_solutions(self):
        stdout = run_main([os.path.join(DATA, "4ret_carbs_I.pdb"), "--ring", "0", "--output", self.out])
        self.assertIn("Found 4 solutions", stdout)
        self.assertIn("['Boat', 'Chair', 'Boat', 'Chair']", stdout)

    def test_1abr_skew_boat_input_gives_eight_solutions(self):
        stdout = run_main([os.path.join(DATA, "1abr_carbs_C_4.pdb"), "--ring", "0", "--output", self.out])
        self.assertIn("Found 8 solutions", stdout)
        self.assertIn("['Skew-boat', 'Skew-boat', 'Skew-boat', 'Skew-boat', 'Boat', 'Chair', 'Boat', 'Chair']", stdout)

    def test_output_names_follow_input_stem(self):
        run_main([os.path.join(DATA, "5gtg_carbs_I_2.pdb"), "--ring", "0", "--output", self.out])
        names = sorted(os.listdir(self.out))
        self.assertEqual(names, [f"5gtg_carbs_I_2_six_ring_sol{k}.pdb" for k in range(len(names))])


class FiveMemberedRingTests(unittest.TestCase):
    def test_scan_writes_rotated_pdbs_named_after_input(self):
        with tempfile.TemporaryDirectory() as out:
            run_main([os.path.join(DATA, "2ny1_carbs_E_2.pdb"), "--ring", "0", "--output", out])
            names = [n for n in os.listdir(out) if n.endswith(".pdb")]
            self.assertTrue(names)
            pattern = re.compile(r"^2ny1_carbs_E_2_five_ring_step\d+_sol\d\.pdb$")
            self.assertTrue(all(pattern.match(n) for n in names))
            self.assertIn("2ny1_carbs_E_2_five_ring_scan.png", os.listdir(out))


class LoadFailureTests(unittest.TestCase):
    def test_missing_file_exits_nonzero_with_message(self):
        with self.assertRaises(SystemExit) as cm:
            drc.main([os.path.join(DATA, "does_not_exist.pdb")])
        self.assertIn("Failed to load", str(cm.exception.code))


if __name__ == "__main__":
    unittest.main()
