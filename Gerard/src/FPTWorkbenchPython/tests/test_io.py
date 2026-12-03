import tempfile
import unittest
from pathlib import Path

from fpt_workbench import export_ordering_csv, import_weights_csv


class WeightCsvTests(unittest.TestCase):
    def test_imports_one_column_with_optional_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.csv"
            path.write_text("b_i\n0.25\n0.75\n", encoding="utf-8")
            self.assertEqual(import_weights_csv(path), [0.25, 0.75])

            path.write_text("0.3\n0.7\n", encoding="utf-8")
            self.assertEqual(import_weights_csv(path), [0.3, 0.7])

    def test_rejects_bad_values_and_multiple_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.csv"
            path.write_text("0.3,extra\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                import_weights_csv(path)
            path.write_text("0.3\n1.0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "strictly between"):
                import_weights_csv(path)

    def test_exports_the_order_with_one_based_site_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ordered.csv"
            export_ordering_csv(path, [0.7, 0.2])
            self.assertEqual(
                path.read_text(encoding="utf-8").splitlines(),
                ["site_i,b_i", "1,0.7000000000", "2,0.2000000000"],
            )


if __name__ == "__main__":
    unittest.main()
