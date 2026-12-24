"""Dependency-free tests, also collected by pytest."""
import unittest
from pathlib import Path
import tempfile
from data_prep import DataPreparation, LabelMap
from app import MoneyCounter


class CoreTests(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(len(LabelMap()), 12)
        self.assertEqual(LabelMap().info("USD_50"), ("USD", 50))
        labels = LabelMap().names()
        labels.clear()
        self.assertEqual(len(LabelMap()), 12)

    def test_counter_requires_stability_and_clear_view(self):
        c = MoneyCounter(stable_frames=3, clear_frames=2)
        for _ in range(5):
            self.assertIsNone(c.observe("USD_50"))
        for _ in range(2):
            c.observe("NO_BANKNOTE")
        self.assertIsNone(c.observe("USD_50"))
        self.assertIsNone(c.observe("USD_50"))
        candidate = c.observe("USD_50")
        self.assertEqual(candidate, ("USD", 50))
        self.assertEqual(c.totals()["USD"], 50)
        for _ in range(10):
            self.assertIsNone(c.observe("USD_50"))
        self.assertEqual(c.totals()["USD"], 50)

    def test_unsure_does_not_unlock(self):
        c = MoneyCounter(1, 2)
        c.observe("NO_BANKNOTE"); c.observe("NO_BANKNOTE")
        c.observe("LBP_5000")
        c.observe("NO_BANKNOTE"); c.observe(None); c.observe("NO_BANKNOTE")
        self.assertTrue(c.is_locked())
        c.observe("NO_BANKNOTE")
        self.assertEqual(c.observe("USD_10"), ("USD", 10))
        self.assertEqual(c.totals(), {"USD": 10, "LBP": 5000})

    def test_counter_can_wait_for_confirmation(self):
        c = MoneyCounter(stable_frames=1, clear_frames=1, require_confirmation=True)
        c.observe("NO_BANKNOTE")
        candidate = c.observe("USD_10")
        self.assertEqual(candidate, ("USD", 10))
        self.assertEqual(c.totals(), {"USD": 0, "LBP": 0})
        c.confirm(candidate)
        self.assertEqual(c.totals(), {"USD": 10, "LBP": 0})

    def test_reset_waits_for_empty(self):
        c = MoneyCounter(1, 1)
        c.observe("NO_BANKNOTE"); c.observe("USD_1"); c.reset()
        self.assertEqual(c.totals(), {"USD": 0, "LBP": 0})
        self.assertIsNone(c.observe("USD_1"))

    def test_group_split_and_reproducibility(self):
        # Fake metadata for testing only: no banknote photos or measured accuracy.
        rows = []
        for label in LabelMap().names():
            for i in range(5):
                for condition in ("clean", "difficult"):
                    rows.append({"path": f"{label}/n{i}/{condition}/a.jpg",
                                 "label": label, "group": f"{label}/n{i}", "condition": condition})
        p = DataPreparation("unused", 0, minimum=10)
        a, b = p.split(rows), p.split(rows)
        self.assertEqual(a, b)
        p.verify(a)
        self.assertEqual({r["split"] for r in a}, {"train", "val", "test"})
        for group in {r["group"] for r in a}:
            self.assertEqual(len({r["split"] for r in a if r["group"] == group}), 1)

    def test_leakage_rejected(self):
        rows = [{"group":"USD_50/n1","path":"a","split":"train"},
                {"group":"USD_50/n1","path":"b","split":"test"}]
        with self.assertRaises(ValueError):
            DataPreparation.verify(rows)

    def test_manifest_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            p = DataPreparation(td)
            path = Path(td)/"manifest.csv"
            p.write([], path)
            with self.assertRaises(FileExistsError):
                p.write([], path)
