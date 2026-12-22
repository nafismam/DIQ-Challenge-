"""Small integration tests using the supplied training data."""
from unittest import TestCase
import pandas as pd
from research_v3.methods import ROOT, check_table
from research_v3.refine import preparations, cap_extremes
from research_v2.candidates import COMPACT
from src.cleaning import FLIGHT, TARGET


class FlightExperiments(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(ROOT / "data/raw/train.csv")
        cls.base, _, cls.compact, cls.local, cls.fixed, cls.bad = preparations(cls.raw)
        cls.capped = cap_extremes(cls.fixed, cls.bad, 1.5)

    def test_allowed_changes(self):
        for frame in [self.local, self.capped]:
            small = frame.drop(columns=COMPACT)
            check_table(self.raw, small)
            self.assertTrue(small.ID.equals(self.raw.ID))
            self.assertEqual(small.shape, (10684, 23))
        changed = self.local[TARGET].ne(self.base[TARGET])
        self.assertEqual(changed.sum(), 159)
        self.assertFalse((changed & ~self.bad).any())

    def test_protect_repeated_and_estimated_times(self):
        protected = self.bad | self.raw.duplicated(FLIGHT, keep=False)
        self.assertTrue(self.capped.loc[protected, TARGET].equals(self.local.loc[protected, TARGET]))
        self.assertEqual(self.fixed.drop(columns="ID").duplicated().sum(), 684)

    def test_validation_groups(self):
        records = pd.read_csv(ROOT / "research_v3/results/observed.csv")
        for split, data in records.groupby("split"):
            self.assertEqual(len(data), 670)
            self.assertTrue(data.ID.is_unique)
            self.assertEqual(data.single.sum(), 332)
            self.assertTrue(data.mask_weather.notna().equals(data.single))
            if split == "date":
                self.assertEqual(data.groupby("date").fold.nunique().max(), 1)
