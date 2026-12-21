"""Regression and contract checks for this release of train.csv."""
import unittest
import pandas as pd

from clean import RAW
from src.cleaning import (DEST, FLIGHT, MILES, ORIGIN, TARGET, airport_tables, broken_target,
                          code, consensus, normalize, reconstruct, repair_target, shift_evidence,
                          validate)


class FlightChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(RAW)
        cls.fixed = reconstruct(cls.raw)
        cls.candidate = repair_target(cls.fixed, "median")

    def test_manual_rules(self):
        for dirty, expected in [(" FLL\n", "FLL"), ("IAAH", "IAH"), ("L G A;", "LGA"),
                                ("eWr", "EWR"), ("Unknown", "Unknown")]:
            self.assertEqual(code(dirty), expected)

    def test_conflict_abstains(self):
        pairs = pd.DataFrame({"a": ["x", "x", "y"], "b": [10, 11, 12]})
        self.assertEqual(consensus(pairs, "a", "b"), {"y": 12})

    def test_independent_route_evidence(self):
        df = normalize(self.raw)
        self.assertEqual(shift_evidence(df, *airport_tables(df)), {706: 688, -706: 282})
        self.assertTrue(self.candidate[MILES].between(70, 5200).all())
        known = self.candidate.query("arrival_airport != 'Unknown'")
        self.assertEqual(known.groupby([ORIGIN, DEST])[MILES].nunique().max(), 1)
        self.assertEqual(self.candidate[ORIGIN].isna().sum(), 15)
        self.assertEqual(self.candidate[DEST].eq("Unknown").sum(), 25)

    def test_labels(self):
        siblings = self.fixed[TARGET].ne(self.raw[TARGET])
        self.assertEqual(siblings.sum(), 456)
        self.assertTrue(self.raw.duplicated(FLIGHT, keep=False)[siblings].all())
        self.assertTrue((self.fixed[TARGET] - self.raw[TARGET])[siblings].abs().eq(20).all())
        self.assertEqual(self.fixed.groupby(FLIGHT)[TARGET].nunique().max(), 1)
        flags = broken_target(self.fixed)
        self.assertEqual(flags.sum(), 214)
        self.assertFalse(flags[self.fixed[DEST].isin(["HNL", "OGG"])].any())
        for method in ["median", "forest"]:
            candidate = repair_target(self.fixed, method)
            validate(self.raw, candidate)
            pd.testing.assert_frame_equal(candidate.loc[~flags], self.fixed.loc[~flags])
            self.assertTrue(candidate[TARGET].gt(0).all())

    def test_contract(self):
        validate(self.raw, self.candidate)
        for bad in [self.candidate.assign(extra=1), self.candidate.assign(ID=1),
                    self.candidate.assign(airborne_minutes=float("inf")),
                    self.candidate.assign(airborne_minutes="oops")]:
            with self.assertRaises(ValueError):
                validate(self.raw, bad)
        pd.testing.assert_frame_equal(pd.read_csv(RAW), self.raw)
