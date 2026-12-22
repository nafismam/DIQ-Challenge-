"""Checks that the generated table and evaluation records respect their boundaries."""
import unittest
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
from research_v3.build import candidate as v3_candidate
from research_v6.build import build
from research_v6.clean import CONTROLS, RESULTS, TARGET, read, tables
from research_v6.run import reserve

class V6Checks(unittest.TestCase):
    def test_splits(self):
        raw=read().set_index('ID',drop=False)
        dev=pd.read_csv(RESULTS/'development_predictions.csv')
        held=pd.read_csv(RESULTS/'reserve_predictions.csv')
        self.assertTrue(set(dev.date).isdisjoint(held.date))
        self.assertFalse(reserve(raw.loc[dev.ID]).any())
        self.assertTrue(reserve(raw.loc[held.ID]).all())
        self.assertFalse(held.iloc[:,10:].isna().any().any())

    def test_v3_baseline(self):
        raw=read()
        small=raw.iloc[:1500]
        pd.testing.assert_frame_equal(tables(small)['V3'],v3_candidate(small,capped=True))

    def test_rebuild(self):
        manifest=pd.read_csv(RESULTS/'build_manifest.csv')
        for entry in manifest.itertuples():
            file=build(entry.method)
            table=pd.read_csv(file)
            self.assertEqual(len(table),entry.rows)
            self.assertEqual(table.shape[1]-2,entry.features)
            self.assertEqual(sha256(file.read_bytes()).hexdigest(),entry.sha256)
            with ZipFile(file.parent/'submission.zip') as archive:
                self.assertEqual(archive.namelist(),['cleaned_train.csv'])
                self.assertEqual(archive.read('cleaned_train.csv'),file.read_bytes())

if __name__=='__main__':
    unittest.main()
