"""Small checks against the supplied raw file, predictions, and built ZIPs."""
from hashlib import sha256
from io import BytesIO
import unittest
from zipfile import ZipFile
import numpy as np
import pandas as pd
from research_v7.data import read, reserve, TARGET, OUT, HERE, FLIGHT
from research_v7.score import read_predictions, rank
from research_v7.run import STAGES
from research_v7.variants import append
from research_v3.build import RAW_SHA

class TestResearch(unittest.TestCase):
    def test_splits(self):
        raw=read()
        self.assertEqual(sha256((HERE.parent/'data/raw/train.csv').read_bytes()).hexdigest(),RAW_SHA)
        held=reserve(raw)
        self.assertEqual(held.sum(),2190)
        dates=raw.groupby(FLIGHT[:2]).ngroup()
        self.assertTrue(set(dates[held]).isdisjoint(dates[~held]))
        for stage,partition in [('development',~held),('reserve',held)]:
            data=read_predictions(stage)
            self.assertTrue(data.ID.isin(raw.ID[partition]).all())
            self.assertFalse(data.duplicated(['ID','split']).any())
            self.assertTrue(np.isfinite(data.iloc[:,8:].values).all())
            np.testing.assert_array_equal(raw.set_index('ID').loc[data.ID,TARGET],data[TARGET])
            self.assertTrue(data.groupby(['split','date']).fold.nunique().loc[
                lambda s:s.index.get_level_values('split')!='flight'].eq(1).all())

    def test_metrics_and_lock(self):
        data=read_predictions('development')
        methods=[n for group in STAGES.values() for n in group]
        self.assertCountEqual(data.columns[8:],methods)
        metrics=pd.read_csv(OUT/'development_metrics.csv')
        locked=(OUT/'locked.txt').read_text().splitlines()
        self.assertEqual(locked[0],rank(metrics).index[0])
        self.assertCountEqual(read_predictions('reserve').columns[8:],['V3','V6',*locked])
        for (split,view),g in data.groupby(['split','view']):
            e=g[methods].values-g[TARGET].values[:,None]
            stats=metrics[(metrics.split==split)&(metrics.view==view)&(metrics.cohort=='all')]
            np.testing.assert_allclose(np.sqrt((e**2).mean(axis=0)),stats.set_index('method').loc[methods,'RMSE'])

    def test_append(self):
        raw=read().head(8)
        out=append(raw,raw)
        self.assertTrue(out.ID.is_unique)
        pd.testing.assert_frame_equal(out.iloc[:8],raw)
        pd.testing.assert_frame_equal(out.iloc[8:,1:].reset_index(drop=True),raw.iloc[:,1:])

    def test_built_files(self):
        raw=read()
        for folder in (HERE/'builds').glob('*/submission.zip'):
            with ZipFile(folder) as archive:
                self.assertEqual(archive.namelist(),['cleaned_train.csv'])
                content=archive.read('cleaned_train.csv')
            self.assertEqual(content,(folder.parent/'cleaned_train.csv').read_bytes())
            table=pd.read_csv(BytesIO(content))
            self.assertTrue(table.ID.is_unique and table.ID.notna().all())
            self.assertTrue(table.ID.iloc[:len(raw)].equals(raw.ID))
            self.assertTrue(set(table)<=set(raw))
            self.assertTrue(np.isfinite(table[TARGET]).all() and table[TARGET].gt(0).all())

if __name__=='__main__':
    unittest.main()
