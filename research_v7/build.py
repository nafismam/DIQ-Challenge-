"""Recreate one selected training table and package it with the original kit."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
import pandas as pd
from research_v3.build import RAW_SHA
from research_v7.data import read,ROOT,HERE,OUT
from research_v7.variants import make

def build(method):
    assert sha256((ROOT/'data/raw/train.csv').read_bytes()).hexdigest()==RAW_SHA
    if not method.replace(' ','').isalnum():
        raise ValueError('Choose a method from the results')
    raw=read()
    table=make(raw,[method])[method]
    folder=HERE/'builds'/method.lower().replace(' ','-')
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'cleaned_train.csv'
    table.to_csv(file,index=False,lineterminator='\n')
    verify=pd.read_csv(file)
    pd.testing.assert_frame_equal(verify,table.reset_index(drop=True))
    assert verify.ID.is_unique and verify.ID.iloc[:len(raw)].equals(raw.ID)
    subprocess.run([sys.executable,str(ROOT/'starter_kit/make_submission.py'),file.name],
                   check=True,cwd=folder,capture_output=True)
    with ZipFile(folder/'submission.zip') as archive:
        assert archive.namelist()==[file.name] and archive.read(file.name)==file.read_bytes()
    print(method,table.shape,sha256(file.read_bytes()).hexdigest(),flush=True)
    return file

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('method',nargs='?',default='XGBoost core')
    build(parser.parse_args().method)
