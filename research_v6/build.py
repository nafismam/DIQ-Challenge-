"""Reproduce the candidate CSV and verify the official packaging script."""
from argparse import ArgumentParser
from hashlib import sha256
import subprocess
import sys
from zipfile import ZipFile
import pandas as pd
from research_v3.build import RAW_SHA
from research_v3.methods import check_table
from research_v6.clean import HERE, ROOT, TARGET, read, tables

def build(method):
    assert sha256((ROOT/'data/raw/train.csv').read_bytes()).hexdigest()==RAW_SHA
    raw=read()
    output=tables(raw)[method]
    check_table(raw,output)
    folder=HERE/'builds'/method.lower().replace(' ','-').replace('%','pct')
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/'cleaned_train.csv'
    output.to_csv(file,index=False,lineterminator='\n')
    pd.testing.assert_frame_equal(pd.read_csv(file),output)
    subprocess.run([sys.executable,str(ROOT/'starter_kit/make_submission.py'),file.name],
                   cwd=folder,check=True)
    with ZipFile(folder/'submission.zip') as archive:
        assert archive.namelist()==[file.name]
        assert archive.read(file.name)==file.read_bytes()
    print(f'{method} | {output.shape} | CSV SHA-256 {sha256(file.read_bytes()).hexdigest()}')
    return file

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('method')
    build(parser.parse_args().method)
