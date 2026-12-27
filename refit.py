"""Fit in a temporary tree, freeze, then open evaluation data and compare paired choices."""
import os, sys, subprocess, tempfile, csv, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def decisions(p):
    with p.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    out={(r['split'],r['parent_id'],r['method']):(r['pre_action'],r['action'],r['success']) for r in rows}
    assert len(out)==len(rows)==9216
    return out

def main():
    with tempfile.TemporaryDirectory(prefix='argos-') as tmp:
        dst=Path(tmp)
        for folder in ('learning','bench','physics'):
            shutil.copytree(ROOT/'src'/folder,dst/folder,ignore=shutil.ignore_patterns(
                '__pycache__','results','policy.npz','freeze.json','post.npz','delay.npz','branches.npz','prefixes.npz'))
        def run(*args):
            subprocess.run([sys.executable,'-B','-m',*args],cwd=tmp,check=True,
                env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONPATH':''})
        for action in ('train','freeze','verify'):
            run('learning.train',action)
        for name in ('branches.npz','prefixes.npz'):
            shutil.copyfile(ROOT/'src/bench/data'/name,dst/'bench/data'/name)
        run('learning.evaluate')
        assert decisions(dst/'learning/results/decisions.csv')==decisions(ROOT/'evidence/decisions.csv')
        print('PASS: 9,216 paired method decisions and binary outcomes')
if __name__=='__main__': main()
