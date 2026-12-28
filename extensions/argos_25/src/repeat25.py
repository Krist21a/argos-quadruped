"""Fresh training in separate directories. Archive each sampled batch before the update."""
import ppo25 as p
import hashlib
original=p.D/'ppo';p.D=p.D/'retrain'
def h(x):return hashlib.sha256(x.read_bytes()).hexdigest()
class Record:
    def __init__(self,w):self.w=w;self.stdin=self;self.stdout=self
    def write(self,line):
        self.request=p.json.loads(line);self.w.stdin.write(line)
    def flush(self):self.w.stdin.flush()
    def readline(self):
        answer=self.w.stdout.readline()
        if answer.strip()=='DONE':
            path=p.Path(self.request['path'])
            with p.np.load(path/'batch.npz') as z:p.np.savez_compressed(path/f"roll{self.request['seed']%1000}.npz",**z)
        return answer
if __name__=='__main__':
    mj=p.os.getenv('MJ_PY',str(p.OLD.parent/'02_MuJoCo_BIT/.venv/Scripts/python.exe'))
    res={}
    with p.subprocess.Popen([mj,'-B',str(p.R/'src/roll25.py'),'worker'],stdin=p.subprocess.PIPE,stdout=p.subprocess.PIPE,text=True) as w:
        for seed in (17,43):
            for kind in ('touch','full','residual','risk'):
                p.fit(kind,seed,Record(w));name=f'{kind}_{seed}';out=p.D/'ppo'/name
                old=original/name
                a=p.json.loads((old/'curve.json').read_text());b=p.json.loads((out/'curve.json').read_text())
                with p.np.load(old/'policy.npz') as v,p.np.load(out/'policy.npz') as q:err=max(float(abs(v[k]-q[k]).max()) for k in v)
                res[name]=dict(batches=len(list(out.glob('roll*.npz'))),steps=sum(r['steps'] for r in b),maxdiff=err,curve_equal=all(all(x[k]==y[k] for k in x if k!='seconds') for x,y in zip(a,b)),seconds=sum(r['seconds'] for r in b),original=h(old/'policy.npz'),repeated=h(out/'policy.npz'))
                (p.D/'repeat.json').write_text(p.json.dumps(res,indent=2))
        w.stdin.close()
