"""Closed-triangle volume, moments and model/cad budget checks."""
from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parent
def verts(path):
    s=np.fromfile(path,dtype=np.dtype([('n','3f'),('v','(3,3)f'),('attr','u2')]),offset=84)
    return s['v'].astype(float)
def integ(p):
    uv,ids=np.unique(p.reshape(-1,3),axis=0,return_inverse=True)
    ids=ids.reshape(-1,3)
    edges=np.vstack([ids[:,[i,(i+1)%3]] for i in range(3)])
    assert np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)[1].max()==2
    assert sorted(map(tuple,edges))==sorted(map(tuple,edges[:,::-1]))
    V=np.linalg.det(p)/6;volume=V.sum()
    s=p.sum(1);first=(V[:,None]*s).sum(0)/4
    q=((s[:,:,None]*s[:,None,:]+p.transpose(0,2,1)@p)*V[:,None,None]).sum(0)/20
    assert volume>0
    return volume,first,np.eye(3)*np.trace(q)-q
names=['socket','flange','board','hall','spring','magnet','carrier','tread','stop','screw']
# Illustrative engineering density assumptions in g/cm3, never vendor calibration.
rho=np.array([1.50,1.42,1.81,2.0,1.06,7.50,2.70,1.12,1.23,7.85])
arr=[verts(D/f'part{i}.stl') for i in range(10)]
properties=[integ(a) for a in arr]
if __name__=='__main__':
    rows=[]
    for n,p,a,d in zip(names,properties,arr,rho):
        rows.append(dict(name=n,volume_mm3=p[0],min_mm=a.min((0,1)),max_mm=a.max((0,1)),triangles=len(a),density_g_cm3=d,nominal_g=p[0]*d*.001))
        print(n,'cm3',round(p[0]/1000,3),'g',round(rows[-1]['nominal_g'],3),p[1]/p[0])
    def combined(ids):
        mass=sum(rows[i]['nominal_g'] for i in ids)
        first=sum(properties[i][1]*rho[i]*.001 for i in ids)
        cen=first/mass
        inertia=sum(properties[i][2]*rho[i]*.001 for i in ids)-mass*(np.eye(3)*(cen@cen)-np.outer(cen,cen))
        return dict(nominal_g=mass,com_mm=cen,inertia_kg_m2=inertia*1e-9)
    report=dict(parts=rows,fixed=combined([0,1,2,3,4,8,9]),sole=combined([5,6,7]),shoe=combined(range(10)))
    print(report['fixed'],report['sole'])
    out=json.dumps(report,indent=2,default=lambda x:x.tolist());(D/'properties.json').write_text(out)
