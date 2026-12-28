"""Compile the project's original URDF. All massive links and all their collisions stay in the tree."""
from pathlib import Path
import os,sys,json,hashlib
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
R=Path(__file__).resolve().parents[1]

import numpy as np, mujoco as mj
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
P=R.parent/'03_Webots_Aliengo/project'
D=R/'data';D.mkdir(exist_ok=True)
LEGS=['FL','FR','RL','RR']
U=P/'protos/urdf/aliengo.urdf'
W=P/'python/model/model_13000.pt'
def fmt(x):return ' '.join(map(str,x))
def origin(node):
    o=node.find('origin')
    if o is None:return {}
    return dict(pos=o.get('xyz','0 0 0'),euler=o.get('rpy','0 0 0'))
def build():
    u=ET.parse(U)
    x=ET.fromstring('<mujoco model="Aliengo"><compiler angle="radian" eulerseq="XYZ"/><option timestep="0.001" cone="elliptic" iterations="20"/><worldbody><geom name="floor" type="plane" size="0 0 .1" priority="2" friction=".85 .002 .0001" solref=".008 1"/></worldbody></mujoco>')
    world=x.find('worldbody')
    def add(parent,name,j=None):
        body=ET.SubElement(parent,'body',name=name,**(origin(j) if j is not None else {}))
        if j is None: ET.SubElement(body,'freejoint')
        elif j.get('type')=='revolute':
            lim=j.find('limit')
            ET.SubElement(body,'joint',name=j.get('name'),axis=j.find('axis').get('xyz'),range=lim.get('lower')+' '+lim.get('upper'))
        l=u.find(f'link[@name="{name}"]')
        i=l.find('inertial');I=i.find('inertia')
        assert origin(i).get('euler','0 0 0')=='0 0 0'
        ET.SubElement(body,'inertial',pos=origin(i).get('pos','0 0 0'),mass=i.find('mass').get('value'),fullinertia=fmt([I.get('i'+a) for a in ('xx','yy','zz','xy','xz','yz')]))
        for c in l.findall('collision'):
            g=c.find('geometry')[0]
            if g.tag=='box':size=fmt(np.fromstring(g.get('size'),sep=' ')/2)
            elif g.tag=='sphere':size=g.get('radius')
            else:
                assert g.tag=='cylinder'
                size=fmt([g.get('radius'),float(g.get('length'))/2])
            ET.SubElement(body,'geom',name=name,type=g.tag,size=size,**origin(c))
        children=[j for j in u.findall('joint') if j.find('parent').get('link')==name]
        for a in sorted(children,key=lambda j:j.get('name')):add(body,a.find('child').get('link'),a)
    add(world,'trunk')
    ET.indent(x);ET.ElementTree(x).write(D/'aliengo.xml')
    m=mj.MjModel.from_xml_string((D/'aliengo.xml').read_text())
    assert m.nq==19 and abs(sum(m.body_mass)-sum(float(i.get('value')) for i in u.findall('link/inertial/mass')))<1e-7
    for i,n in enumerate([f'{l}_{j}_joint' for l in LEGS for j in ('hip','thigh','calf')]):assert m.joint(i+1).name==n
    import subprocess
    subprocess.run([os.getenv('TORCH_PY',sys.executable),'-B',str(R/'core/export.py'),str(W),str(D)],check=True)


    meta=dict(mass=sum(m.body_mass),bodies=m.nbody-1,collisions=m.ngeom-1,versions=[mj.__version__,np.__version__],sources={str(f.relative_to(R.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [U,W,P/'worlds/Aliengo.wbt',P/'python/WebotsInterface.py',D/'aliengo.xml',*sorted((P/'protos/meshes').glob('*.dae'))]})
    print(meta);(D/'model.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':build()
