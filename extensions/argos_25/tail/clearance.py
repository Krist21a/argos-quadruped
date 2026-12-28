"""Posthoc engineering check. Raise pitch pivot via a mast, shorten arm and tighten lower stop."""
import run as sim
from run import *
P=T/'clearance'
def raised(kind,live):
    x=design(kind,live)
    m=x.find('.//body[@name="mount"]');m.set('pos','-.385 0 .107')
    m.find('geom[@name="bridge"]').set('pos','.0375 0 -.072')
    geom(m,'mast','box',.045,size='.016 .023 .036',pos='0 0 -.036')
    x.find('.//geom[@name="beam"]').set('fromto','0 0 0 -.245 0 0')
    x.find('.//geom[@name="ball"]').set('pos','-.245 0 0')
    if live:x.find('.//joint[@name="pitch"]').set('range','-.30 .95')
    return x
def run():
    (P/'runs').mkdir(exist_ok=True,parents=True)
    conf=dict(cases=cases(),ref=hashf(T/'run.py'),script=hashf(Path(__file__)),design='mast .072 m and .045 kg, beam .245 m, lower stop -.30 rad')
    if not (P/'lock.json').exists():dump(P/'lock.json',conf)
    assert read(P/'lock.json')==conf
    sim.T=P;sim.design=raised
    out=[]
    for live in (False,True):
        x=raised('pitch',live);ET.indent(x);ET.ElementTree(x).write(P/('active.xml' if live else 'fixed.xml'))
    for c in cases():
        for live in (False,True):out.append(execute(c,'pitch',live))
        write(P/'episodes.csv',out)
    for mode in (0,1):
        a=[q for q in out if q['live']==mode]
        print('live',mode,'success',sum(q['ok'] for q in a),'clear success',sum(q['ok'] and not q['ground_points'] and not q['robot_points'] for q in a),'ground',sum(q['ground_points']>0 for q in a))
if __name__=='__main__':run()
