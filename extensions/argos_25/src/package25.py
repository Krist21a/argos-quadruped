"""Build a locally usable viewer plus complete research archive. Never write in the legacy project."""
from pathlib import Path
import sys,zipfile,hashlib,json,os,html,time
from html.parser import HTMLParser
R=Path(__file__).resolve().parents[1];old=R.parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def deliver(p):
    a=p.relative_to(R)
    return p.is_file() and not any(x in a.parts for x in ('reruns','__pycache__','release','.cache')) and p.name!='SHA256SUMS.txt' and not p.name.endswith(('.blend1','.tmp','.pyc'))
def show(a):
    if a.name=='SHA256SUMS.txt':return False
    if len(a.parts)==1:return True
    head=a.parts[0]
    if head=='film':
        if len(a.parts)>1 and a.parts[1]=='plates':return a.name in ('hall110.png','layers.png','pad136.png')
        return len(a.parts)==2 and a.suffix in ('.mp4','.jpg','.csv','.json','.md','.blend')
    if head=='literature':return 'raw' not in a.parts
    if head=='data':return len(a.parts)==2 and a.suffix in ('.csv','.json')
    if head in ('cad','course','src'):return True
    if head in ('perception','health','tail','audit'):return a.suffix in ('.md','.csv','.json','.blend','.txt','.py')
    return False
def make(demo,files):
    prefix='ARGOS25_SHOW/' if demo else '21_ARGOS_II/extensions/argos_25/'
    out=R/'release'/('ARGOS25_SHOW.zip' if demo else 'ARGOS25_RESEARCH.zip')
    tic=time.time()
    with zipfile.ZipFile(out,'w',allowZip64=True,compression=zipfile.ZIP_STORED) as z:
        for p in files:
            a=p.relative_to(R)
            if demo and not show(a):continue
            name=prefix+a.as_posix()
            if demo and a.as_posix()=='studio.js':
                t=p.read_text(encoding='utf8');m=t.index('对应 <a href="data/branches/');n=t.index('　·　读取',m)
                z.writestr(name,t[:m]+'完整研究包内的 data/branches/'+chr(39)+'+z.key+'+chr(39)+'.npz'+t[n:]);continue
            if demo and a.as_posix()=='index.html':
                z.writestr(name,p.read_text(encoding='utf8').replace('· 本地归档','· 演示版，原始批次和二进制数据请使用研究包'));continue
            packed=p.suffix.lower() in ('.mp4','.blend','.png','.jpg','.pt','.dll') or (p.suffix=='.npz' and 'branches' not in a.parts)
            z.write(p,name,compress_type=zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED,compresslevel=None if packed else 1)
        if not demo:
            deps=[*list((old/'core').glob('*.py')),old/'data/aliengo.xml',old/'data/actor.npz',old/'data/model.json',old/'PROTOCOL.md',old/'freeze.txt',old/'literature/matrix.csv',old/'audit/README.md',old/'audit/transfer/README.md']
            for p in deps:
                if p.exists():z.write(p,'21_ARGOS_II/'+p.relative_to(old).as_posix())
            z.writestr('START.html','<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url='+prefix+'index.html"><a href="'+prefix+'index.html">ARGOS 2.5</a>')
        else:z.writestr(prefix+'离线打开.txt','全部解压后双击 index.html。网页、交互、六部影片、课程和论文可离线浏览。大体积轨迹、检查点、原始文献快照和复算依赖只在本机研究目录或研究包内。网页引用的外部论文需联网。')
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        files=set(z.namelist());assert len(files)==len(z.infolist())
        for a in ['index.html','report.html','course/index.html','literature/index.html','ARGOS25.pdf','lab.js','witness.js','pair.js','studio.js','studio.css']+[f'film/{i}.mp4' for i in ['Research','Response','Social','Split','Technical','Continuous']]:assert prefix+a in files,a
        if demo:(R/'release/viewer_script.js').write_bytes(z.read(prefix+'studio.js'))
    return dict(file=out.name,bytes=out.stat().st_size,sha256=sha(out),files=len(files),seconds=time.time()-tic)
if __name__=='__main__':
    (R/'release').mkdir(exist_ok=True)
    files=sorted(p for p in R.rglob('*') if deliver(p))
    hashes=R/'SHA256SUMS.txt'
    hashes.write_text(''.join(sha(p)+'  '+p.relative_to(R).as_posix()+'\n' for p in files),encoding='utf-8')
    items=[]
    for demo in [True,False]:
        items.append(make(demo,files+[hashes]));print(items[-1],flush=True)
        (R/'release/packages.json').write_text(json.dumps(items,indent=2),encoding='utf8')
