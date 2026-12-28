"""Verify exact release inputs. Run with Python 3.11+ from an unpacked, clean tree."""
from pathlib import Path
from hashlib import sha256
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
import sys
import re
import ast
ROOT=Path(__file__).resolve().parent
INDEX=ROOT/'SHA256SUMS'
def paths():
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if {'.git','.venv','__pycache__','.pytest_cache'}.intersection(rel.parts):
            continue
        if p.is_symlink():raise ValueError(rel)
        if p==INDEX or not p.is_file():continue
        yield rel.as_posix(),p

class Links(HTMLParser):
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        loc=a.get('href') or a.get('src')
        if not loc or loc.startswith('#') or urlparse(loc).scheme=='https':return
        if a.get('id')=='local' and 'hidden' in a:return
        path=(ROOT/unquote(urlparse(loc).path)).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():raise ValueError(loc)

def scan():
    out=[]
    for name,p in sorted(paths()):
        if p.stat().st_size>50*1024**2:raise ValueError(name)
        if p.suffix not in ('','.py','.md','.csv','.txt','.xml','.json','.svg','.jpg','.png','.mp4','.npz','.cpp','.c','.scad','.obj','.stl','.html','.js','.css','.cff','.yml'):
            raise ValueError(name)
        b=p.read_bytes()
        if p.suffix in ('.json','.csv','.md','.py','.cpp','.c','.scad','.html','.js','.css','.txt','.xml','.cff','.yml'):
            s=b.decode('utf-8-sig')
            if re.search(r'(?i)(?:[a-z]:[\\/](?:users|工程仿真|仿真环境)|/home/[\w.-]+/|/Users/[\w.-]+/|gh[pousr]_[\w]{28,}|github_pat_[\w]{30,}|-----BEGIN (?:RSA |EC )?PRIVATE KEY|AKIA[A-Z0-9]{16}|\bsk-[\w-]{32,})',s):
                raise ValueError('Inspect sensitive string in '+name)
            if p.suffix=='.py':ast.parse(s,filename=name)
            if p.suffix=='.html':Links().feed(s)
            if p.suffix=='.md' and '/vendor/' not in name:
                for loc in re.findall(r'\]\(([^) \n]+)\)',s):
                    if loc.startswith(('https://','http://','#')):continue
                    q=(p.parent/unquote(urlparse(loc).path)).resolve()
                    if not q.is_relative_to(ROOT) or not q.exists():raise ValueError((name,loc))
        out.append(sha256(b).hexdigest()+'  '+name)
    return out

if __name__=='__main__':
    items=scan()
    old=INDEX.read_text(encoding='utf8').splitlines()
    if old!=items:
        raise SystemExit('Manifest differs: '+repr(sorted(set(items)^set(old))[:8]))
    print('PASS:',len(items),'files with matching SHA-256, file types, syntax and local links')
