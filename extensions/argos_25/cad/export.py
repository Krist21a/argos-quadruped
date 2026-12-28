from pathlib import Path
import subprocess
D=Path(__file__).resolve().parent
openscad=r'C:\Program Files\OpenSCAD\openscad.exe'
for i in range(10):
    path=D/f'part{i}.stl'
    res=subprocess.run([openscad,'--export-format','binstl','-D',f'part={i}','-o',path.name,'tactile.scad'],cwd=D,capture_output=True)
    print(i,res.returncode,res.stderr.decode(errors='replace')[-600:],flush=True);res.check_returncode()
    assert path.exists() and path.stat().st_size>84

