import sys,torch,numpy as np
from pathlib import Path
s=torch.load(sys.argv[1],map_location='cpu',weights_only=True)['model_state_dict']
np.savez(Path(sys.argv[2])/'actor.npz',**{k:v.numpy() for k,v in s.items() if k.startswith('actor.')})
print(torch.__version__,list(s))
