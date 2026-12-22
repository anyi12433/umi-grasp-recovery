"""Record the prospective schedule and hash the executable decisions before test."""
from pathlib import Path
import hashlib,json,random,datetime
from dataclasses import asdict
from design import *
root=Path('plan')
root.mkdir(exist_ok=True)
files=['protocol.md','world.py','design.py','expert.py','collect.py','policy.py','train.py','rollout.py','data/manifest.json','../sim/L10.xml','../tactile_rgb.py','../demo.py']
cases=eval_cases('test')
order=[(seed,arm,t.uid) for seed in SEEDS for arm in ARMS for t in cases]
random.Random(5281).shuffle(order)
assert len(set(order))==5400
out={'locked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
     'hashes':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
     'test_cases':[asdict(c) for c in cases],'order':order}
with (root/'protocol.json').open('x') as f:json.dump(out,f,indent=1)
print(hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest())
