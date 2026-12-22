"""Restore only the omitted files, never overwrite a teammate's changes."""
import hashlib,sys,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
source=Path(sys.argv[1])
with source.open('rb') as f:
    h=hashlib.sha256()
    for block in iter(lambda:f.read(1048576),b''):h.update(block)
if h.hexdigest()!='77313fada32f540078c788d998457ad8aeff6bdde57c58808aef79d15d289e53':
    raise SystemExit('Expected the original UMI_GraspRecovery_Compact.zip')
with zipfile.ZipFile(source) as z:
    for m in z.infolist():
        name=m.filename.split('/',1)[1]
        if not (name.startswith(('research/weights/','research/logs/','research/media/')) or name.endswith(('.h5','.mp4','.npz'))):continue
        path=root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if path.read_bytes()!=z.read(m):raise SystemExit('Existing file differs: '+name)
            continue
        with path.open('xb') as out:out.write(z.read(m))
print('Restored Compact assets.')
