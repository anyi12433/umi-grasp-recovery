"""Create portable releases, allow-listing research files and simulator assets."""
from pathlib import Path
import argparse,hashlib,json,os,zipfile,shutil

BASE=Path(__file__).resolve().parent
PREFIX='UMI_VT01/'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def assets(full):
    files={}
    def include(path,arc):
        if not path.is_file() or path.is_symlink():raise FileNotFoundError(str(path))
        files[PREFIX+arc]=path
    for name in ('demo.py','tactile_rgb.py','build.py','cut_mount.py','verify.py','requirements.txt','UMI_VT01_demo.mp4'):
        include(BASE.parent/name,name)
    old=BASE.parent/'ORIGINAL_README.md'
    include(old if old.exists() else BASE.parent/'README.md','ORIGINAL_README.md')
    include(BASE/'START.md','README.md')
    for p in (BASE.parent/'sim').rglob('*'):
        if p.is_file() and not p.name.startswith('.'):include(p,p.relative_to(BASE.parent).as_posix())
    for pattern in ('*.py','*.sh','*.md','*.cjs','*.in','*.css','requirements.txt','data/*.json','data/demos.h5',
                    'plan/*','weights/*/loss.jsonl','weights/*/step4000.pt','results/*.csv','results/*.txt',
                    'results/*.json','results/signals.npz','results/telemetry.sha256','logs/*.txt','logs/*.json',
                    'media/*.mp4','media/*.png','media/*.json','media/*.html','media/*.h5','media/*.log',
                    'output/pdf/GraspRecovery.pdf','output/pdf/GraspRecovery.html','frames/*sha256*'):
        for p in BASE.glob(pattern):
            if p.is_file() and not p.name.startswith('.'):include(p,'research/'+p.relative_to(BASE).as_posix())
    if full:
        for pat in ('results/*_telemetry.tar','frames/*.h5'):
            for p in BASE.glob(pat):
                include(p,'research/'+p.relative_to(BASE).as_posix())
    for ext,num in [('step4000.pt',15),('_telemetry.tar',9 if full else 0),('.h5',18 if full else 2)]:
        assert sum(f.endswith(ext) for f in files)==num,ext
    return dict(sorted(files.items()))
def create(out,full,known):
    edition='Full' if full else 'Compact'
    target=out/('UMI_GraspRecovery_'+edition+'.zip')
    tmp=target.with_suffix('.partial')
    if tmp.exists() or target.exists():raise FileExistsError('Choose an empty output location.')
    files=assets(full)
    with zipfile.ZipFile(tmp,'x',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        sums=[]
        for arc,p in files.items():
            if p not in known:known[p]=sha(p)
            sums.append(known[p]+'  '+arc[len(PREFIX):]+'\n')
            store=p.suffix in {'.h5','.npz','.mp4','.png','.pdf'}
            z.write(p,arc,compress_type=zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED,
                    compresslevel=None if store else (1 if p.suffix=='.tar' else 4))
        z.writestr(PREFIX+'SHA256SUMS',''.join(sums))
        z.writestr(PREFIX+'EDITION.txt',f'{edition} edition · start with README.md\n')
    with zipfile.ZipFile(tmp) as z:
        damaged=z.testzip()
        if damaged:raise ValueError(damaged)
        assert z.getinfo(PREFIX+'research/env.sh').external_attr>>16&0o111
        assert not any('..' in Path(name).parts or name.startswith('/') for name in z.namelist())
    tmp.rename(target)
    print(target,len(files),target.stat().st_size,'bytes, CRC-verified',flush=True)
    return sha(target)+'  '+target.name+'\n'
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--only',choices=['compact','full','both'],default='both')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    known={}
    sums=''
    for full in ([False,True] if args.only=='both' else [args.only=='full']):sums+=create(args.out,full,known)
    (args.out/'UMI_GraspRecovery_SHA256.txt').write_text(sums)
    print(sums)
