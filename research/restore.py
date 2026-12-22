"""Verify and restore this experiment's per-episode arrays without loading any models."""
import argparse,hashlib,tarfile,re
from pathlib import Path
import tempfile,os

N={'val':540,'main':5400,'freeze':900,'open':900,'early':540,'late':540,'mild':540,'hard':540,'window':8100}

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def restore(name,expected):
    archive=Path('results')/(name+'_telemetry.tar')
    if sha(archive)!=expected[str(archive)]:raise ValueError('SHA-256 mismatch: '+str(archive))
    dest=Path('val/main' if name=='val' else 'trials/'+name)
    stem='val' if name=='val' else 'test'
    prefix='(?:live|hold|R|T|P|RT|RP|TP|RTP)/' if name=='window' else ''
    allowed=re.compile(f'{dest}/{prefix}[ABC](?:17|41|83|109|137)/{stem}_[0-9]{{2}}_0[0-4]_[01]\\.npz')
    existing=0
    with tarfile.open(archive,'r:') as ar:
        filenames=ar.getnames()
        if len(filenames)!=N[name] or len(set(filenames))!=N[name]:raise ValueError(archive)
        for item in ar:
            if not (item.isfile() and allowed.fullmatch(item.name) and 0<item.size<200000):
                raise ValueError('Unexpected tar entry: '+item.name)
            data=ar.extractfile(item).read()
            path=Path(item.name)
            if not path.resolve().is_relative_to(Path.cwd().resolve()):raise ValueError(item.name)
            if path.exists():
                if path.read_bytes()!=data:raise FileExistsError('Refusing to overwrite '+str(path))
                existing+=1
                continue
            path.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
                f.write(data)
            os.replace(f.name,path)
    print(f'{name}: {N[name]} verified, {existing} already present',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sets',nargs='*',default=list(N))
    args=p.parse_args()
    digests={s:d for d,s in (line.split() for line in Path('results/telemetry.sha256').read_text().splitlines())}
    for name in args.sets:
        if name not in N:raise ValueError(name)
        restore(name,digests)
