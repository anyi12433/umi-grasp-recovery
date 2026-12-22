"""Archive validation images in the same lossless format as the test set."""
import csv,h5py,sys,hashlib
from pathlib import Path
from frames import save_set,restore_group
def main():
    keys=[(int(r['train_seed']),r['arm'],r['uid']) for r in csv.DictReader(open('results/val.csv'))]
    assert len(set(keys))==len(keys)==540
    path=Path('frames/validation.h5')
    path.parent.mkdir(exist_ok=True)
    if '--pack' in sys.argv and not path.exists():
        save_set(keys,path,0,root='val/main')
    with h5py.File(path) as f:
        for seed,arm,uid in keys:
            rgb,mono=restore_group(f[f'{arm}{seed}/{uid}'])
            assert rgb.shape==(130,96,128,3) and mono.shape==(130,2,96,96)
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    value=digest+'  '+str(path)+'\n'
    if '--pack' in sys.argv:Path('frames/validation.sha256').write_text(value)
    else:assert value==Path('frames/validation.sha256').read_text()
    print('All 540 validation image sets verified',digest)
if __name__=='__main__':main()
