from pathlib import Path
import datetime
print(datetime.datetime.now(datetime.timezone.utc).isoformat())
for name, n in [('val',540),('main',5400),('freeze',900),('open',900),
                ('early',540),('late',540),('mild',540),('hard',540),('window',8100)]:
    p=Path('val/main' if name=='val' else 'trials/'+name)
    if p.exists():
        files=list(p.glob('*/*/*.npz' if name=='window' else '*/*.npz'))
        print(f'{name:7} {len(files):4}/{n}',end=' ')
        per_job=[]
        for file in sorted(Path('logs').glob(('finalval' if name=='val' else name)+'_*.txt')):
            s=file.read_text()
            if 'Traceback' in s:print('error in',file,s[-480:])
            else:per_job.append(next((line.split(' ')[0] for line in s.splitlines()[::-1] if ' / ' in line or (name=='window' and len(line.split())==5 and line.split()[0].isdigit())),'0'))
        print(' '.join(per_job))
