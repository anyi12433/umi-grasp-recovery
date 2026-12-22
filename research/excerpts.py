"""Copy the nine lossless source streams used by the published media."""
from pathlib import Path
import json,h5py,hashlib
from frames import CHUNK,restore_group
from replay_video import select

def main():
    order=json.load(open('plan/protocol.json'))['order']
    Path('media').mkdir(exist_ok=True)
    with h5py.File('media/recordings.h5','w') as dst:
        dst.attrs['hz']=50
        dst.attrs['codec']='uint8 first image, then differences modulo 256'
        for arm in 'ABC':
            top=dst.create_group(f'{arm}17')
            for uid in select():
                n=order.index([17,arm,uid])//CHUNK
                with h5py.File(f'frames/frames_{n:02}.h5') as src:
                    src.copy(src[f'{arm}17/{uid}'],top,name=uid)
                restore_group(top[uid])
    print('Verified 9 excerpted streams')

if __name__=='__main__':main()
