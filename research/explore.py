"""Offline, self-contained experiment browser. Optionally serve any per-trial RGB + tactile film."""
from pathlib import Path
from io import BytesIO
import base64,csv,json,re,argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler,HTTPServer
import numpy as np
from PIL import Image
from frames import load_frames

MEDIA=Path('media')
SEEDS=[17,41,83,109,137]
MASS=[43,51,63,79,90,104]
MU=[.32,.38,.46,.54,.62,.70]
def b64(a):return base64.b64encode(a).decode()

@lru_cache(maxsize=9)
def film(arm,seed,uid):
    rgb,mono=load_frames(arm,seed,uid)
    array=np.zeros((130,96,320,3),'u1')
    array[:,:,:128]=rgb
    for j in range(2):array[:,:,128+j*96:224+j*96]=mono[:,j,:,:,None]
    grid=array.reshape(13,10,96,320,3).transpose(0,2,1,3,4).reshape(1248,3200,3)
    out=BytesIO()
    Image.fromarray(grid).save(out,format='PNG',compress_level=4)
    return out.getvalue()

def generate():
    import pandas as pd
    s=np.load('results/signals.npz')
    a=s['data']
    rows=pd.read_csv('results/main.csv').sort_values('order')
    assert len(a)==len(rows)==5400
    assert np.array_equal(s['order'],rows[['train_seed','arm','uid']].values.astype(str))
    # int16 display values. Only the original float64 traces are used for scoring.
    scale=np.array([100,100,100,100,1,1,1,100,100])
    quant=np.rint(a*scale)
    if np.max(np.abs(quant))>32766:raise ValueError(np.abs(quant).max(axis=(0,1)))
    blob=b64(quant.astype('<i2').tobytes())
    details={}
    for r in rows.itertuples():
        key=f'{r.arm}{r.train_seed}/{r.uid}'
        # index, outcome, first drop (ms), response (ms), terminal error (microns), preheld
        outcome=0 if r.success else 1 if r.drop else 2 if not r.lifted else 3
        details[key]=[r.order,outcome,round(r.first_drop_s*1000) if r.drop else 0,
                      int(r.response_ms) if np.isfinite(r.response_ms) else 0,
                      round(r.xy_error*1000),int(r.preheld)]
    films={}
    for row in json.loads((MEDIA/'examples.json').read_text()):
        a,s,u=row['arm'],row['train_seed'],row['uid']
        films[f'{a}{s}/{u}']=b64(film(a,s,u))
    js=dict(info=details,masses=MASS,mus=MU,seeds=SEEDS,scale=scale.tolist(),films=films)
    template=Path('explorer.html.in').read_text()
    html=template.replace('@@CONFIG@@',json.dumps(js,separators=(',',':'))).replace('@@SIGNALS@@',blob)
    (MEDIA/'explorer.html').write_text(html)
    print(f'Offline page with {len(details)} traces and {len(films)} films, {len(html)/1e6:.1f} MB')
    
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path=self.path.split('?',1)[0]
        if path in ('/','/explorer.html'):
            data=(MEDIA/'explorer.html').read_bytes()
            mime='text/html; charset=utf-8'
        elif path in ('/comparison.mp4','/demonstrations.mp4'):
            data=(MEDIA/path.lstrip('/')).read_bytes()
            mime='video/mp4'
        elif path=='/output/pdf/GraspRecovery.pdf':
            data=Path('output/pdf/GraspRecovery.pdf').read_bytes()
            mime='application/pdf'
        elif match:=re.fullmatch(r'/film/([ABC])(17|41|83|109|137)/(test_[0-3][0-9]_0[0-4]_[01])[.]png',path):
            a,s,u=match.groups()
            if int(u.split('_')[1])>35:return self.send_error(404)
            try:data=film(a,int(s),u)
            except (OSError,KeyError,ValueError):return self.send_error(404,'Trial image archive not found')
            mime='image/png'
        else:return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-type',mime)
        self.send_header('Content-length',str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(data)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serve',action='store_true')
    p.add_argument('--port',type=int,default=8037)
    args=p.parse_args()
    if args.serve:
        with HTTPServer(('127.0.0.1',args.port),Handler) as httpd:
            print(f'http://127.0.0.1:{httpd.server_port}/  ·  Ctrl+C to quit',flush=True)
            try:httpd.serve_forever()
            except KeyboardInterrupt:pass
    else:generate()
