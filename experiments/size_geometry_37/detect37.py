from pathlib import Path
import numpy as np,cv2,sys,csv,json,time,os
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.append(str(ROOT/'.sam3_deps'))
CACHE=Path(os.environ.get('WOODBOX37_CACHE',HERE/'masks_1'))
from paired_input import load_frame
from proposals import select

def items():
    with (ROOT/'datasets/woodbox_20261121/pairs.csv').open() as f:
        rows=list(csv.DictReader(f))
    for c in ['FemtoBolt','435le']:
        rr=sorted((x for x in rows if x['camera']==c),key=lambda x:x['frame'])
        for x in rr:
            p=ROOT/'datasets/woodbox_20261121'/x['rgb_path']
            assert p.with_suffix('.ply')==ROOT/'datasets/woodbox_20261121'/x['ply_path'] and p.stem==x['frame']
            yield c,p
def cache(c,p):return CACHE/c/(p.stem+'.npz')
def read(c,p):
    with np.load(cache(c,p)) as f:
        return [dict(instance_id='box_%02d'%i,confidence=float(v),mask=np.unpackbits(f['bits'][k],count=int(np.prod(f['shape']))).reshape(f['shape'])) for k,(i,v) in enumerate(zip(f['ids'],f['scores']))]
if __name__=='__main__':
    import torch
    from sam37 import SAM3TextAdapter
    cv2.setNumThreads(2)
    model=SAM3TextAdapter(ROOT/'models/sam3.pt','cuda:0',1008,.25)
    start=time.time()
    jobs=list(items())
    if len(sys.argv)>1:
        requested=set(sys.argv[1:])
        jobs=[j for j in jobs if j[1].stem in requested]
        if len(jobs)!=len(requested):raise ValueError('Unknown or ambiguous frame')
    for i,(c,p) in enumerate(jobs[::15]+[j for k,j in enumerate(jobs) if k%15],1):
        dst=cache(c,p)
        if dst.exists():continue
        dst.parent.mkdir(exist_ok=True,parents=True)
        im=cv2.imread(str(p));h,w=im.shape[:2]
        if max(h,w)>1440:im=cv2.resize(im,(1440,round(h*1440/w)),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        out=model.predictor(source=im,text=['wooden crate'])[0]
        raw=[]
        if out.masks is not None:
            scores=out.boxes.conf.float().cpu().numpy()
            masks=out.masks.data.cpu().numpy()
            assert masks.shape[1:]==gray.shape
            for k in np.argsort(-scores,kind='stable'):
                m=masks[k].astype(np.uint8)
                x,y,w,h=cv2.boundingRect(m)
                if w*h:raw.append(([x,y,x+w,y+h],float(scores[k]),'wooden crate',m.view(bool),None))
        rows=select(raw,None,gray,None,None)
        tmp=dst.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,shape=gray.shape,ids=[int(r['instance_id'][4:]) for r in rows],
            scores=[r['confidence'] for r in rows],bits=[np.packbits(r['mask']) for r in rows])
        os.replace(tmp,dst)
        if i<=3 or i%25==0 or i==len(jobs):print(i,c,p.stem,len(rows),round(time.time()-start,2),flush=True)
