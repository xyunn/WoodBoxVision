"""One SAM3 session per run. Use the geometry version pinned in its manifest."""
import json,sys,os,traceback,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'experiments/size_geometry_37'), str(root)]
dest=Path(sys.argv[1]).resolve()
os.environ['WOODBOX37_CACHE']=str(dest/'masks')
from detect37 import select,cv2,np,load_frame
manifest=json.loads((dest/'manifest.json').read_text())
from woodbox.visible_pipeline import MIN_PAIR_FILL, VERSION, run
from woodbox.mask_archive import save_raw

if type(manifest['version']) is not int or manifest['version']!=VERSION:
    raise ValueError("Unsupported batch version")
pair_fill=manifest.get('min_pair_fill',MIN_PAIR_FILL)
from sam37 import SAM3TextAdapter

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)

def poly(mask):
    contours=cv2.findContours(mask.view('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    return [cv2.approxPolyDP(c,1.15,True).reshape(-1,2).tolist() for c in contours if cv2.contourArea(c)>=3]

def predict(model,c,p,d):
    im,*_=load_frame(p,c)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    out=model.predictor(source=im,text=['wooden crate'])[0]
    raw=[]
    if out.masks is not None:
        scores=out.boxes.conf.float().cpu().numpy()
        masks=out.masks.data.cpu().numpy()
        assert masks.shape[1:]==gray.shape
        for k in np.argsort(-scores,kind='stable'):
            m=masks[k].astype('u1')
            x,y,w,h=cv2.boundingRect(m)
            if w*h:raw.append(([x,y,x+w,y+h],float(scores[k]),'wooden crate',m.view(bool),None))
    trace={}; checks={}
    rows=select(raw,None,gray,None,None,trace=trace,min_pair_fill=pair_fill,pair_checks=checks)
    assert len(rows)+len(trace)==len(raw)
    # Recovery needs suppressed pixels. Geometry writes the resolved mask cache.
    save_raw(dest/'raw_masks'/c/(p.stem+'.npz'),raw,gray.shape)
    candidates=[dict(instance_id='box_%02d'%i,confidence=s,bounds=box,paths=poly(m),decision=trace.get(i))
                for i,(box,s,_,m,_) in enumerate(raw,1)]
    for i,check in checks.items():
        candidates[i-1]['pair_check']=check
    save(d/'trace.json',candidates)
    assert cv2.imwrite(str(d/'rgb.jpg'),im,[1,93])
    thumb=cv2.resize(im,(192,round(im.shape[0]*192/im.shape[1])),interpolation=cv2.INTER_AREA)
    assert cv2.imwrite(str(d/'thumb.jpg'),thumb)
    return len(raw)

def failed(d,e):
    traceback.print_exc()
    save(d/'status.json',dict(error=str(e) or type(e).__name__))

def finish(c,p,d,n):
    try:
        r=run((c,p,dest), save_views=True, min_pair_fill=pair_fill)
        save(d/'status.json',dict(poses=r['poses'],refs=r['pairs'],raw=n,selected=len(r['reasons']),
            points=r['points'],matched_edges=r['matched_edges'],matched_ab=r['matched_ab'],
            matched_four=r['matched_four']))
    except Exception as e:failed(d,e)

def main():
    cv2.setNumThreads(1)
    entries=manifest['items']
    model=SAM3TextAdapter(root/'models/sam3.pt','cuda:0',1008,.25)
    with ThreadPoolExecutor(3) as pool:
        tasks=[]
        for i,e in enumerate(entries,1):
            c,key=e['cam'],e['key']
            p=dest/'input'/c/(key+'.jpg')
            d=dest/'frames'/c/key
            d.mkdir(parents=True,exist_ok=True)
            if (d/'status.json').exists():continue
            try:
                if shutil.disk_usage(dest).free<2*1024**3:raise RuntimeError('可用空间不足 2 GB')
                n=predict(model,c,p,d)
                tasks.append(pool.submit(finish,c,p,d,n))
            except Exception as exc:failed(d,exc)
            if i%25==0 or i<4:print(i,c,key,flush=True)
        for future in tasks:future.result()
    save(dest/'done.json',{'count':len(entries)})
if __name__=='__main__':main()
