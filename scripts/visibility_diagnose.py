"""Measure how much of a V41 occluder is explained by coverage of modeled vs observed geometry."""
from pathlib import Path
import json, os, sys, csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments'
FOLDER=EXP/'visibility_42'
NEW=EXP/'ui_5'
OLD=EXP/'ui_4'
sys.path[:0]=[str(ROOT/'experiments/size_geometry_37'),str(ROOT)]
os.environ['WOODBOX37_CACHE']=str(NEW/'masks')
import cv2
import numpy as np
from woodbox.size_fit import fit_candidate,fit_seed,model_fit
from woodbox.edge_occlusion import frame, observed_frame, compare_overlap, sample_face, strip_evidence
from screen37 import blocked
from fit37 import SIGNS
from probe import fit_projection,project
from detect37 import read
from paired_input import load_frame
cv2.setNumThreads(1)
def load(p):return json.loads(p.read_bytes())
def data(i,entry):
    cam,key=entry['cam'],entry['key']
    name=Path(cam)/key
    current=load(NEW/'frames'/name/'result.json')['instances']
    relevant=[r for r in current if r['failure_reason']=='foreground_occlusion']
    if not relevant:return
    old={r['instance_id']:r for r in load(OLD/'frames'/name/'result.json')['instances']}
    history=load(EXP/'analysis_1/ui_4'/name/'audit.json')['boxes']
    p=NEW/'input'/name.with_suffix('.jpg')
    im,xyz,v,*_=load_frame(p,cam)
    K,_=fit_projection(xyz,v)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    obs={o['instance_id']:o for o in read(cam,p)}
    for r in relevant:
        box=r['instance_id'];o=obs[box];prior=old[box];q40=history[box]
        b={}
        row=fit_candidate(o,gray,xyz,v,K,b,fitter=partial(fit_seed,model_fit=model_fit))
        assert row['valid_pose_6d'] and np.allclose(b['dims'],row['measured_width_length_mm'])
        co={};a={}
        assert blocked(row,xyz,v,a,components=co)
        rev=r['occlusion_review']
        assert abs(a['occlusion']-rev['raw_ratio'])<1e-9
        region=rev['regions'][0]
        c,R,h=frame(row);oc,_,oh=observed_frame(row)
        def substitute(center,half):
            corners=center+SIGNS*half@R[:,:2].T
            contour=project(corners,K)
            if (contour<1).any() or (contour>=np.array([im.shape[1]-1,im.shape[0]-1])).any():return None
            model=dict(row,body_corners_3d_mm=corners.tolist(),body_corners=contour.tolist())
            ev={};blocked(model,xyz,v,ev)
            return ev['occlusion']
        label=np.argmax(co['areas'][1:])+1
        y,x=np.nonzero(co['fg']&(co['labels']==label))
        y+=co['y'];x+=co['x']
        pts=xyz[y,x];q=(pts-c)@R
        inner=np.minimum(h[0]-np.abs(q[:,0]),h[1]-np.abs(q[:,1]))
        axis,sign,lo,hi,_=strip_evidence(row,pts)
        stations=np.linspace(max(lo,-h[1-axis]),min(hi,h[1-axis]),25)
        edge=c+sign*h[axis]*R[:,axis]+stations[:,None]*R[:,1-axis]
        actual=np.mean(np.sum([sample_face(row,edge-sign*R[:,axis]*d,o['mask'],xyz,v,K) for d in (20.,30.,40.)],0)>=2)
        peers=[p for p in current if p['valid_pose_6d']]
        overlap,other=compare_overlap(row,peers)
        prior_key=('reference' if prior['valid_grasp_reference'] else 'pose' if prior['valid_pose_6d'] else prior['failure_reason'])
        rec=dict(i=i,frame=key,cam=cam,box=box,scene4=4 in entry['scenes'],previous=prior_key,
                reason=region['reason'],neighbor=region.get('neighbor'),top=region.get('top_support'),
                peer_clearance=region.get('separation_mm'),nominal_clearance=region.get('nominal_separation_mm'),
                old_width=(q40.get('dims') or [None,None])[0],old_length=(q40.get('dims') or [None,None])[1],
                width=oh[0]*2,length=oh[1]*2,raw40=q40.get('occlusion'),raw41=a['occlusion'],
                area_px=region['area_px'],interior_px=co['inside'],
                centered_observed=substitute(c,oh),observed=substitute(oc,oh),
                edge=region['edge'],inner_p95=float(np.percentile(inner,95)),outer_fraction=float(np.mean(inner<0.)),
                outside12=float(np.mean(inner < -12.)),n=len(x),depth_median=float(np.median(q[:,2])),
                edge_support=row['edge_support'][region['edge']],min_support=min(row['edge_support']),
                material=b['material'],owned=b['owned'],rim=actual,overlap=overlap,other=other,
                size_ok=row['size_consistent'],score=row['score'],angle=b['angle'],
                center_delta=row['size_fit']['center_shift_mm'])
        yield rec,(xyz,im,pts,q,row,K,co,region,q40,b,rev)
def analyze(job):
    return [rec for rec,_ in data(*job)]
if __name__=='__main__':
    FOLDER.mkdir(exist_ok=True)
    items=load(NEW/'manifest.json')['items']
    with ProcessPoolExecutor(4) as pool:rows=[rec for group in pool.map(analyze,enumerate(items)) for rec in group]
    assert len(rows)==276
    with (FOLDER/'geometry_check.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for name,rr in [('all',rows),('435',[r for r in rows if r['cam']=='435le'])]:
        for title,a in [('all',rr),('hadPose',[r for r in rr if r['previous'] in ('pose','reference')]),
                        ('early',[r for r in rr if r['previous'] not in ('pose','reference','foreground_occlusion')])]:
            print(name,title,len(a),[(k,sum(r[k] is not None and r[k]<=.012 for r in a),sum(r[k] is None for r in a)) for k in ['observed','centered_observed']],
                  'outside',sum(r['outer_fraction']>=.95 for r in a),'over12',sum(r['outside12']>=.95 for r in a))

