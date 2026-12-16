"""Visual reference audit for published WoodBoxVision results. See README.md."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
UNIT = np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)


def poly(data):
    a=np.array(data,np.float32)
    if a.shape!=(4,2) or not np.isfinite(a).all() or not cv2.isContourConvex(a):
        raise ValueError(f"Invalid quadrilateral {data}")
    return a


def iou(a,b):
    area=cv2.intersectConvexConvex(a,b)[0]
    return float(area/(cv2.contourArea(a)+cv2.contourArea(b)-area))


def assign(matrix):
    """Maximum cardinality, then total IoU. Sparse because of the 0.50 gate."""
    choices=[np.flatnonzero(row>=.50).tolist() for row in matrix]
    future=[0]*(len(choices)+1)
    for i in reversed(range(len(choices))):
        future[i]=future[i+1] | sum(1<<j for j in choices[i])
    @lru_cache(None)
    def solve(i,used):
        if i==len(choices): return 0,0.,()
        best=solve(i+1,used&future[i+1])
        for j in choices[i]:
            if used & (1<<j): continue
            n,v,pairs=solve(i+1,(used|(1<<j))&future[i+1])
            best=max(best,(n+1,v+matrix[i,j],((i,j),)+pairs))
        return best
    return solve(0,0)[2]


def project(q,uv):
    H=cv2.getPerspectiveTransform(UNIT,q)
    return cv2.perspectiveTransform(np.array([uv],np.float32),H)[0]


def axis(q,edges):
    a,b=sorted(edges)
    if a not in (0,1) or b!=a+2: raise ValueError("Expected opposite edges")
    v=q[a+1]-q[a]+q[b]-q[(b+1)%4]
    return np.degrees(np.arctan2(float(v[1]),float(v[0])))


def compare(ref,pred,q,p,scale):
    edges=ref['batten_edges']
    lengths=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
    side=float(min(lengths[:2]+lengths[2:])/2)
    center=float(np.linalg.norm(project(q,[[.5,.5]])-project(p,[[.5,.5]])))
    m=dict(id=pred['instance_id'],iou=iou(q,p),short_side_px=side,center_px=center,
           center_frac=center/side,axis_deg=None,point_max_frac=None,point_errors_px=None)
    if pred['valid_grasp_reference']:
        delta=axis(q,edges)-axis(p,pred['grasp_reference_edge_indices'])
        m['axis_deg']=float(abs((delta+90)%180-90))
        target=project(q,[(UNIT[e]+UNIT[(e+1)%4])/2 for e in edges])
        points=np.array([r['pixel'] for r in pred['grasp_references']])/scale
        if points.shape!=(2,2) or not np.isfinite(points).all(): raise ValueError("Invalid points")
        errors=min((np.linalg.norm(target-x,axis=1) for x in (points,points[::-1])),
                   key=lambda d:(max(d),sum(d)))
        m.update(point_max_frac=float(max(errors)/side),point_errors_px=errors.tolist())
    return m


def score(r,result):
    reg=result['registration']
    shape=[int(r['height']),int(r['width'])]
    if (result['frame'],reg['camera'],reg['source_shape'])!=(r['frame'],r['camera'],shape):
        raise ValueError('Frame, camera or source size mismatch')
    scale=np.array(reg['source_to_working_scale'],dtype=float)
    if not np.allclose(shape*scale[::-1],reg['working_shape'],atol=1):
        raise ValueError('Registration scale mismatch')
    rows=[o for o in result['instances'] if o['valid_pose_6d']]
    gt=[poly(g['quad']) for g in r['faces']]
    poses=[poly(np.array(o['body_corners'])/scale) for o in rows]
    mat=np.array([[iou(q,p) for p in poses] for q in gt])
    pairs=assign(mat)
    matches=[dict(ref=i,**compare(r['faces'][i],rows[j],gt[i],poses[j],scale)) for i,j in pairs]
    missed=sorted(set(range(len(gt)))-{i for i,j in pairs})
    uncertain=[]; unmatched=[]
    for j,p in enumerate(poses):
        if any(k==j for _,k in pairs): continue
        center=tuple(map(float,project(p,[[.5,.5]])[0]))
        def inside(q): return cv2.pointPolygonTest(np.asarray(q,np.float32),center,False)>=0
        ignored=(not any(inside(g) for g in gt) and not any(mat[:,j]>=.50)
                 and any(inside(z) for z in r['ignore_regions']))
        (uncertain if ignored else unmatched).append(rows[j]['instance_id'])
    return dict(camera=r['camera'],frame=r['frame'],references=len(gt),poses=len(poses),
                matches=matches,missed=missed,uncertain=uncertain,unmatched=unmatched)


def stats(values):
    if not values: return None
    return {f'p{k}':float(np.percentile(values,k)) for k in [5,50,95]}


def summarize(frames):
    m=[match for f in frames for match in f['matches']]
    g=[v for v in m if v['axis_deg'] is not None]
    n=sum(f['references'] for f in frames)
    p=sum(f['poses'] for f in frames)
    u=sum(len(f['uncertain']) for f in frames)
    aligned=sum(v['axis_deg']<=10 for v in g)
    localized=sum(v['point_max_frac']<=.10 for v in g)
    joint=sum(v['point_max_frac']<=.10 and v['axis_deg']<=10 for v in g)
    def ratio(a,b): return a/b if b else None
    return dict(frames=len(frames),references=n,poses=p,matched=len(m),missed=n-len(m),
                uncertain=u,unmatched=p-u-len(m),recall=ratio(len(m),n),
                precision_excluding_uncertain=ratio(len(m),p-u),matched_over_all_poses=ratio(len(m),p),
                matched_with_references=len(g),aligned_10deg=aligned,axis_rate=ratio(aligned,len(g)),
                both_points_within_10pct=localized,points_rate=ratio(localized,len(g)),
                joint=joint,joint_recall=ratio(joint,n),
                iou=stats([v['iou'] for v in m]),center_frac=stats([v['center_frac'] for v in m]),
                axis_deg=stats([v['axis_deg'] for v in g]),point_max_frac=stats([v['point_max_frac'] for v in g]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Changed frozen data: '+name)
    refs=json.loads((HERE/'reference.json').read_text())
    frames=[]
    for r in refs:
        path=args.root/'frames'/r['camera']/r['frame']/'result.json'
        frames.append(score(r,json.loads(path.read_text())))
    metrics={cam:summarize([f for f in frames if f['camera']==cam]) for cam in sorted({r['camera'] for r in refs})}
    metrics['all']=summarize(frames)
    print(json.dumps(metrics,indent=2,allow_nan=False))
    if args.out:
        args.out.write_text(json.dumps(dict(root=str(args.root),metrics=metrics,frames=frames),indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main()
