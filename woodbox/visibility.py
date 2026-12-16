"""V42 visibility review for rigid boards. Never creates grasp references.

A closer measured surface can project onto a lower box while being laterally
outside both board outlines. Require a separately localized foreground box,
its actual height, the visible lower surface, and no unresolved conflicts.
"""
import cv2
import numpy as np
from probe import plane_points
from screen37 import blocked
from woodbox.edge_occlusion import (frame, observed_frame, sample_face, AREA_LIMIT,
                                    SIDE_TOL, compare_overlap)
from woodbox.size_fit import localize as fit_rigid

OUTSIDE_MIN = .95
RIM_MIN = .72


def outside_both(row,points):
    """Require an actual XYZ outside the union of both padded board footprints."""
    outside = np.ones(len(points),bool)
    for transform in (frame,observed_frame):
        c,R,half=transform(row)
        xy=(points-c)@R[:,:2]
        outside &= np.any(np.abs(xy)>half+SIDE_TOL,axis=1)
    return outside


def rim_support(row,edge,uv,mask,xyz,valid,K):
    """Test the occluded stations on the target, not the foreground's XY."""
    c,R,half=frame(row)
    axis,sign=((1,-1),(0,1),(1,1),(0,-1))[edge]
    n=R[:,2]
    board=plane_points(uv,K,n,-c@n)
    if not len(board) or not np.isfinite(board).all() or np.any(board[:,2]<=0):
        return 0.
    tangent=R[:,1-axis]
    along=(board-c)@tangent
    lo,hi=np.percentile(along,[2,98])
    if hi-lo<1.:
        return 0.
    stations=np.linspace(lo,hi,25)
    side=sign*R[:,axis]
    edge_xyz=c+side*half[axis]+stations[:,None]*tangent
    samples=[sample_face(row,edge_xyz-side*d,mask,xyz,valid,K) for d in (20.,30.,40.)]
    return float(np.mean(np.sum(samples,axis=0)>=2))


def projection_evidence(row,review,trusted,mask,xyz,valid,K):
    """Record measured counts even for rejects. Only proved separation can pass."""
    parts=review['regions']
    if not parts or not row['valid_pose_6d']:
        return False
    matched=(row['size_consistent'] and review['kind']=='projected_occlusion'
             and all(p['reason']=='neighbor_projection' and
                     p['footprint_relation']=='separate' and p['neighbor'] in trusted
                     for p in parts))
    components={}
    if not blocked(row,xyz,valid,components=components):
        return False
    fg=components['fg']
    labels=components['labels']
    areas=components['areas']
    inside=components['inside']
    ids=[j for j in np.argsort(-areas[1:])+1 if areas[j]>AREA_LIMIT*inside]
    if len(ids)!=len(parts):
        return False
    # Use real returns only. Closing is for measuring a connected area, never
    # for asserting that a 3-D measurement exists at an interpolated pixel.
    y,x=np.nonzero(fg)
    yy=y+components['y']
    xx=x+components['x']
    pts=xyz[yy,xx]
    c,R,half=frame(row)
    inside_model=(np.abs((pts-c)@R[:,:2])<=half).all(axis=1)
    for label,p in zip(ids,parts):
        belongs=labels[y,x]==label
        count=int(belongs.sum())
        if not count or count!=p['raw_points'] or int(areas[label])!=p['area_px']:
            return False
        within=int(np.count_nonzero(inside_model & belongs))
        p.update(model_inside_points=within,model_outside_points=count-within)
    if not matched:
        return False
    external=outside_both(row,pts)
    core=np.zeros_like(fg,dtype=np.uint8)
    core[y[~external],x[~external]]=1
    core=cv2.morphologyEx(core,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(core)
    ratio=float(stats[1:,cv2.CC_STAT_AREA].max(initial=0)/inside)
    passes=ratio<=AREA_LIMIT
    for label,p in zip(ids,parts):
        belongs=labels[y,x]==label
        share=float(external[belongs].mean())
        uv=np.column_stack([xx[belongs],yy[belongs]])
        support=rim_support(row,p['edge'],uv,mask,xyz,valid,K)
        passes=passes and share>=OUTSIDE_MIN and support>=RIM_MIN
        p.update(outside_ratio=share,margin_mm=SIDE_TOL,core_ratio=ratio,board_support=support)
    return passes


def review_projections(fits,results,accepted,original,masks,xyz,valid,K,audits):
    """Restore only after all previous localization and occlusion decisions."""
    trusted={r['instance_id'] for r in original}
    for i in sorted(range(len(fits)),key=lambda k:-fits[k].get('score',0.)):
        prior=results[i]
        if prior['failure_reason']!='foreground_occlusion':
            continue
        r=fits[i]
        ident=r['instance_id']
        info=prior['occlusion_review']
        if not projection_evidence(r,info,trusted,masks[ident],xyz,valid,K):
            continue
        proven={p['neighbor'] for p in info['regions']}
        # The projection of the independently verified, separated peer
        # cannot suppress the lower pose. Other conflicts still veto it.
        overlap=compare_overlap(r,[p for p in accepted if p['instance_id'] not in proven])
        info['peer_projection_overlap']=float(compare_overlap(
            r,[p for p in accepted if p['instance_id'] in proven])[0])
        if audits is not None:
            audits[ident]['overlap']=overlap
        if overlap[0]>.025:
            continue
        info['kind']='separated_projection'
        for p in info['regions']:
            p['reason']='separated_projection'
        item=dict(r,occlusion_review=info,valid_grasp_reference=False,
                  grasp_references=[],grasp_reference_edge_indices=[],grasp_ready=False,
                  failure_reason='projection_reference_withheld')
        if audits is not None:
            audits[ident].update(occlusion_review=info,overlap=overlap)
        accepted.append(item)
        results[i]=item


def localize(obs,gray,xyz,valid,K,audits=None):
    return fit_rigid(obs,gray,xyz,valid,K,audits,postcheck=review_projections)


def run(job, *, save_views=False, min_pair_fill=.79):
    from paired_input import load_frame
    from run37 import run as run_frame
    cam,path,dst=job
    prepared=load_frame(path,cam)
    status=run_frame(job,localize=localize,version=42,prepared=prepared,
                     min_pair_fill=min_pair_fill)
    if save_views:
        from export37 import export
        status['points']=export(dst/'frames'/cam/path.stem,prepared=prepared)
    return status

