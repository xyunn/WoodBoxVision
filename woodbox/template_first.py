"""V50. From plane XYZ to a rigid plate; refine by four independent rim scans."""
from pathlib import Path
import cv2
import numpy as np
from metric37 import raw_map
from fit37 import evaluate_face, fail
from woodbox import boundary_fit as rim
from woodbox import depth_completeness as depth
from woodbox.board_template import match, HALF, OUT, TANGENT, distances, record, rectangle
from woodbox.edge_occlusion import localize as resolve
from woodbox.geometry_guard import check_board, MIN_PAIR_FILL
from woodbox.mask_recovery import run_with_checks
from woodbox.visibility import review_projections


VERSION=50


def rotation(a):
    return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])


def rim_support(data,points,side,*,transitions=None,half=HALF):
    """Allow a material terminus near the rim only with independent evidence."""
    arc=np.zeros((4,rim.STATIONS),bool)
    for j,t in enumerate(TANGENT):
        tangent=points[(side==j)&(abs(points@OUT[j]-abs(OUT[j])@half)<=6.)]@t
        u=np.linspace(-.88,.88,rim.STATIONS)*(abs(t)@half)
        arc[j]=(abs(u[:,None]-tangent)<=4.).any(1)
    _,gray,z,valid,_,live=data
    # Paired samples across the rim. A mask exit or missing depth alone
    # contributes no additional votes. Interior backing is checked again.
    a=rim.BAND+np.arange(-5,6)
    inside=valid[...,a-5]&(abs(z[...,a-5])<10)
    turn=valid[...,a+5]&(abs(z[...,a+5])>10)&(abs(z[...,a+5]-z[...,a-5])>=9)
    light=live[...,a-2]&live[...,a+2]&(abs(gray[...,a-2]-gray[...,a+2])>=14)
    extra=arc & (inside&(turn|light)).any(2)
    if transitions is not None:
        # Sustained XYZ ramps still require the same inside backing tests.
        extra |= transitions
    return rim.rim_evidence(data,extra=extra)


def joint_offsets(data,angle):
    """For a common angle, jointly place opposing edges at their fixed span.

    Sampling at opposite offsets prevents independent edge peaks from growing
    the rectangle. Search in the cloud frame, penalizing discontinuous inside
    material and favouring support distributed along both opposing sides.
    """
    along,_,z,known,own,_=data
    strength,good=rim.responses(data)
    s=angle
    co,sn=np.cos(s),np.sin(s)
    radius=HALF[[1,0,1,0]]
    delta=np.arange(-13.,14.)
    index=np.arange(rim.STATIONS)[None,:]
    fields=[]
    for i,r in enumerate(radius):
        loc=((r+delta[:,None]-along[i]*sn)/co-r)
        idx=np.rint(loc).astype(int)+rim.BAND
        support=np.maximum.reduce([good[i,index,idx+j] for j in (-3,-2,-1,0,1,2,3)])
        grade=np.maximum.reduce([strength[i,index,idx+j] for j in (-2,-1,0,1,2)])
        low=known[i,index,idx-8]&(z[i,index,idx-8]<-15.)
        backing=known[i,index,idx-8]&own[i,index,idx-8]&(abs(z[i,index,idx-8])<12.)
        fields.append(grade.mean(1)+.24*support.mean(1)+.18*backing.mean(1)-low.mean(1))
    def balance(i,j):
        a,b=fields[i],fields[j][::-1]
        score=a+b+.65*np.minimum(a,b)-.0018*delta**2
        return delta[np.argmax(score)]
    return np.array([balance(1,3),balance(2,0)])@rotation(s)


def optimize(c,R,args,fit,info,audit):
    _,_,check,_,p,side=fit
    initial=rim.profiles(c,R,HALF,*args)
    # Recover unrestricted rim observations. The proposed dimension changes
    # never enter the transformation or the corners of the rigid template.
    angle,shift,_,_,_=rim.optimize(initial,HALF)
    free_rotation=rotation(angle)
    to_seed=shift@free_rotation
    quality=[]
    options=[(part,part*to_seed) for part in (1.,.5,0.)]
    options.append((1.,joint_offsets(initial,angle)))
    for part,d in options:
        A=rotation(angle*part)
        C=c+R[:,:2]@d
        B=R.copy()
        B[:,:2]=R[:,:2]@A.T
        data=initial if part==0 else rim.profiles(C,B,HALF,*args)
        support=rim_support(data,(p-d)@A.T,side)
        weights=np.array([a['support'] for a in support])
        # Edge refinement retains a single common rotation and translation.
        # Do not use holdout distances to choose the candidate.
        intensity,_=rim.responses(data)
        evidence=intensity[...,rim.BAND-2:rim.BAND+3].max(2).mean(1)
        low=data[3][...,rim.BAND-8]&(data[2][...,rim.BAND-8]<-15.)
        risk=max(rim.longest_run(a) for a in low)/rim.STATIONS
        score=(evidence.mean()+.35*weights.mean()+.25*min(weights)-.65*risk
               -.65*max(e['drop'] for e in support)-.003*np.linalg.norm(d))
        quality.append((score,C,B,A,d,data,support,part))
    score,C,B,A,d,data,edges,part=max(quality,key=lambda x:x[0])
    median,p90=distances(check,d,A)
    # Estimate real dimensions separately. Re-fit unconstrained edge
    # responses after the selected update, retaining only their observations.
    raw_angle,raw_shift,free_model,measured,residual=rim.optimize(
        data,HALF,evidence=info if args[0] is None else None)
    half_delta=(free_model-2*HALF)/2
    observed=residual+np.repeat(half_delta,2)+np.repeat(raw_shift,2)*np.array([-1,1,-1,1])
    # Keep observed cloud extents separate from the optical/depth scan.
    signed=np.sum(((p-d)@A.T)*OUT[side],axis=1)
    spans=np.array([np.median(signed[side==j]) for j in range(4)])
    info['xyz_span_mm']=(spans[[1,0]]+spans[[3,2]]).tolist()
    offset=OUT@d
    rim.competing_edges(initial,edges,offset)
    info.update(edge_shift_mm=float(np.linalg.norm(d)),edge_angle_deg=float(np.degrees(angle*part)),
                edge_error_mm=float(median),edge_p90_mm=float(p90),observed_mm=measured.tolist(),
                measured_angle_deg=float(np.degrees(raw_angle)))
    return validate_fit(C,B,args[3],info,audit,edges,measured,observed,score)


def validate_fit(C,B,K,info,audit,edges,measured,observed,score,*,half=HALF):
    """Common independent contour checks for measured rectangles. Offsets are -X,+X,-Y,+Y."""
    median,p90=info['edge_error_mm'],info['edge_p90_mm']
    evidence=dict(ref_min_support=rim.REF_MIN_SUPPORT,ref_max_drop=rim.REF_MAX_DROP,
                  competing_shift_mm=rim.COMPETING_SHIFT,competing_min=rim.COMPETING_MIN,
                  center_shift_mm=info['edge_shift_mm'],
                  angle_shift_deg=info['edge_angle_deg'],fitted_mm=(2*half).tolist(),edges=edges,
                  max_drop=rim.MAX_DROP,min_support=rim.MIN_SUPPORT,max_occlusion=rim.MAX_OCCLUSION)
    if 'cloud_quad' in info:
        evidence['coarse_quad'] = info['cloud_quad']
    size=dict(model_mm=(2*half).tolist(),observed_mm=measured.tolist(),nominal_mm=(2*HALF).tolist(),
              edge_offset_mm=observed.tolist(),rms_mm=float(np.sqrt(np.mean(observed**2))),
              center_shift_mm=info['edge_shift_mm'],angle_shift_deg=info['edge_angle_deg'])
    audit.update(boundary=evidence,size_fit=size,quad=rectangle(C,B,K,half),dims=measured.tolist())
    edges_ok=all([record(info,'边缘优化平移',info['edge_shift_mm'],'≤',14.,'mm',7),
                  record(info,'优化后中位距离',median,'≤',10.,'mm',7),
                  record(info,'优化后 P90',p90,'≤',25.,'mm',7),
                  record(info,'最大边线偏移',max(abs(observed)),'≤',15.,'mm',7)])
    if not edges_ok:
        return 'template_geometry_conflict',None
    support=np.array([e['support'] for e in edges])
    if not record(info,'最弱边支撑率',min(support)*100,'≥',rim.MIN_SUPPORT*100,'%',7):
        return 'template_edge_unsupported',None
    return None,(C,B,measured,support,size,evidence,score)


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None,optimizer=optimize,refine_size=False,matcher=match):
    audit={} if audit is None else audit
    mask=o['mask']
    why,fit=matcher(mask,xyz,valid,K,audit,refine_size=refine_size)
    def refuse(reason):
        if 'template_fit' in audit:
            audit['template_fit']['reason']=reason
        return fail(o,reason)
    if why:
        return refuse(why)
    c,R=fit[:2]
    info=audit['template_fit']
    why,result=optimizer(c,R,(gray,xyz,valid,K,mask),fit,info,audit)
    if why:
        return refuse(why)
    C,B,measured,support,size,bounds,score=result
    info['reason']=None
    model=np.asarray(size['model_mm'])
    row=evaluate_face(o,xyz,valid,K,C,B,model,measured,support[rim.ORDER],score,size,audit,
                      fitted_probes=refine_size)
    if not row['valid_pose_6d']:
        return row
    guard=check_board(row,mask,xyz,valid,K,R[:,0],True)
    audit['board_guard']=guard
    if guard['reason']:
        return fail(o,guard['reason'])
    edges=bounds['edges']
    if max(e['drop'] for e in edges)>rim.MAX_DROP:
        return dict(fail(o,'rim_depth_mismatch'),boundary=bounds)
    reason=None
    if max(e['occlusion'] for e in edges)>rim.MAX_OCCLUSION:
        reason='rim_occlusion'
    elif row['valid_grasp_reference'] and any(e['support']<rim.REF_MIN_SUPPORT or
            e['drop']>rim.REF_MAX_DROP or e['competing'] for e in edges):
        reason='rim_reference_unconfirmed'
    if reason:
        row.update(valid_grasp_reference=False,grasp_references=[],grasp_reference_edge_indices=[],
                   failure_reason=reason)
    row.update(geometry_source='template_first',boundary=bounds,
               template_fit={k:v for k,v in info.items() if k not in ('checks','seed_quad','cloud_quad')})
    return row


def localize(obs,gray,xyz,valid,K,audits=None):
    return resolve(obs,gray,xyz,valid,K,audits,candidate=candidate,postcheck=review_projections)


def reference_depth(row,raw,scale):
    """Measure both reference sides on the original PLY, before export."""
    w,l=row['model_width_length_mm']
    project=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,l],[0,l]]),
                                        np.float32(row['body_corners']))
    u=np.linspace(.06*w,.94*w,rim.STATIONS)
    q=np.stack([np.c_[u,np.full_like(u,t)] for t in (8.,l-8.)])
    xy=cv2.perspectiveTransform(q.reshape(-1,1,2),project).reshape(q.shape)
    x,y=np.moveaxis(np.rint((xy+.5)/scale-.5).astype(int),-1,0)
    h,width=raw.shape[:2]
    ok=(x>=0)&(y>=0)&(x<width)&(y<h)
    measured=raw[y.clip(0,h-1),x.clip(0,width-1)].astype(float)*1000.
    ok &= np.isfinite(measured).all(2)&(measured[...,2]>0)
    normal=np.asarray(row['rotation_matrix'])[:,2]
    center=np.mean(row['body_corners_3d_mm'],axis=0)
    low=np.zeros_like(ok)
    low[ok]=(measured[ok]-center)@normal < -15.
    extra = {}
    if row.get('template_fit',{}).get('method') in ('direct_rim','section_rim'):
        # A gap in the measured support must not split a low run into two
        # apparently acceptable fragments.
        extra['bad_run'] = [rim.longest_run(a)/rim.STATIONS for a in (low | ~ok)]
    return dict(samples=rim.STATIONS,limit=rim.MAX_OCCLUSION,**extra,
                low_counts=low.sum(1).tolist(),unknown_counts=(~ok).sum(1).tolist(),
                low_run=[rim.longest_run(a)/rim.STATIONS for a in low])


def check_results(rows,reg,audits=None):
    output=depth.check_results(rows,reg,audits)
    raw=raw_map(Path(reg['source_ply']),reg['source_shape'])['xyz']
    scale=np.asarray(reg['source_to_working_scale'])
    for row in output:
        if not row['valid_pose_6d']:
            continue
        evidence=reference_depth(row,raw,scale)
        row['reference_depth']=evidence
        if audits is not None:
            audits[row['instance_id']]['reference_depth']=evidence
        if row['valid_grasp_reference'] and max(evidence.get('bad_run',evidence['low_run']))>evidence['limit']:
            row.update(failure_reason='template_reference_drop',valid_grasp_reference=False,
                       grasp_reference_edge_indices=[],grasp_references=[])
    return output


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=check_results,locator=localize)
