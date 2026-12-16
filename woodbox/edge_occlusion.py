"""V40. Attribute an occlusion to a depth step only with independent support.

Dimensions are in camera millimetres. No RGB filename, layout or scene tags
enter these tests. A screen projection cannot establish physical contact.
"""
import cv2
import numpy as np
from fit37 import WIDTH, LENGTH, HEIGHT, SIGNS, fail
from probe import project
from screen37 import blocked
from woodbox.field_geometry import fit_candidate, finish

NOMINAL = np.array([WIDTH, LENGTH])
AREA_LIMIT = .012
# These are conservative engineering tolerances, not measured accuracy bounds.
EDGE_BAND = .04          # fraction of the board span normal to the tested edge
MIN_SPAN = .50           # do not pardon short patches at a corner
SIDE_TOL = 12.           # measured point to higher neighbor's side plane, mm
PLANE_TOL = 12.          # top surfaces versus transition returns, mm
COS_ALIGNMENT = np.cos(np.deg2rad(8))


def frame(row):
    return (np.mean(row['body_corners_3d_mm'], axis=0),
            np.asarray(row['rotation_matrix']),
            np.asarray(row.get('model_width_length_mm',row['measured_width_length_mm'])) / 2)


def observed_frame(row):
    """Reconstruct the independent edge-line centre from signed residuals."""
    c,R,half=frame(row)
    if 'size_fit' in row:
        delta=np.asarray(row['size_fit']['edge_offset_mm']).reshape(2,2)
        c=c+R[:,:2]@((delta[:,1]-delta[:,0])*.5)
        half=np.asarray(row['measured_width_length_mm'])/2
    return c,R,half


def strip_evidence(row, points):
    center, basis, half = frame(row)
    p = (points-center) @ basis
    axis = int(np.argmax(np.abs(np.median(p[:, :2], axis=0))/half))
    sign = 1 if np.median(p[:, axis]) > 0 else -1
    depth = half[axis] - sign*p[:, axis]
    lateral = p[:, 1-axis]
    lo, hi = np.percentile(lateral, [2, 98])
    d05,d95,d99 = np.percentile(depth,[5,95,99])
    band = (2*half[axis] if row.get('geometry_source') in ('flex_rim','direct_rim','section_rim') else NOMINAL[axis])*EDGE_BAND
    result = dict(edge=((1 if sign>0 else 3) if axis==0 else (2 if sign>0 else 0)),
                  span=float((hi-lo)/(2*half[1-axis])), inward_p95_mm=float(d95),
                  spread_mm=float(d95-d05), band_mm=float(band),
                  height_median_mm=float(np.median(p[:,2])))
    if d95>band or d99>1.5*band:
        result['reason']='interior'
    elif hi-lo < MIN_SPAN * 2*half[1-axis]:
        result['reason']='short_or_corner'
    elif d95-d05 > band or np.median(depth)<-2*band:
        result['reason']='wide_or_displaced'
    elif not row['size_consistent'] or row['edge_support'][result['edge']]<.5:
        result['reason']='weak_target'
    else:
        result['reason']='no_neighbor'
    return axis,sign,lo,hi,result


def sample_face(row, locations, mask, xyz, valid, K):
    center, R, _ = frame(row)
    u,v=np.rint(project(locations,K)).astype(int).T
    h,w=valid.shape
    visible=(u>=0)&(u<w)&(v>=0)&(v<h)
    u=u.clip(0,w-1);v=v.clip(0,h-1)
    z=(xyz[v,u]-center)@R[:,2]
    return visible & valid[v,u] & (mask[v,u]>0) & (z>=-PLANE_TOL) & (z<=38)


def verify_step(row, neighbor, points, axis, sign, lo, hi, masks, xyz, valid, K):
    """Use a common metric frame to test footprints, side returns and both tops."""
    if not neighbor['size_consistent']:
        return
    c,R,half=frame(row)
    nc,B,nhalf=frame(neighbor)
    direction=sign*R[:,axis]
    delta=nc-c
    b=int(np.argmax(np.abs(direction@B[:,:2])))
    if (delta@direction<=0 or B[:,2]@R[:,2]<COS_ALIGNMENT
            or abs(B[:,b]@direction)<COS_ALIGNMENT):
        return
    normal=R[:,2]
    separation=delta@normal
    if separation<=max(42.,.30*HEIGHT):
        return
    # The measured edge can lie several mm from the ideal outline. Validate
    # returns on the measured side, while retaining both footprint checks.
    bc,_,bh=observed_frame(neighbor)
    local=(points-bc)@B
    side=-np.sign(direction@B[:,b])
    offset=side*local[:,b]-bh[b]
    in_length=np.abs(local[:,1-b])<=bh[1-b]+SIDE_TOL
    if np.mean(in_length)<.90 or np.median(abs(offset))>2*SIDE_TOL:
        return
    # A real overhang can produce a long thin strip as well. Project nominal
    # corners onto the target tangent plane; never excuse a nominal intersection.
    nominal=nc+(SIGNS*NOMINAL/2)@B[:,:2].T
    gap=float(((nominal-c)@direction).min()-NOMINAL[axis]/2)
    if 'size_fit' in row or 'size_fit' in neighbor:
        ac,_,ah=observed_frame(row)
        other=bc+(SIGNS*bh)@B[:,:2].T
        fitted_gap=float(((other-ac)@direction).min()-ah[axis])
    else:
        fitted_gap=float(((np.asarray(neighbor['body_corners_3d_mm'])-c)@direction).min()-half[axis])
    transition=float(np.mean((local[:,2]<-PLANE_TOL)&(abs(offset)<=SIDE_TOL)&in_length))
    evidence=dict(neighbor=neighbor['instance_id'],height_step_mm=float(separation),
                  nominal_gap_mm=gap, fitted_gap_mm=fitted_gap, side_support=transition)
    span = NOMINAL[axis]
    if row.get('geometry_source') in ('flex_rim','direct_rim','section_rim'):
        # Both the fitted and independently observed footprints must separate.
        corners = nc+(SIGNS*nhalf)@B[:,:2].T
        gap=float(((corners-c)@direction).min()-half[axis])
        span=2*half[axis]
        evidence['model_gap_mm']=gap
    if gap<0 or fitted_gap < -.02*span:
        return dict(evidence,reason='footprint_intrusion')
    if transition<.65 or np.percentile(abs(offset),90)>1.5*SIDE_TOL:
        return dict(evidence,reason='unconfirmed_side')
    # Require several supported height transitions along the whole observed
    # length. A flat overhanging board can also be narrow and parallel.
    along_target = (points-c) @ R[:,1-axis]
    top_distance = (points-c) @ normal
    bins = np.linspace(lo, hi, 6)
    supported = 0
    for start, end in zip(bins, bins[1:]):
        zone = (along_target>=start)&(along_target<end)
        if zone.sum()<5:
            continue
        low, high=np.percentile(top_distance[zone],[10,90])
        if high-low>2*PLANE_TOL and np.median(local[zone,2]) < -PLANE_TOL:
            supported += 1
    evidence['transition_sections']=supported
    if supported<4:
        return dict(evidence,reason='flat_or_broken')
    # Probe the two actual neighboring surfaces at matching stations, in their
    # own planes. A gap or a missing return supplies no evidence for either.
    t=np.linspace(lo,hi,25)
    edge=c+half[axis]*direction+t[:,None]*R[:,1-axis]
    along=(edge-bc)@B[:,1-b]
    opposite=bc+side*bh[b]*B[:,b]+along[:,None]*B[:,1-b]
    def support(body, locations, inward):
        samples=[sample_face(body,locations+s*inward,masks[body['instance_id']],xyz,valid,K)
                 for s in (20.,30.,40.)]
        return np.sum(samples,axis=0)>=2
    both=support(row,edge,-direction)&support(neighbor,opposite,-side*B[:,b])
    evidence['paired_support']=float(both.mean())
    if both.mean()<.72:
        return dict(evidence,reason='missing_surfaces')
    return dict(evidence,reason='neighbor_step')


def footprint_relation(row, peer):
    """Compare board polygons in the lower face plane, removing camera parallax.

    The separating-axis gap is a lower bound on clearance between board
    outlines. These outlines do not model hidden walls, hardware or forces.
    """
    c,R,half=frame(row)
    nc,B,nhalf=frame(peer)
    def gap(a,b,relative):
        low=SIGNS*a
        high=(relative+(SIGNS*b)@B[:,:2].T)@R[:,:2]
        side=np.roll(high,-1,axis=0)-high
        axes=np.vstack((np.eye(2),side[:,::-1]*[-1,1]))
        axes=axes[np.linalg.norm(axes,axis=1)>1.e-6]
        axes/=np.linalg.norm(axes,axis=1)[:,None]
        p,q=low@axes.T,high@axes.T
        return float(max(np.max(p.min(0)-q.max(0)),np.max(q.min(0)-p.max(0))))
    ac,_,ah=observed_frame(row)
    bc,_,bh=observed_frame(peer)
    observed=gap(ah,bh,bc-ac)
    nominal=gap(NOMINAL/2,NOMINAL/2,nc-c)
    flexible=row.get('geometry_source') in ('flex_rim','direct_rim','section_rim')
    model=gap(half,nhalf,nc-c) if flexible else nominal
    normal_cos=float(np.clip(R[:,2]@B[:,2],-1,1))
    # Allow for tilt of an unseen wall before calling the top outlines separate.
    margin=SIDE_TOL+HEIGHT*np.sqrt(max(0.,1.-normal_cos**2))
    relation='undetermined'
    if row['size_consistent'] and peer['size_consistent'] and normal_cos>=COS_ALIGNMENT:
        if min(observed,model)>margin:
            relation='separate'
        elif max(observed,model)<-margin:
            relation='overlap_risk'
    return dict(footprint_relation=relation, separation_mm=observed,
                **({'model_separation_mm':model} if flexible else {}),
                nominal_separation_mm=nominal, separation_margin_mm=float(margin))


def covering_plane(row, points, neighbors):
    """A coherent patch belonging to a higher top is not a side-wall transition."""
    center,R,_=frame(row)
    hits=[]
    for peer in neighbors:
        if peer['instance_id']==row['instance_id']:continue
        c,B,half=frame(peer)
        step=float((c-center)@R[:,2])
        if step<=max(42.,.30*HEIGHT):
            continue
        p=(points-c)@B
        at_top=(np.abs(p[:,2])<=PLANE_TOL)
        within=(np.abs(p[:,:2])<=half+SIDE_TOL).all(axis=1)
        share=float((at_top&within).mean())
        if share>.5:
            relation=footprint_relation(row,peer)
            reason={'separate':'neighbor_projection','overlap_risk':'neighbor_cover',
                    'undetermined':'unconfirmed_cover'}[relation['footprint_relation']]
            hits.append(dict(neighbor=peer['instance_id'],top_support=share,
                             height_step_mm=step,reason=reason,**relation))
    if len(hits)>1:
        return dict(reason='ambiguous_neighbor')
    return hits[0] if hits else None


def inspect(row, neighbors, masks, xyz, valid, K, audit=None):
    comp={}; ev={}
    if not blocked(row,xyz,valid,ev,components=comp):
        return None
    segments=[]
    remaining=0.
    for j in np.argsort(-comp['areas'][1:])+1:
        region=comp['labels']==j
        area=int(comp['areas'][j])
        fraction=area/comp['inside']
        if fraction<=AREA_LIMIT:
            remaining=max(remaining,fraction)
            break
        yy,xx=np.nonzero(region&comp['fg'])
        points=xyz[yy+comp['y'],xx+comp['x']]
        axis,sign,lo,hi,record=strip_evidence(row,points)
        cover=covering_plane(row,points,neighbors)
        if cover:
            record.update(cover)
        elif record['reason']=='no_neighbor':
            matching=[]
            for other in neighbors:
                if other['instance_id']==row['instance_id']:continue
                trial=verify_step(row,other,points,axis,sign,lo,hi,masks,xyz,valid,K)
                if trial is not None:matching.append(trial)
            if len(matching)==1:
                record.update(matching[0])
            elif matching:
                record['reason']='ambiguous_neighbor'
        if record['reason']!='neighbor_step':
            remaining=max(remaining,fraction)
        record.update(area_px=area,raw_points=len(xx),fraction=float(fraction))
        if audit is not None:
            contours=cv2.findContours(region.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            record['paths']=[(cv2.approxPolyDP(p,.55,True).reshape(-1,2)+[comp['x'],comp['y']]).tolist()
                             for p in contours]
        segments.append(record)
    kind='neighbor_step' if remaining<=AREA_LIMIT else (
        'intrusion' if any(x['reason'] in ('interior','footprint_intrusion','neighbor_cover') for x in segments)
        else 'projected_occlusion' if all(x['reason'] in ('neighbor_projection','neighbor_step') for x in segments)
        else 'uncertain')
    info=dict(kind=kind,raw_ratio=ev['occlusion'],remaining_ratio=float(remaining),
              limit=AREA_LIMIT,area_px=comp['inside'],regions=segments)
    if audit is not None:
        audit.update(ev,occlusion_review=info)
    return info


def compare_overlap(row, others):
    p=np.float32(row['body_corners'])
    tests=[]
    for o in others:
        q=np.float32(o['body_corners'])
        ratio=cv2.intersectConvexConvex(p,q)[0]/min(cv2.contourArea(p),cv2.contourArea(q))
        tests.append((ratio,o['instance_id']))
    return max(tests,default=(0.,None))


def localize(obs, gray, xyz, valid, K, audits=None, *, candidate=fit_candidate, postcheck=None):
    """First lock in unoccluded fits. Restored proposals cannot certify one another."""
    lookup={o['instance_id']:o['mask'] for o in obs}
    pending=set()
    def initial(o):
        ident=o['instance_id']
        def screen(row,cloud,live,evidence):
            value=blocked(row,cloud,live,evidence)
            if value:pending.add(ident)
            return value
        return candidate(o,gray,xyz,valid,K,audit=None if audits is None else audits[ident],screen=screen)
    fits=[initial(o) for o in obs]
    result=finish(fits.copy(),xyz,valid,audits)
    trusted=[r for r in result if r['valid_pose_6d']]
    accepted=trusted.copy()
    proposals=[]
    for i,(o,row,first) in enumerate(zip(obs,result,fits)):
        ident=o['instance_id']
        audit=None if audits is None else audits[ident]
        if row['failure_reason']=='foreground_occlusion':
            info=inspect(first,trusted,lookup,xyz,valid,K,audit)
            row['occlusion_review']=info
            if info['kind']=='neighbor_step':
                proposals.append((i,first,info))
        elif ident in pending and not first['valid_pose_6d']:
            # The legacy rescan can fail its occlusion gate before finish().
            # Retry only that alternative, never bypass its other consistency gates.
            alt={};details=[]
            def rescreen(trial,cloud,live,ev):
                info=inspect(trial,trusted,lookup,cloud,live,K,ev)
                if info:details.append(info)
                return info is not None and info['kind']!='neighbor_step'
            trial=candidate(o,gray,xyz,valid,K,audit=alt,screen=rescreen)
            if trial['valid_pose_6d'] and details and details[0]['kind']=='neighbor_step':
                if audit is not None:audit.update(alt)
                proposals.append((i,trial,details[0]))
    for i,item,info in sorted(proposals,key=lambda z:-z[1]['score']):
        overlap=compare_overlap(item,accepted)
        if audits is not None:
            audits[item['instance_id']]['overlap']=overlap
        if overlap[0]>.025:
            item=fail(item,'overlapping_faces')
        else:
            accepted.append(item)
        # Keep full image contours only in the on-demand measurement trace.
        item['occlusion_review']=info
        result[i]=item
    if postcheck is not None:
        postcheck(fits,result,accepted,trusted,lookup,xyz,valid,K,audits)
    return result


def run(job, *, save_views=False, min_pair_fill=.79):
    from paired_input import load_frame
    from run37 import run as run_frame
    cam,path,dst=job
    prepared=load_frame(path,cam)
    status=run_frame(job,localize=localize,version=40,prepared=prepared,min_pair_fill=min_pair_fill)
    if save_views:
        from export37 import export
        status['points']=export(dst/'frames'/cam/path.stem,prepared=prepared)
    return status

