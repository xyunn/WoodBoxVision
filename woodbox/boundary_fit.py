"""V44. Joint metric refinement of a coarse pose against the four visible rims.

All distances are in the fitted face plane, in camera millimetres. Image labels,
camera IDs and scene layouts do not enter the optimizer. A missing depth is
neither a surface nor a depth transition.
"""
import cv2
import numpy as np
from fit37 import WIDTH, LENGTH, evaluate_face, fail
from probe import project
from woodbox.edge_occlusion import frame, localize as resolve_frame
from woodbox.geometry_guard import guarded_candidate, check_board, MIN_PAIR_FILL
from woodbox.visibility import review_projections

VERSION = 44
NOMINAL = np.array([WIDTH, LENGTH])
# Outward directions around the perimeter starting at the first reference edge.
OUT = np.array([[0.,-1.],[1.,0.],[0.,1.],[-1.,0.]])
ORDER = [3,1,0,2]  # legacy scan order -X,+X,-Y,+Y
STATIONS = 65
BAND = 35
STEPS = np.arange(-BAND, BAND+1)
ANGLES = np.deg2rad(np.arange(-3.,3.01,.25))
SHIFTS = np.arange(-21.,22.)
# Engineering limits for the central 88% of each side.
MAX_DROP = .28
MIN_SUPPORT = .38
MAX_OCCLUSION = .06
REF_MIN_SUPPORT = .50
REF_MAX_DROP = .15
COMPETING_SHIFT = 10.
COMPETING_MIN = .50


def profiles(c, R, half, gray, xyz, valid, K, mask, *, sections=None):
    """Rectify only narrow cross sections. Sample all XYZ from actual pixels."""
    normal = OUT @ R[:,:2].T
    tangent = np.roll(normal, -1, axis=0)
    if sections is None:
        radius = half[[1,0,1,0],None]
        along = half[[0,1,0,1],None] * np.linspace(-.88, .88, STATIONS)
    else:
        # Each section has its own measured origin, with no enclosing box.
        along, radius = sections
    lines = c + along[:,:,None]*tangent[:,None]
    rays = lines[:,:,None,:] + (radius[:,:,None,None]+STEPS[None,None,:,None])*normal[:,None,None]
    uv = project(rays,K).astype('f')
    h,w = valid.shape
    x,y = np.rint(uv).astype(int).transpose(3,0,1,2)
    live = (x>=1)&(x<w-1)&(y>=1)&(y<h-1)&(rays[...,2]>0)
    x,y = x.clip(0,w-1), y.clip(0,h-1)
    known = valid[y,x] & live
    z = (xyz[y,x]-c) @ R[:,2]
    own = (mask[y,x]>0)&live
    if gray is None:
        # All optical votes use differences. No RGB sampling or reweighting
        # in this mode. Leave depth validity and SAM region membership intact.
        intensity = np.zeros(x.shape, dtype='f')
    else:
        intensity = cv2.remap(gray,uv.reshape(-1,len(STEPS),2),None,
                              cv2.INTER_LINEAR).reshape(x.shape).astype('f')
    return along, intensity, z, known, own, live


def responses(data):
    """Support must come from the material immediately inside a transition.

    A distant lower plane on its own cannot vote for an edge. Avoid circular
    shifts and do not turn a camera border into an optical edge.
    """
    along, g, z, valid, own, live = data
    def at(q,k):
        return q[..., np.clip(np.arange(len(STEPS))+k,0,len(STEPS)-1)]
    def fraction(q,offsets):
        return np.mean([at(q,k) for k in offsets],axis=0,dtype='f')
    near = valid & (z>=-12) & (z<=38)
    interior = fraction(near & own, (-5,-9,-13))
    low = fraction(valid & (z < -12),(-5,-9,-13))
    exterior = np.maximum(fraction(valid & (z < -10),(4,8,12)),
                          fraction(valid & (z > 11),(4,8,12)))
    exit_mask = at(own,-4)&~at(own,4)
    contrast = at(g,-2)-at(g,2)
    # A darkening edge and a later brightening edge across the same gap
    # correspond to different surfaces. Prefer the first material exit.
    gradient = np.maximum(contrast,-.65*contrast)
    optical = np.clip((gradient-5)/64,0,1)
    slope = at(valid,-4)&at(valid,4)&(np.abs(at(z,-4)-at(z,4))>=9)
    step = exterior*(.35+.65*slope)
    strength = (.52*optical + .21*step + .15*exit_mask + .12*exterior)
    strength *= (.2+.8*interior)*(1.-low)
    visible = at(live,-2)&at(live,2)
    supported = (interior>=.66)&((gradient>=14)|((exterior>=.66)&(slope|exit_mask)))
    # The largest normal probe needs 13 mm inside the search window.
    usable = visible & (STEPS>=-BAND+13)&(STEPS<=BAND-12)
    return strength*usable, supported&usable


def optimize(data,half,*,evidence=None):
    """Search common angle and paired offsets, then fit a robust sub-grid pose.

    In the plane, d = (radius+t)*cos(angle) + s*sin(angle) for a sample
    at normal offset t and tangent coordinate s. Opposing sides share a
    dimension penalty. The four intercepts and one slope are coupled.
    """
    along = data[0]
    strength,supported = responses(data)
    cs,sn = np.cos(ANGLES),np.sin(ANGLES)
    radii = half[[1,0,1,0]]
    fields=[]
    # Keep arrays small and score a whole line rather than its maximum pixel.
    for i,rad in enumerate(radii):
        t = ((rad+SHIFTS[None,None,:]-sn[:,None,None]*along[i,:,None])
              /cs[:,None,None]-rad)
        idx=np.rint(t+BAND).astype(np.int32).clip(0,2*BAND)
        key=np.arange(STATIONS)[None,:,None],idx
        value=strength[i][key]
        ok=supported[i][key]
        sections=np.stack([a.mean(1) for a in np.array_split(ok,5,axis=1)])
        score=value.mean(1)+.10*ok.mean(1)+.045*(sections>.35).mean(0)
        fields.append(score)
    def pair(i,j):
        a,b=SHIFTS[:,None], SHIFTS[None,:]
        cost=.00030*(a+b)**2+.00009*(a-b)**2
        scores=fields[i][:,:,None]+fields[j][:,None,:]-cost
        ix=np.argmax(scores.reshape(len(cs),-1),axis=1)
        u,v=np.unravel_index(ix,cost.shape)
        return scores[np.arange(len(cs)),u,v],SHIFTS[u],SHIFTS[v]
    y,d0,d2=pair(0,2)
    x,d1,d3=pair(1,3)
    k=int(np.argmax(x+y-.008*np.abs(np.rad2deg(ANGLES))))
    delta=np.array([d0[k],d1[k],d2[k],d3[k]])
    # Find one response per cross section close to the winning line.
    residual=((radii[:,None,None]+STEPS)*cs[k]+along[:,:,None]*sn[k]
              -(radii+delta)[:,None,None])
    peak=np.argmax(strength-.025*residual**2,axis=2)
    key=np.arange(4)[:,None],np.arange(STATIONS)[None,:],peak
    weights=strength[key]*supported[key]
    # A sampled step often has a flat maximum (e.g. four equal samples on
    # an axis-aligned side). Its first index systematically cuts into the face.
    local=np.abs(STEPS-STEPS[peak][...,None])<=3
    top=np.maximum(strength-.80*strength[key][...,None],0)*local*supported
    mass=top.sum(2)
    t=np.divide((top*STEPS).sum(2),mass,out=STEPS[peak].astype(float),where=mass>0)
    # Robust common-angle correction. For fixed theta use each side's
    # weighted location and eliminate its intercept before solving the slope.
    angle=ANGLES[k]
    for _ in range(3):
        d=(radii[:,None]+t)*np.cos(angle)+along*np.sin(angle)-radii[:,None]
        w=weights/np.maximum(1.,abs(d-delta[:,None])/1.75)
        mass=w.sum(1)+1.e-8
        mean=(w*d).sum(1)/mass
        delta=np.where(mass>3,mean,delta)
        s=along-(w*along).sum(1)[:,None]/mass[:,None]
        if _<2:
            change=-(w*s*(d-delta[:,None])).sum()/max(1.,(w*s*s).sum())
            angle=float(np.clip(angle+change,ANGLES[k]-.006,ANGLES[k]+.006))
    if evidence is not None:
        evidence['scan_mass']=mass.tolist()
        evidence['supported_stations']=(weights>0).sum(1).tolist()
        evidence['prior_fallback']=(mass<=3.).tolist()
    measured=2*half+np.array([delta[1]+delta[3],delta[0]+delta[2]])
    # Finite prior on opposing distances. Well observed edges can depart
    # from nominal size. A weak side moves more than a well supported one.
    adjusted=delta.copy()
    for i,j in ((0,2),(1,3)):
        a,b=1/max(mass[i],1.),1/max(mass[j],1.)
        error=(delta[i]+delta[j])/(1/2.5+a+b)
        adjusted[i]-=a*error
        adjusted[j]-=b*error
    offset=.5*adjusted@OUT
    model=2*half+np.array([adjusted[1]+adjusted[3],adjusted[0]+adjusted[2]])
    return angle,offset,model,measured,(delta-adjusted)[ORDER]


def longest_run(values):
    return int(np.diff(np.flatnonzero(~np.r_[False,values,False])).max()-1)


def rim_evidence(data, *, extra=None):
    """Test the finalized edges. Count unknown stations separately from drops."""
    _,_,z,known,owned,_=data
    _,support=responses(data)
    inner=BAND-np.array([6,10,14])
    depth=known[...,inner]
    low=(depth & (z[...,inner]<-12)).sum(2)>=2
    backing=(depth & (z[...,inner]>=-12)&(z[...,inner]<=38)&owned[...,inner]).sum(2)>=2
    matches=support[...,BAND-3:BAND+4].any(2) & backing
    if extra is not None:
        # V49 may also confirm a station with a native 3D contour and a
        # parallel RGB edge. The existing interior backing remains mandatory.
        matches |= extra & backing
    strip=BAND-np.array([2,4,6,8])
    high=(known[...,strip] & (z[...,strip]>45)).sum(2)>=2
    return [dict(support=float(m.mean()),drop=float(d.mean()),
                 occlusion=longest_run(f)/STATIONS,unknown=float((v.sum(1)<2).mean()))
            for m,d,f,v in zip(matches,low,high,depth)]


def competing_edges(initial, edges, outward):
    """Check for a second supported exit between the coarse and fitted rims.

    At camera resolution a dark edge may be the start of a recessed feature
    or the end of the board. Crossing it to select a second parallel edge
    farther out requires withholding the reference, even on a plausible plane.
    """
    _,g,z,known,own,live=initial
    offsets=BAND+np.arange(-3,4)
    contrast=g[...,offsets-2]-g[...,offsets+2]
    visible=live[...,offsets-2]&live[...,offsets+2]
    j=BAND-6
    board=known[...,j]&own[...,j]&(z[...,j]>=-12)&(z[...,j]<=38)
    first=board&((contrast>=14)&visible).any(axis=2)
    for edge,shift,stations in zip(edges,outward,first):
        ratio=float(stations.mean())
        edge.update(shift_mm=float(shift),first_exit=ratio,
                    competing=bool(shift>COMPETING_SHIFT and ratio>=COMPETING_MIN))


def refine(o,coarse,gray,xyz,valid,K,audit):
    c,R,half=frame(coarse)
    args=gray,xyz,valid,K,o['mask']
    initial=profiles(c,R,half,*args)
    angle,shift,model,measured,errors=optimize(initial,half)
    co,si=np.cos(angle),np.sin(angle)
    rotation=R@np.array([[co,-si,0.],[si,co,0.],[0.,0.,1.]])
    center=c+rotation[:,:2]@shift
    edges=rim_evidence(profiles(center,rotation,model/2,*args))
    outward=OUT@((center-c)@R[:,:2]) + (co*model/2-half)[[1,0,1,0]]
    competing_edges(initial,edges,outward)
    evidence=dict(ref_min_support=REF_MIN_SUPPORT,ref_max_drop=REF_MAX_DROP,
                  competing_shift_mm=COMPETING_SHIFT,competing_min=COMPETING_MIN,
                  coarse_quad=coarse['body_corners'],center_shift_mm=float(np.linalg.norm(shift)),
                  angle_shift_deg=float(np.rad2deg(angle)),fitted_mm=model.tolist(),edges=edges,
                  max_drop=MAX_DROP,min_support=MIN_SUPPORT,max_occlusion=MAX_OCCLUSION)
    info=dict(model_mm=model.tolist(),observed_mm=measured.tolist(),nominal_mm=NOMINAL.tolist(),
              edge_offset_mm=errors.tolist(),rms_mm=float(np.sqrt(np.mean(errors**2))),
              center_shift_mm=evidence['center_shift_mm'],angle_shift_deg=evidence['angle_shift_deg'])
    if audit is not None:
        initial_guard=audit.pop('board_guard')
        audit.update(boundary=evidence,size_fit=info)
        # No stale grid measurements after a clipping failure in the new fit.
        for name in ('grid','grid_xy','owned','on','material','mixed','sections'):
            audit.pop(name,None)
    supports=np.array([x['support'] for x in edges])[ORDER]
    r=evaluate_face(o,xyz,valid,K,center,rotation,model,measured,supports,
                    coarse['score'],info,audit)
    if not r['valid_pose_6d']:
        return r
    if 'geometry_source' in coarse:
        r.update(geometry_source=coarse['geometry_source'],initial_reason=coarse['initial_reason'])
    guard=check_board(r,o['mask'],xyz,valid,K,R[:,0],True)
    if audit is not None:
        # Preserve the initial axis check, only update the final exterior counts.
        audit['board_guard']=dict(initial_guard,outside_counts=guard['outside_counts'],reason=guard['reason'])
    reason=guard['reason']
    if not reason:
        if max(x['drop'] for x in edges)>MAX_DROP:
            reason='rim_depth_mismatch'
        elif min(supports)<MIN_SUPPORT:
            reason='boundary_unconfirmed'
    if reason:
        return dict(fail(o,reason),boundary=evidence)
    withheld=None
    if max(x['occlusion'] for x in edges)>MAX_OCCLUSION:
        withheld='rim_occlusion'
    elif r['valid_grasp_reference'] and any(x['support']<REF_MIN_SUPPORT or
            x['drop']>REF_MAX_DROP or x['competing'] for x in edges):
        withheld='rim_reference_unconfirmed'
    if withheld:
        r.update(valid_grasp_reference=False,grasp_references=[],
                 grasp_reference_edge_indices=[],failure_reason=withheld)
    r['boundary']=evidence
    return r


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None):
    coarse=guarded_candidate(o,gray,xyz,valid,K,audit,screen=screen)
    if not coarse['valid_pose_6d']:
        return coarse
    return refine(o,coarse,gray,xyz,valid,K,audit)


def localize(obs,gray,xyz,valid,K,audits=None):
    return resolve_frame(obs,gray,xyz,valid,K,audits,candidate=candidate,
                         postcheck=review_projections)


def run(job, *, save_views=False, min_pair_fill=MIN_PAIR_FILL):
    from paired_input import load_frame
    from run37 import run as run_frame
    cam,path,dst=job
    prepared=load_frame(path,cam)
    status=run_frame(job,localize=localize,version=VERSION,prepared=prepared,
                     min_pair_fill=min_pair_fill)
    if save_views:
        from export37 import export
        status['points']=export(dst/'frames'/cam/path.stem,prepared=prepared)
    return status
