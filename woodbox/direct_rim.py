"""Direct four-rim estimation on the measured plane, no sized template.

A, +X, B, -X are the perimeter order. Positions and local offsets are mm.
The object specification is evaluated after the free fit, never for locating
edges, assigning points to a template, or filling a missing measurement.
"""
from functools import partial
from pathlib import Path

import numpy as np

from metric37 import project, raw_map, _fit_projection
from woodbox import board_template as plane, boundary_fit as rim
from woodbox import flex_rim as lines, template_first as faces
from woodbox.board_template import OUT, TANGENT, record, rectangle
from woodbox.mask_recovery import run_with_checks, MIN_PAIR_FILL

VERSION = 55


def axes(points, center, normal):
    """Trim sparse tails and minimize only the observed footprint area."""
    u = np.cross(normal, [0., 1., 0.])
    if np.linalg.norm(u) < 1.e-6:
        u = np.cross(normal, [1., 0., 0.])
    u /= np.linalg.norm(u)
    basis = np.stack((u, np.cross(normal, u)), axis=1)
    points2 = (points - center) @ basis
    thin = points2[::max(1, len(points2)//2400)]
    def search(theta):
        v = np.array([np.cos(theta),np.sin(theta)])
        projected = thin @ np.concatenate((v, np.stack((-v[1],v[0]))), axis=1)
        lo,hi = np.percentile(projected,[.6,99.4],axis=0)
        sizes = (hi-lo).reshape(2,-1)
        k = sizes.prod(axis=0).argmin()
        return theta[k] + (np.pi/2 if sizes[0,k]>sizes[1,k] else 0.)
    theta = search(np.deg2rad(np.arange(0.,90.,3.)))
    theta = search(theta + np.deg2rad(np.arange(-3.,3.01,.25)))
    X = basis @ [np.cos(theta),np.sin(theta)]
    if X[np.argmax(abs(X))]<0:
        X = -X
    R = np.stack((X,np.cross(normal,X),normal),axis=1)
    xy = (points-center)@R[:,:2]
    lo,hi = np.percentile(xy,[.6,99.4],axis=0)
    mid = (lo+hi)*.5
    return center+R[:,:2]@mid, R, (hi-lo)*.5, xy-mid


def rim_lines(pts, side, half, noise):
    """Estimate four signed line intercepts and one angle from measured ends.

    Reject isolated excursions with a Cauchy weight. Centre each regression
    independently so that shortening one side cannot tilt the other sides.
    """
    u = (pts*TANGENT[side]).sum(1)
    z = (pts*OUT[side]).sum(1)
    intercept = np.array([np.median(z[side==i]) for i in range(4)])
    scale = max(3., 2.*noise)
    slope = 0.
    def total(x):
        return np.bincount(side,weights=x,minlength=4)
    for _ in range(6):
        w = 1./(1.+((z + slope*u - intercept[side])/scale)**2)
        denom = total(w)
        u0 = u-(total(w*u)/denom)[side]
        slope = -np.dot(w*u0,z)/max(np.dot(w*u0,u0),1.)
        intercept = total(w*(z+slope*u))/denom
    theta = np.arctan(slope)
    offset = np.cos(theta)*intercept - abs(OUT)@half
    return lines.unpack(theta,offset,half)


def footprint(mask,xyz,valid,K,audit,*,refine_size=True):
    found = plane.fit_plane(mask,xyz,valid,audit)
    if found is None:
        return 'insufficient_plane',None
    center,normal,noise,points = found
    facing = float(-center@normal/np.linalg.norm(center))
    audit['facing'] = facing
    # Keep the diagnostics key for saved measurement readers.
    info = audit['template_fit'] = dict(checks=[],method='direct_rim',material_points=len(points))
    if not all([record(info,'平面噪声',noise,'≤',4.,'mm'),record(info,'正视程度',facing,'≥',.48)]):
        return 'unreliable_plane',None
    c,R,half,xy = axes(points,center,normal)
    info.update(seed_span_mm=(2*half).tolist(),seed_quad=rectangle(c,R,K,half))
    audit.update(seed_size=info['seed_span_mm'],spread=info['seed_span_mm'],initial=info['seed_quad'])
    # Twelve stations plus corner clearance are needed for the split below.
    if not all([record(info,'板面短向跨度',min(half)*2,'≥',144.,'mm'),
                record(info,'板面长向跨度',max(half)*2,'≤',max(np.linalg.norm(c)*6.,2.e4),'mm')]):
        return 'template_cloud_insufficient',None
    p,side,idx = plane.observed_rim(xy,half)
    held = idx%3==1
    train = ~held
    pixels = project(c+p@R[:,:2].T,K).round(2)
    audit.update(contour_points=pixels[train].tolist(),contour_holdout=pixels[held].tolist())
    info.update(fit_count=int(train.sum()),holdout_count=int(held.sum()))
    if not all([record(info,'每边最少拟合点',np.bincount(side[train],minlength=4).min(),'≥',8),
                record(info,'每边最少复核点',np.bincount(side[held],minlength=4).min(),'≥',4)]):
        return 'template_cloud_insufficient',None
    A,d,measured = rim_lines(p[train],side[train],half,noise)
    if not record(info,'初拟合短边',2*min(measured),'≥',48.,'mm'):
        return 'template_cloud_insufficient',None
    C = c+R[:,:2]@d
    B = R.copy()
    B[:,:2] = R[:,:2]@A.T
    local = (p-d)@A.T
    # Distances to the assigned physical edge, with no nearest-template step.
    errors = abs((local[held]*OUT[side[held]]).sum(1)-(abs(OUT)@measured)[side[held]])
    info.update(initial_mm=(2*measured).tolist(),cloud_quad=rectangle(C,B,K,measured),
                cloud_error_mm=float(np.median(errors)),cloud_p90_mm=float(np.percentile(errors,90)))
    return None,(C,B,local[held],side[held],local[train],side[train])


def raw_edges(native,C,B,half,noise,*,stations=83,extent=.91):
    """Read sustained departures in a narrow strip of the original PLY.

    Do not upsample or interpolate across missing depth. A transition needs
    an in-plane plateau and measured continuation on the other surface.
    """
    xyz,K = native[:2]
    steps = np.arange(-20.,21.,1.)
    u = (abs(TANGENT)@half)[:,None]*np.linspace(-extent,extent,stations)
    out = OUT@B[:,:2].T
    origins = C + (abs(OUT)@half)[:,None]*out
    base = origins[:,None]+u[...,None]*(TANGENT@B[:,:2].T)[:,None]
    rays = base[:,:,None]+steps[None,None,:,None]*out[:,None,None]
    x,y = np.moveaxis(np.rint(project(rays,K)).astype(int),-1,0)
    h,w = xyz.shape[:2]
    samples = xyz[y.clip(0,h-1),x.clip(0,w-1)].astype(float)*1000.
    valid = (x>=0)&(y>=0)&(x<w)&(y<h)&np.isfinite(samples).all(3)&(samples[...,2]>0)
    z = (samples-C)@B[:,2]
    gate = max(7.,2.5*noise)
    near = valid & (abs(z)<=gate)
    k = np.arange(7,len(steps)-8)
    a,b = z[...,k],z[...,k+1]
    change = near[...,k] & valid[...,k+1] & (abs(b)>gate)
    inside = sum(near[...,k-j].astype('u1') for j in (1,2,4,5,7))
    outer = sum((valid[...,k+j] & (z[...,k+j]*np.sign(b)>gate)).astype('u1') for j in (2,3,4,6,8))
    change &= (inside>=4)&(outer>=4)&valid[...,k+2]&valid[...,k-1]
    reliable = change.sum(2)==1
    i,j = np.nonzero(reliable)
    a = k[change[i,j].argmax(1)]
    f = abs(z[i,j,a])
    t = np.zeros_like(u)
    t[i,j] = steps[a]+(gate-f)/(abs(z[i,j,a+1])-f)
    return u,t,reliable,(x,y,z,valid,steps)


def optical_native(raw,profile):
    """Concentrate on the first sharp colour exit, with material underneath.

    Work at native resolution only in the vicinity of an already observed
    border. A shadow or highlight alone never adds a new line.
    """
    x,y,z,ok,steps = profile
    h,w = raw.shape[:2]
    rgb = raw[y.clip(0,h-1),x.clip(0,w-1)]
    gray = rgb.astype(float) @ np.array([.299,.587,.114])
    k = np.flatnonzero(abs(steps)<=6.)
    near = ok & (z>=-10.) & (z<=36.)
    back = sum(near[...,k-n].astype('u1') for n in (3,5,8))
    g = (gray[...,k-2]+gray[...,k-1]-gray[...,k+1]-gray[...,k+2])*.5
    strength = np.maximum(g,-.70*g)
    contrast = np.clip((strength-12.)/65.,0.,1.)
    score = contrast*(back==3)*ok[...,k-1]*ok[...,k+1] / (1.+(steps[k]/4.)**2)
    peak = score.max(2)
    width = np.abs(steps[k]-steps[k[score.argmax(2)]][...,None])
    wgt = np.maximum(score-.55*peak[...,None],0)*(width<=2.)
    pos = (wgt*steps[k]).sum(2) / np.maximum(wgt.sum(2),1.e-8)
    keep = np.zeros_like(peak)
    for i in range(4):
        valid = peak[i]>.13
        if valid.sum()<14:
            continue
        center = np.median(pos[i,valid])
        same = valid & (abs(pos[i]-center)<2.5)
        if sum(s.sum()>=2 for s in np.array_split(same,5))>=3:
            keep[i,same] = peak[i,same]
    return pos,keep


def supported_exits(t,live,noise):
    """Keep measured departures distributed across several sectors on each side."""
    strength = np.zeros_like(t)
    for j in range(4):
        if live[j].sum()<14:
            continue
        m = np.median(t[j,live[j]])
        ok = live[j] & (abs(t[j]-m)<=max(4.,noise*2.))
        if ok.sum()<14 or sum(block.sum()>=2 for block in np.array_split(ok,5))<3:
            continue
        if abs(np.median(t[j,ok]))>8.:
            continue
        strength[j,ok] = 1.
    return strength


def polish(native,C,B,half,noise,*,rgb=True,sectional=False):
    """Require several sectors on a side, downweight competing surfaces."""
    u,t,live,profile = raw_edges(native,C,B,half,noise)
    strength = supported_exits(t,live,noise)
    count = (strength>0).sum(1)
    zeros = np.zeros_like(t)
    light,w = (optical_native(native[2],profile) if rgb and len(native)>2 else (zeros,zeros))
    # Prevent the recheck from switching to the far side of a seam; a new
    # colour cue must be backed by spatially distributed native transitions.
    w = w*(count[:,None]>0)
    # Favor the first physical break in a distributed, consistent plateau.
    # A depth discontinuity far from the inlier contour may be a neighbour.
    strength /= 1.+(t/8.)**2
    # A robust anchor at the joint fit restrains a second surface or an
    # ambiguous discontinuity, especially on sides with scattered samples.
    weights = np.where(count>=36,8.,13.)
    if sectional:
        # V56: where the native break is distributed over most of a side,
        # put more weight on the measured transition than the working grid.
        # On a broad edge keep the first exit, never snap to a distant shadow.
        strong = count>=36
        weights = np.where(strong,6.,13.)
        w *= np.where(strong[:,None],.48,.24)
        w *= np.where((strength>0)&(abs(light-t)>4.),.25,1.)
    else:
        w *= .24
    samples = np.stack((t,zeros,light)),np.stack((strength,zeros,w))
    theta,offset,_ = lines.solve(u,samples,np.zeros(4),weights,half=half)
    return theta,offset,count


def native_support(native,C,B,half,noise):
    """Test native XYZ evidence at the same positions as the support check."""
    u,t,live,profile = raw_edges(native,C,B,half,noise,stations=rim.STATIONS,extent=.88)
    return live & (abs(t)<=4.)


def optimize(c,R,args,fit,info,audit,*,native=None):
    gray,xyz,valid,K,mask = args
    *_,train,side = fit
    noise = float(audit['noise'])
    start = np.array(info['initial_mm'])*.5
    data = rim.profiles(c,R,start,gray,xyz,valid,K,mask)
    cloud,pos,w = lines.line_samples(data,train,side,noise,start)
    joint = lines.solve(data[0],cloud,pos,w,half=start)
    control = lines.solve(data[0],cloud,pos,w,rgb=False,half=start)
    if joint is None or control is None:
        return 'template_edge_unsupported',None
    theta,offset,masses = joint
    T,d,half = lines.unpack(theta,offset,start)
    delta = offset-control[1]
    motion = np.linalg.norm(d-lines.unpack(*control[:2],start)[1])
    info.update(rgb_correction_mm=float(motion),rgb_correction_deg=float(np.degrees(theta-control[0])),
                rgb_edge_delta_mm=delta.tolist(),rgb_fit_stations=(cloud[1][2]>0).sum(1).tolist(),
                fit_weights=masses.tolist(),joint_mm=(2*half).tolist())
    if native is not None:
        C,B = c+R[:,:2]@d,R.copy()
        B[:,:2] = R[:,:2]@T.T
        turn,shift,n = polish(native,C,B,half,noise)
        A,move,half = lines.unpack(turn,shift,half)
        d = d+move@T
        T = A@T
        theta += turn
        offset = OUT@(d@T.T)+abs(OUT)@(half-start)
        # Repeat at the geometry-only location to include the optical change
        # of the second pass in the per-edge disagreement bound.
        T0,d0,h0 = lines.unpack(*control[:2],start)
        B0 = R.copy()
        B0[:,:2] = R[:,:2]@T0.T
        turn0,shift0,_ = polish(native,c+R[:,:2]@d0,B0,h0,noise,rgb=False)
        A0,move0,h0 = lines.unpack(turn0,shift0,h0)
        d0 = d0+move0@T0
        delta = offset - (OUT@(d0@(A0@T0).T)+abs(OUT)@(h0-start))
        info.update(rgb_correction_mm=float(np.linalg.norm(d-d0)),
                    rgb_correction_deg=float(np.degrees(theta-control[0]-turn0)),
                    rgb_edge_delta_mm=delta.tolist(),
                    native_stations=n.tolist(),native_shift_mm=shift.tolist(),
                    native_angle_deg=float(np.degrees(turn)))
    info['fitted_mm'] = (2*half).tolist()
    B = R.copy()
    B[:,:2] = R[:,:2]@T.T
    C = c+R[:,:2]@d
    info['fitted_quad'] = rectangle(C,B,K,half)
    # Specification check after optimization. It cannot move any edge.
    allowed = [record(info,name+'下限',v,'≥',lo,'mm',7) & record(info,name+'上限',v,'≤',hi,'mm',7)
               for name,v,lo,hi in zip(('拟合宽度','拟合长度'),2*half,2*plane.HALF*.80,2*plane.HALF*1.15)]
    if not all(allowed):
        return 'mask_size_or_truncation',None
    raw_ok = native_support(native,C,B,half,noise) if native is not None else None
    return lines.verify(c,R,args,fit,info,audit,T,d,half,start,data,theta,offset,delta,raw_ok=raw_ok)


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None,native=None):
    row = faces.candidate(o,gray,xyz,valid,K,audit,screen=screen,matcher=footprint,
                          optimizer=partial(optimize,native=native),refine_size=True)
    return lines.check_size(row,'direct_rim')


def localize(obs,gray,xyz,valid,K,audits=None,*,native=None):
    return faces.resolve(obs,gray,xyz,valid,K,audits,candidate=partial(candidate,native=native),
                         postcheck=faces.review_projections)


def native_input(reg):
    vertices = raw_map(Path(reg['source_ply']),reg['source_shape'])
    raw = vertices['xyz']
    step = max(1,min(raw.shape[:2])//72)
    sample = raw[::step,::step]
    valid = np.isfinite(sample).all(2)&(sample[...,2]>0)
    projection,diagnostics = _fit_projection(sample,valid)
    # The fit reports errors in the sampled lattice, but native rim scans
    # use source pixels. Validate the residual in that same coordinate system.
    p95_native = diagnostics.get('p95_px', float('inf')) * step
    if projection is None or not np.isfinite(p95_native) or p95_native >= 1.:
        raise ValueError(f'原始点云投影复核失败（P95={p95_native:.2f} 原图像素）')
    return raw,projection*step,vertices['rgb']


def frame_locator(reg):
    return partial(localize,native=native_input(reg))


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=faces.check_results,locator_factory=frame_locator)
