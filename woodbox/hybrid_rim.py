"""V53. A fixed-size XYZ fit with separate, one-way optical verification.

All lengths are millimetres in the fitted plane. No image contrast enters
the transform or the training/holdout split. Edges follow the perimeter,
0 and 2 are the two 340 mm reference edges.
"""
import numpy as np
from woodbox import boundary_fit as rim
from woodbox import template_first as tpl
from woodbox.board_template import HALF, OUT, TANGENT, distances
from woodbox.mask_recovery import MIN_PAIR_FILL, run_with_checks

VERSION = 53
RADII = np.abs(OUT) @ HALF


def departures(data, noise):
    """Locate supported transitions from face material to another depth.

    Work outwards. Both sides of the transition must have measured depth.
    A missing return or an isolated outlier cannot end a material run.
    Positive steps must also leave the instance or rise above face structure.
    """
    _, _, z, valid, own, _ = data
    gate = np.clip(3.0 * noise, 5., 9.)
    j = rim.BAND + np.arange(-22, 22)
    near = valid & (np.abs(z) <= gate)
    inside = sum((near[..., j-k] & own[..., j-k]).astype('u1') for k in (4, 7, 11))
    off = np.where(valid, z, 0.)
    a, b = off[..., j], off[..., j+1]
    step = near[..., j] & valid[..., j+1] & (np.abs(b)>gate) & (inside>=2)
    step &= near[..., j-2]
    sign = np.sign(b)
    beyond = sum((off[..., j+k]*sign > 10.).astype('u1') for k in (3, 5, 7))
    step &= (beyond>=2) & ((sign<0) | ~own[..., j+6] | (off[..., j+5]>38))
    # Only one physical break within the local search band. Do not choose
    # a second rim beyond a recess or the far side of an intervening part.
    single = step.sum(-1)==1
    e,s = np.nonzero(single)
    k = step[e,s].argmax(-1)
    first, last = a[e,s,k], b[e,s,k]
    t = np.zeros(single.shape)
    t[e,s] = rim.STEPS[j[k]] + (np.sign(last)*gate-first)/(last-first)
    # A gradual stereo falloff may cross the plane tolerance several
    # samples before the first sharp jump. Require a continuous descent
    # backed by a plateau and a sustained lower surface, not a depth hole.
    tol = max(7.,3.*noise)  # same inlier band as the surface extraction
    start = np.abs(a)<=tol
    ramp = valid[...,j] & valid[...,j+1] & start & (b < -tol)
    def count_if(test, offsets):
        return sum(test[..., j+k].astype('u1') for k in offsets)
    plateau = valid & (abs(z)<=tol) & own
    ramp &= count_if(plateau, (-11,-8,-5,-3))>=3
    ramp &= count_if(valid & (z < -tol), (2,4,6,8,10))>=4
    ramp &= count_if(valid & (z < -12.), (7,9,11,13))>=2
    ramp &= valid[...,j+6] & valid[...,j-6] & (off[...,j-6]-off[...,j+6]>=5.)
    r,s = np.nonzero(~single & (ramp.sum(-1)==1))
    k = ramp[r,s].argmax(-1)
    t[r,s] = rim.STEPS[j[k]] + (-tol-a[r,s,k])/(b[r,s,k]-a[r,s,k])
    single[r,s] = True
    return t,single


def robust_lines(data, noise, *, half=HALF):
    """Fit a common in-plane angle with a free intercept per measured side.

    The four intercepts have no size prior. Robustly centre each side
    before pooling its slope. Prefer the two reference sides for rotation.
    """
    x = data[0]
    t, live = departures(data,noise)
    intercept = np.zeros(4)
    for j in range(4):
        if live[j].any():
            intercept[j] = np.median(t[j,live[j]])
    slope = 0.
    scale = max(2.5,1.5*noise)
    for _ in range(4):
        err = (t + slope*x - intercept[:,None])/scale
        w = live / (1.+err*err)
        # Strongly clustered evidence in a corner cannot rotate the box.
        total = np.maximum(w.sum(1),1.e-9)
        u = x - ((w*x).sum(1)/total)[:,None]
        spread = (w*u*u).sum(1)
        use = (total>=10) & (spread>=total*35.**2)
        weights = w * (use*[2.,1.,2.,1.])[:,None]
        slope = -np.sum(weights*u*t)/(np.sum(weights*u*u)+2.*80.**2)
        slope = np.clip(slope,-.05,.05)
        intercept = np.sum(w*(t+slope*x),axis=1)/total
    consistent = live & (np.abs(t+slope*x-intercept[:,None])<=2.*scale)
    sectors = np.array([seg.sum(1)>=2 for seg in np.array_split(consistent,5,axis=1)]).sum(0)
    count = consistent.sum(1)
    good = (count>=12) & (sectors>=3)
    # No common angle inferred from a tiny visible fragment.
    angle = float(np.arctan(slope)) if good.any() else 0.
    radii = np.abs(OUT) @ half
    residual = (radii[:,None]+t)*np.cos(angle) + x*np.sin(angle) - radii[:,None]
    locations = np.zeros(4)
    for j in np.flatnonzero(good):
        locations[j] = np.median(residual[j,consistent[j]])
    return angle, locations, good, count, (t,live)


def scan_offsets(data, *, half=HALF):
    """Free offsets in perimeter order from local depth scans (no gray)."""
    info = {}
    _,shift,model,_,residual = rim.optimize(data,half,evidence=info)
    delta = residual + np.repeat((model-2*half)/2.,2)
    delta += np.repeat(shift,2)*np.array([-1.,1.,-1.,1.])
    return delta[np.argsort(rim.ORDER)],np.array(info['scan_mass'])


def register(initial, noise, p, side):
    """Centre the plate using opposing XYZ boundaries, with no RGB votes.

    For a sparse transition, use the whole scan only when there is real
    depth weight. An unsupported intercept never counts as a measurement.
    """
    theta, loc, good, count, _ = robust_lines(initial,noise)
    A = tpl.rotation(theta)
    arc = np.array([np.median(p[side==j]@A.T@OUT[j]) for j in range(4)])-RADII
    if not good.all():
        line, mass = scan_offsets(initial)
        use = (mass>3.) & (abs(line-arc)<=15.)
        fallback = np.where(use, line, arc)
        loc = np.where(good,loc,fallback)
    movement = .5 * loc @ OUT
    return A,movement @ A,theta,good,count


def measured_support(data, optical, points, side, delta, steps):
    """A verified transition need not coincide with the nominal model rim.

    A second test follows the observed line, limited by the 8 mm material
    probe. It cannot move a reference or replace the backing at that point.
    """
    t,live = steps
    transition = live & (abs(t)<=5.)
    plain = tpl.rim_support(data,points,side,transitions=transition)
    edges = masked_support(data,optical,points,side,plain,transition)
    shift = np.rint(delta).astype(int)
    weak = np.array([e['support']<rim.REF_MIN_SUPPORT for e in edges])
    retry = weak & (abs(delta)<=8.) & (abs(shift)>=1)
    if not retry.any():
        return edges,plain
    ix = (np.arange(len(rim.STEPS))+shift[:,None])[:,None].clip(0,len(rim.STEPS)-1)
    def sample(seq):
        return (seq[0],)+tuple(np.take_along_axis(x,ix,axis=2) for x in seq[1:])
    at = sample(data)
    q = points - OUT[side]*shift[side,None]
    close = live & (abs(t-shift[:,None])<=4.)
    physical = tpl.rim_support(at,q,side,transitions=close)
    checked = masked_support(at,sample(optical),q,side,physical,close)
    for j in np.flatnonzero(retry):
        new = checked[j]
        if new['support']>edges[j]['support']:
            ref = edges[j]
            ref['nominal_support'] = ref['support']
            ref['verification_offset_mm'] = int(shift[j])
            for key in ('support','xyz_support','rgb_added','rgb_stations'):
                ref[key] = new[key]
    return edges,plain


def masked_support(data, optical, points, side, plain, transition, *, half=HALF):
    """Only use optical evidence near a material terminus or a mask boundary.

    A station must still pass the original interior XYZ, ownership, high
    foreground and low-depth tests. Gate entire transects, never zero part
    of a transect (which would introduce a spurious luminance step).
    """
    along, _, z, valid, own, live = data
    weak = np.array([e['support']<rim.REF_MIN_SUPPORT for e in plain])
    outer = rim.BAND+np.arange(3,16,3)
    end = (~own[...,outer] & live[...,outer]).sum(2)>=2
    for j in np.flatnonzero(weak):
        run = points[(side==j) & (abs(points@OUT[j]-np.abs(OUT[j])@half)<=10.)]@TANGENT[j]
        end[j] |= (abs(along[j,:,None]-run)<=7.).any(1)
    allowed = weak[:,None] & end
    gray = np.where(allowed[...,None],optical[1],0.)
    data_rgb = (along,gray,z,valid,own,live)
    edges = tpl.rim_support(data_rgb,points,side,transitions=transition,half=half) if allowed.any() else [dict(e) for e in plain]
    for j,e in enumerate(edges):
        e.update(xyz_support=plain[j]['support'],
                 rgb_added=e['support']-plain[j]['support'],
                 rgb_stations=int(allowed[j].sum()))
    return edges


def optimize(c, R, args, fit, info, audit):
    gray,xyz,v,K,mask = args
    _,_,holdout,_,p,side = fit
    noise = float(audit['noise'])
    initial = rim.profiles(c,R,HALF,None,xyz,v,K,mask)
    A,d,theta,used,count = register(initial,noise,p,side)
    C = c + R[:,:2]@d
    B = R.copy()
    B[:,:2] = R[:,:2]@A.T
    points = (p-d)@A.T
    # From this point the transform is fixed. There is no RGB-driven
    # trial, pose selection, translation, angle or alternative box size.
    data = rim.profiles(C,B,HALF,None,xyz,v,K,mask)

    # Make a second measurement at the final pose. No size-regularized
    # intercepts may enter the observed span or reference checks.
    _,loc,good,n,steps = robust_lines(data,noise)
    surface = np.sum(points*OUT[side],axis=1) - RADII[side]
    arc = np.array([np.median(surface[side==j]) for j in range(4)])
    spread = np.array([np.median(abs(surface[side==j]-arc[j])) for j in range(4)])
    line,mass = scan_offsets(data)
    from_scan = ~good & (mass>3.) & (abs(line-arc)<=15.)
    delta = np.where(good,loc,np.where(from_scan,line,arc))
    optical = rim.profiles(C,B,HALF,gray,xyz,v,K,mask)
    edges,plain = measured_support(data,optical,points,side,delta,steps)
    offset = OUT@d
    if np.any(offset>rim.COMPETING_SHIFT):
        rim.competing_edges(rim.profiles(c,R,HALF,gray,xyz,v,K,mask),edges,offset)
    else:
        rim.competing_edges(initial,edges,offset)
    observed = delta[rim.ORDER]
    measured = 2*HALF + observed.reshape(2,2).sum(1)
    low = data[3][...,rim.BAND-8] & (data[2][...,rim.BAND-8]<-15.)
    risk = max(rim.longest_run(a) for a in low)/rim.STATIONS
    quality = np.array([e['support'] for e in plain])
    score = float(quality.mean()+.25*quality.min()-.65*risk-.65*max(e['drop'] for e in plain)
                  -.003*np.linalg.norm(d))
    median,p90 = distances(holdout,d,A)
    info.update(method='xyz_rigid_weak_rgb',edge_shift_mm=float(np.linalg.norm(d)),
                edge_angle_deg=float(np.degrees(theta)),edge_error_mm=float(median),edge_p90_mm=float(p90),
                observed_mm=measured.tolist(),xyz_span_mm=(2*HALF+arc[rim.ORDER].reshape(2,2).sum(1)).tolist(),
                seed_transitions=count.tolist(),seed_used=used.tolist(),
                supported_stations=n.tolist(),rim_mad_mm=spread.tolist(),
                scan_mass=mass.tolist(),
                span_source=['depth_step' if step else 'depth_scan' if scan else 'surface_end'
                             for step,scan in zip(good,from_scan)],
                rgb_correction_mm=0., rgb_correction_deg=0.)
    check,result = tpl.validate_fit(C,B,K,info,audit,edges,measured,observed,score)
    if check:
        return check,None
    # Reject a diffuse or poorly observed endpoint instead of trusting
    # the nominal rectangle to supply the missing edge.
    uncertain = ~(good|from_scan) & (spread>6.)
    if uncertain.any():
        info['ambiguous_surface_edges'] = np.flatnonzero(uncertain).tolist()
        return 'surface_end_uncertain',None
    return None,result


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None):
    row=tpl.candidate(o,gray,xyz,valid,K,audit,screen=screen,optimizer=optimize)
    if row['valid_pose_6d']:
        row['geometry_source']='xyz_rigid_weak_rgb'
    return row


def localize(obs,gray,xyz,valid,K,audits=None):
    return tpl.resolve(obs,gray,xyz,valid,K,audits,candidate=candidate,postcheck=tpl.review_projections)


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=tpl.check_results,locator=localize)
