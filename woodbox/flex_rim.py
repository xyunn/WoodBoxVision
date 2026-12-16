"""V54. Use rigid registration for initialization, then fit a free rectangle.

Perimeter order is A, +X, B, -X. Coordinates and residuals are in mm.
A single in-plane rotation and four line intercepts determine all corners.
"""
import numpy as np

from woodbox import hybrid_rim as xyz_fit, boundary_fit as rim, template_first as tpl
from woodbox.board_template import HALF, OUT, TANGENT, closest, record
from woodbox.mask_recovery import run_with_checks, MIN_PAIR_FILL

VERSION = 54


def sloped_exits(data,noise):
    """Find a sustained plane exit on gradual depth ramps near the mask end.

    A mask can stop early or continue over the side wall. Require actual
    material farther in and a continuous series of valid depths. Never use
    a hole, the last mask pixel or the outside limit as the measurement.
    """
    _,_,z,v,own,_ = data
    k = rim.BAND + np.arange(-18,18)
    tol = max(7.,3.*noise)
    near = v & (abs(z)<=tol)
    a,b = z[...,k],z[...,k+1]
    live = near[...,k] & v[...,k+1] & (b < -tol)
    def votes(x,offsets):
        return sum(x[...,k+i].astype('u1') for i in offsets)
    live &= votes(near,(-2,-4,-6,-8))>=3
    live &= votes(near & own,(-8,-12,-16))>=2
    live &= votes(v & (z < -tol),(2,3,5,7,9))==5
    live &= votes(v & (z < -12.),(8,11,14))>=2
    live &= v[...,k-6] & v[...,k+9] & (z[...,k-6]-z[...,k+9]>=5)
    valid = live.sum(2)==1
    out = np.zeros(valid.shape)
    i,j = np.nonzero(valid)
    m = live[i,j].argmax(1)
    out[i,j] = rim.STEPS[k[m]] + (-tol-a[i,j,m])/(b[i,j,m]-a[i,j,m])
    return out,valid


def observations(data, points, side, noise, half):
    """Independent XYZ positions, without using light or the dimension penalty."""
    _, loc, good, n, steps = xyz_fit.robust_lines(data, noise, half=half)
    radii = np.abs(OUT) @ half
    surface = np.sum(points*OUT[side],axis=1) - radii[side]
    arc = np.array([np.median(surface[side==j]) for j in range(4)])
    mad = np.array([np.median(abs(surface[side==j]-arc[j])) for j in range(4)])
    scan,mass = xyz_fit.scan_offsets(data,half=half)
    used_scan = ~good & (mass>3.) & (abs(scan-arc)<=15.)
    pos = np.where(good,loc,np.where(used_scan,scan,arc))
    # Where a slow depth ramp was rejected by the sharp-step detector,
    # use a coherent line across the side, not an isolated gradient.
    t,valid = steps
    broad,found = sloped_exits(data,noise)
    for j in np.flatnonzero(n<rim.STATIONS*.6):
        ok=found[j]
        if ok.sum()<12:
            continue
        center=np.median(broad[j,ok])
        ok = ok & (abs(broad[j]-center)<=max(5.,2*noise))
        if ok.sum()<12 or sum(part.sum()>=2 for part in np.array_split(ok,5))<3:
            continue
        if good[j] and ok.sum()<=n[j]:
            continue
        pos[j] = np.median(broad[j,ok])
        good[j],used_scan[j] = True,False
        t[j,ok]=broad[j,ok]
        valid[j,ok]=True
        n[j] = np.sum(valid[j] & (abs(t[j]-pos[j])<=max(5.,2*noise)))
    return pos,good,used_scan,n,(t,valid),arc,mad,mass


def optical_peaks(data, target, strong, end):
    """Look for a coherent material exit near the measured footprint.

    Suppress shadows inside continuous material, distant dark gaps and the
    lighter return across a gap. Never treat missing depth as an exit.
    """
    _,gray,z,valid,own,live = data
    col = rim.BAND+np.arange(-20,21)
    d = rim.STEPS[col]
    inside = valid & own & (z>=-12) & (z<=38)
    back = sum(inside[...,col-j].astype('u1') for j in (5,9,13))
    low = valid & (z < -12)
    dropped = sum(low[...,col-j].astype('u1') for j in (5,9,13))
    # Use signed, locally averaged changes across a narrow normal profile.
    contrast = (gray[...,col-2]+gray[...,col-3]-gray[...,col+2]-gray[...,col+3])*.5
    gradient = np.maximum(contrast,-.7*contrast)
    diff = np.abs(d - target[...,None])
    departure = valid[...,col+6] & (np.abs(z[...,col+6])>10)
    exit_mask = own[...,col-6] & ~own[...,col+7]
    supported = departure | exit_mask | end[...,None]
    ok = (live[...,col-3] & live[...,col+3] & (back>=2) & (dropped==0)
          & (gradient>=14) & supported & (diff<=np.where(strong,6.,10.)[...,None]))
    score = np.where(ok,np.clip(gradient/64.,0.,1.)+.15*exit_mask+.1*departure-.012*diff**2,0.)
    best = score.argmax(2)
    key = np.arange(4)[:,None],np.arange(rim.STATIONS)[None,:],best
    peak = score[key]
    near = np.abs(d-d[best][...,None])<=2
    weights = near*np.maximum(0.,score-.65*peak[...,None])
    t = (weights*d).sum(2)/np.maximum(1.e-7,weights.sum(2))
    # Require neighbours along the same side. Isolated highlights cannot
    # steer the centre or scale, even at a high local contrast.
    votes = np.zeros_like(peak)
    for k in (1,2,3):
        same = (np.abs(t[:,:-k]-t[:,k:])<=3.) & (peak[:,:-k]>0) & (peak[:,k:]>0)
        votes[:,:-k]+=same
        votes[:,k:]+=same
    weight = np.clip(peak,0.,1.) * (votes>=2)
    return t,weight


def line_samples(data, points, side, noise, half=HALF):
    """Separate contour points, depth transitions and intensity observations."""
    along = data[0]
    pos,good,scan,_,(t,known),arc,mad,_ = observations(data,points,side,noise,half)
    # The sampled heights represent a physical transition along a real ray.
    reliable = known & (abs(t-pos[:,None])<=max(6.,2.*noise))
    depth_w = reliable*np.where(good[:,None],1.,.55)
    # The material contour is from the training subset only. No holdout point
    # participates in the fit or selects among image edges.
    samples = np.zeros_like(along)
    end = np.zeros_like(known)
    for j in range(4):
        p = points[side==j]
        normal = p@OUT[j]-abs(OUT[j])@half
        gap = abs(along[j,:,None]-p@TANGENT[j])
        k = gap.argmin(1)
        samples[j] = normal[k]
        end[j] = (gap.min(1)<=8.) & (abs(normal[k]-pos[j])<=10.)
    # Give a verified step priority over a ragged mask terminus.
    target = np.where(reliable,t,pos[:,None])
    optical,light = optical_peaks(data,target,reliable,end)
    optical_w = light*np.where(reliable,.28,.80)
    contour_w = end*np.where(good[:,None],.045,np.where(scan[:,None],.13,.36))
    # A whole-line depth result with actual measured support can guide
    # sparse profiles. It contributes only to the intercept, never the slope.
    center_w = np.where(good,1.,np.where(scan,6.,0.))
    cloud = (np.stack([t,samples,optical]),np.stack([depth_w,contour_w,optical_w]))
    return cloud,pos,center_w


def solve(along, samples, pos, center_w, *, rgb=True, half=HALF, optical_ratio=1., optical_share=None):
    """IRLS for four free intercepts and a shared in-plane angle.

    For normal sample t and tangent u the line equation is t + u*tan(theta)
    = intercept. Profiling out the intercepts leaves one scalar slope solve.
    No penalty pulls either span toward the nominal dimensions.
    """
    observed, weight = samples
    if not rgb:
        weight = weight.copy()
        weight[2] = 0
    shift = pos.copy()
    slope = 0.
    u = along[None,:,:]
    for _ in range(6):
        residual = observed + u*slope - shift[None,:,None]
        w = weight/(1.+(residual/3.)**2)
        anchor = center_w/(1.+((shift-pos)/3.)**2)
        # The 65 intensity samples can all come from one shadow. Cap the
        # optical weight per side against the surviving physical evidence.
        physical = w[:2].sum((0,2))+anchor
        w[2] *= np.minimum(1.,optical_ratio*physical/np.maximum(w[2].sum(1),1.e-9))[:,None]
        mass = w.sum((0,2))+anchor
        if np.any(mass<=1e-7):
            return None
        mean = (w*u).sum((0,2))/mass
        centered = u-mean[None,:,None]
        # Give reference edges more angular leverage while still using
        # the side walls. Regularize rotation, not width or length.
        beta = np.array([1.5,1.,1.5,1.])
        numerator = (w*centered*observed).sum((0,2))-anchor*mean*pos
        denominator = (w*centered**2).sum((0,2))+anchor*mean**2
        slope = -float(beta@numerator)/(float(beta@denominator)+2*80.**2)
        shift = ((w*(observed+slope*u)).sum((0,2))+anchor*pos)/mass
    if rgb and optical_share is not None:
        optical_share[:] = (w[2].sum(1)/mass).tolist()
    theta = float(np.arctan(slope))
    radii = np.abs(OUT)@half
    offset = (radii+shift)*np.cos(theta)-radii
    return theta,offset,w.sum(2)


def unpack(theta, offset, initial=HALF):
    rot = tpl.rotation(theta)
    half = initial + .5*offset[rim.ORDER].reshape(2,2).sum(1)
    translation = (.5*offset@OUT)@rot
    return rot,translation,half


def optimize(c,R,args,fit,info,audit):
    gray,xyz,valid,K,mask = args
    _,_,hold,_,train,side = fit
    noise = float(audit['noise'])
    seed = rim.profiles(c,R,HALF,None,xyz,valid,K,mask)
    T0,d0,theta0,_,_ = xyz_fit.register(seed,noise,train,side)
    prior = c + R[:,:2]@d0
    basis = R.copy()
    basis[:,:2] = R[:,:2]@T0.T
    data = rim.profiles(prior,basis,HALF,gray,xyz,valid,K,mask)
    samples,pos,anchor = line_samples(data,(train-d0)@T0.T,side,noise)
    joint = solve(data[0],samples,pos,anchor)
    control = solve(data[0],samples,pos,anchor,rgb=False)
    info.update(method='flex_rim',initial_mm=(2*HALF).tolist())
    if joint is None or control is None:
        return 'template_edge_unsupported',None
    theta,offset,masses = joint
    A,move,half = unpack(theta,offset)
    delta = offset-control[1]
    d = d0+move@T0
    T = A@T0
    rgb_change = np.linalg.norm(move-unpack(*control[:2])[1])
    info.update(rgb_correction_mm=float(rgb_change),rgb_correction_deg=float(np.degrees(theta-control[0])),
                rgb_edge_delta_mm=delta.tolist(),rgb_fit_stations=(samples[1][2]>0).sum(1).tolist(),
                fit_weights=masses.tolist(),fitted_mm=(2*half).tolist())
    return verify(c,R,args,fit,info,audit,T,d,half,HALF,seed,theta+theta0,offset,delta)


def verify(c,R,args,fit,info,audit,T,d,half,start_half,seed,angle,offset,delta,*,raw_ok=None):
    """Re-measure the final rectangle, without fitting on withheld points."""
    gray,xyz,valid,K,mask = args
    _,_,hold,_,train,side = fit
    noise = float(audit['noise'])
    C = c+R[:,:2]@d
    B = R.copy()
    B[:,:2] = R[:,:2]@T.T
    # An image line must not override a well-established geometric location.
    if not all([record(info,'RGB 引起的最大边线位移',max(abs(delta)),'≤',6.,'mm',7),
                record(info,'四边拟合转角',abs(np.degrees(angle)),'≤',3.,'°',7),
                record(info,'拟合长宽比',half[1]/half[0],'≥',1.06,'',7)]):
        return 'flex_edge_conflict',None
    if start_half is None:
        # V56: evaluate the designated edge, never switch sides at a corner.
        held_side = fit[3]
        distance = abs(((hold-d)@T.T * OUT[held_side]).sum(1)-abs(OUT[held_side])@half)
    else:
        _,distance,_ = closest(hold,T,d,half)
    median,p90 = np.percentile(distance,[50.,90.])
    # Reproject the fitted sides and repeat the XYZ measurement there.
    # Never reuse an initial offset as a final observation.
    local = (train-d)@T.T
    optical = rim.profiles(C,B,half,gray,xyz,valid,K,mask)
    pure = (optical[0],np.zeros_like(optical[1]),*optical[2:])
    off,good,scan,n,(t,live),arc,mad,mass = observations(pure,local,side,noise,half)
    observed = off[rim.ORDER]
    measured = 2*half+observed.reshape(2,2).sum(1)
    transition = live & (abs(t)<=5.)
    if raw_ok is not None:
        info['native_confirmed'] = raw_ok.sum(1).tolist()
        transition |= raw_ok
    plain = tpl.rim_support(pure,local,side,transitions=transition,half=half)
    edges = xyz_fit.masked_support(pure,optical,local,side,plain,transition,half=half)
    if start_half is None:
        # Per-side movement from observed section ends, independent of where
        # the plane coordinate origin was placed.
        outward = -arc
        motion = np.linalg.norm(.5*outward@OUT)
        initial = seed
    else:
        outward = OUT@(d@T.T) + abs(OUT)@(half-start_half)
        motion = np.linalg.norm(d)
        initial = rim.profiles(c,R,start_half,gray,xyz,valid,K,mask) if np.any(outward>rim.COMPETING_SHIFT) else seed
    rim.competing_edges(initial,edges,outward)
    for j,e in enumerate(edges):
        e.update(rgb_fit_stations=info['rgb_fit_stations'][j],
                 rgb_motion_mm=float(delta[j]),fit_shift_mm=float(offset[j]))
    info.update(edge_shift_mm=float(motion),edge_angle_deg=float(np.degrees(angle)),
                edge_error_mm=float(median),edge_p90_mm=float(p90),observed_mm=measured.tolist(),
                xyz_span_mm=(2*half+arc[rim.ORDER].reshape(2,2).sum(1)).tolist(),
                supported_stations=n.tolist(),rim_mad_mm=mad.tolist(),scan_mass=mass.tolist(),
                span_source=['depth_step' if g else 'depth_scan' if s else 'surface_end'
                             for g,s in zip(good,scan)])
    score = float(np.mean([e['support'] for e in edges])+.25*min(e['xyz_support'] for e in edges)
                  -.65*max(e['drop'] for e in edges)-.003*motion)
    why,result=tpl.validate_fit(C,B,K,info,audit,edges,measured,observed,score,half=half)
    if why:
        return why,None
    uncertain = ~(good|scan) & (mad>6.)
    if uncertain.any():
        info['ambiguous_surface_edges']=np.flatnonzero(uncertain).tolist()
        return 'surface_end_uncertain',None
    return None,result


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None):
    row = tpl.candidate(o,gray,xyz,valid,K,audit,screen=screen,optimizer=optimize,refine_size=True)
    return check_size(row,'flex_rim')


def check_size(row,source):
    if row['valid_pose_6d']:
        row['geometry_source']=source
        model=np.asarray(row['model_width_length_mm'])
        if np.any(np.abs(model-2*HALF)>.05*(2*HALF)):
            row['size_consistent']=False
            if row['valid_grasp_reference']:
                row.update(valid_grasp_reference=False,grasp_references=[],grasp_reference_edge_indices=[],
                           failure_reason='flex_size_unconfirmed')
    return row


def localize(obs,gray,xyz,valid,K,audits=None):
    return tpl.resolve(obs,gray,xyz,valid,K,audits,candidate=candidate,postcheck=tpl.review_projections)


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=tpl.check_results,locator=localize)
