"""V58. Select coherent image edges, then test them against the measured board.

The height-only control, plane estimator, material limits, occlusion and contact
checks are shared with V57. No observation is extrapolated across a depth hole.
"""
from functools import partial
import numpy as np

from woodbox import dense_plane, section_rim as section, direct_rim, flex_rim
from woodbox.mask_recovery import MIN_PAIR_FILL, run_with_checks

VERSION = 58
RGB_MIN = 12.
WINDOW = (6.,6.)
OPTICAL_RATIO = 7./3.
NATIVE_WINDOW = 5.5


def image_peaks(g,steps,col):
    """Find signed contrast maxima and interpolate only their image positions."""
    gray = np.asarray(g,dtype=float)
    sharp = gray[...,col-1]-gray[...,col+1]
    mid = gray[...,col-2]-gray[...,col+2]
    wide = gray[...,col-3]-gray[...,col+3]
    contrast = .35*sharp+.45*mid+.20*wide
    height = np.maximum(contrast,-.85*contrast)
    left,center,right = height[...,:-2],height[...,1:-1],height[...,2:]
    local = (center>=RGB_MIN)&(center>left)&(center>=right)
    # Linear interpolation of a signed response would place every peak at a
    # grid node. Interpolate the local maximum of the three-point parabola.
    delta = np.divide(.5*(right-left),2*center-left-right,
                      out=np.zeros_like(center),where=local)
    position = steps[col[1:-1]]+np.clip(delta,-.5,.5)
    return position,center,local


def distributed(positions,weight,minimum,*,straight=False):
    """Do not let one scratch or a corner choose the line on an entire side."""
    for j,side in enumerate(weight):
        valid = side>0
        if straight and valid.sum()>=minimum:
            # Native refinement sees residuals to an already oriented side.
            side[abs(positions[j]-np.median(positions[j,valid]))>2.5] = 0.
            valid = side>0
        if valid.sum()<minimum or sum(x.sum()>=2 for x in np.array_split(valid,5))<3:
            side[:] = 0.


def contiguous(valid,k,steps,target):
    """Check all pixels from each candidate to its independent range landmark."""
    index = np.clip(np.rint(target-steps[0]).astype(int),0,len(steps)-1)[...,None]
    holes = np.cumsum(~valid,axis=2,dtype=np.int32)
    before = np.take_along_axis(holes,index,axis=2)
    return (valid[...,k] & np.take_along_axis(valid,index,axis=2)
            & (holes[...,k]==before))


def crossings(data,radius,train,noise):
    _,gray,h,valid,own,live = data
    col = section.rim.BAND+np.arange(-22,23)
    p,contrast,peak = image_peaks(gray,section.rim.STEPS,col)
    k = col[1:-1]
    peak &= train[...,None] & live[...,k-3] & live[...,k+3]
    candidates = peak.any(2).sum(1)
    # Keep the independent physical signal unchanged, including all ray masks.
    depth,dw,n_depth = section.depth_crossings(data,radius,train,noise)
    strong = dw>0
    near = valid & own & (h>=-12.) & (h<=38.)
    backed = sum(near[...,k-j].astype('u1') for j in (4,7,10,13))>=3
    known = valid[...,k-1]&valid[...,k]&valid[...,k+1]
    known &= contiguous(valid,k,section.rim.STEPS,np.where(strong,depth,0.))
    exit_mask = own[...,k-6] & ~own[...,k+7]
    # With no unique XYZ crossing the edge still needs sustained height
    # evidence outside the mask. A colour line on a flat board is insufficient.
    outside = sum((valid[...,k+j] & (h[...,k+j]<-7.)).astype('u1') for j in (3,5,7,9))>=3
    gap = abs(p-np.where(strong,depth,0.)[...,None])
    usable = peak & known & backed & (gap<=np.where(strong,*WINDOW)[...,None])
    usable &= strong[...,None] | (exit_mask & outside)
    # Rank candidates by contrast and cross-section continuity. Geometry
    # defines the admissible region, not the ordering of the contrast peaks.
    quality = np.minimum(contrast/55.,1.)+.08*exit_mask
    rgb,lw,n_rgb = section.choose(p,quality,radius,usable,min_votes=2)
    distributed(rgb+radius,lw,10)
    separation = abs(rgb-np.where(strong,depth,0.))
    optical = np.minimum(lw*1.4,1.)*np.where(strong,3.8,1.3)
    optical /= 1.+(separation/4.5)**4
    present = valid[...,section.rim.BAND+np.arange(2,10)].sum(2)>=3
    contour = np.where(strong,.05,np.where(present,.35,.08))*train
    weight = np.stack((np.minimum(dw,1.),contour,optical))
    obs = np.stack((depth+radius,radius,rgb+radius))
    info = dict(edge_policy='rgb_first',rgb_candidates=candidates.tolist(),
                multi_xyz=n_depth,multi_rgb=n_rgb,depth_stations=strong.sum(1).tolist(),
                rgb_fit_stations=(lw>0).sum(1).tolist(),rgb_min=RGB_MIN,
                rgb_window_mm=list(WINDOW),crossing_thresholds_mm=list(section.STEP_RADII),
                native_rgb_window_mm=NATIVE_WINDOW)
    return (obs,weight),info


def native_peaks(raw,profile,t,strength):
    x,y,z,ok,steps = profile
    h,w = raw.shape[:2]
    color = raw[y.clip(0,h-1),x.clip(0,w-1)]
    gray = color.astype(float)@np.array([.299,.587,.114])
    col = np.flatnonzero(abs(steps)<=9.)
    p,score,peak = image_peaks(gray,steps,col)
    k = col[1:-1]
    back = ok & (z>=-10.) & (z<=36.)
    supported = sum(back[...,k-j].astype('u1') for j in (3,5,8))==3
    known = np.logical_and.reduce([ok[...,k+j] for j in range(-3,4)])
    peak &= known & supported & (strength[...,None]>0)
    peak &= contiguous(ok,k,steps,t)
    peak &= abs(p-t[...,None])<=NATIVE_WINDOW
    rgb,weight,_ = section.choose(p,np.minimum(score/55.,1.),np.zeros_like(t),peak,min_votes=2)
    distributed(rgb,weight,14,straight=True)
    weight = 4.*np.minimum(weight*1.4,1.)/(1.+(abs(rgb-t)/4.)**4)
    return rgb,weight


def polish(native,C,B,half,noise,*,rgb,sectional,info):
    # The independent, depth-only control always follows the original path.
    u,t,live,profile = direct_rim.raw_edges(native,C,B,half,noise)
    strength = direct_rim.supported_exits(t,live,noise)
    count = (strength>0).sum(1)
    zeros = np.zeros_like(t)
    light,weight = native_peaks(native[2],profile,t,strength) if rgb and len(native)>2 else (zeros,zeros)
    info['native_rgb_stations'] = (weight>0).sum(1).tolist()
    strength /= 1.+(t/8.)**2
    samples = np.stack((t,zeros,light)),np.stack((strength,zeros,weight))
    angle,offset,_ = flex_rim.solve(u,samples,np.zeros(4),np.where(count>=36,6.,13.),
                                    half=half,optical_ratio=OPTICAL_RATIO,
                                    optical_share=info['native_rgb_share'])
    return angle,offset,count


def optimize(c,R,args,fit,info,audit,*,native=None):
    info.update(rgb_share=[0.]*4,native_rgb_stations=[0]*4,native_rgb_share=[0.]*4)
    solve = partial(flex_rim.solve,optical_ratio=OPTICAL_RATIO,optical_share=info['rgb_share'])
    return section.optimize(c,R,args,fit,info,audit,native=native,selector=crossings,
                            solver=solve,polish=partial(polish,info=info))


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None,native=None):
    measure = partial(section.sections,plane_fit=dense_plane.fit_plane)
    return section.candidate(o,gray,xyz,valid,K,audit,screen=screen,native=native,
                             matcher=measure,optimizer=optimize)


def localize(obs,gray,xyz,valid,K,audits=None,*,native=None):
    return section.faces.resolve(obs,gray,xyz,valid,K,audits,
            candidate=partial(candidate,native=native),postcheck=section.faces.review_projections)


def frame_locator(reg):
    return partial(localize,native=direct_rim.native_input(reg))


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=section.faces.check_results,
                           locator_factory=frame_locator)
