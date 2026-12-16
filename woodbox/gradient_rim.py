"""V59. Locate the strongest luminance edge, then read its native XYZ.

All distances are mm. Only the intensity profile is interpolated. The measured
camera point and the JPEG bearing both contribute to an optical observation. A failed maximum never silently becomes a weaker optical peak.
"""
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from metric37 import project
from woodbox import dense_plane, direct_rim, flex_rim, rgb_first, section_rim as section
from woodbox.mask_recovery import MIN_PAIR_FILL, run_with_checks

VERSION = 59
MIN_CHANGE = 12.
PLANE_LIMIT = 12.
STEP = .5
SEARCH = 20.
STEPS = np.arange(-SEARCH-2., SEARCH+2.01, STEP)
LIMIT = 6.
REFINE_LIMIT = 5.5


def match(native, base, outward, normal, exit_at, active, limit):
    """One maximum per transect. Only use valid, supported point measurements."""
    xyz,K,gray = native
    hh,ww = gray.shape
    direction = outward[:,None,:]
    rays = base[...,None,:] + direction[:,:,None,:] * STEPS[:,None]
    uv = project(rays,K)
    x,y = np.moveaxis(uv,-1,0)
    live = (x>=0)&(x<ww-1)&(y>=0)&(y<hh-1)&(rays[...,2]>0)
    image = cv2.remap(gray,uv.reshape(-1,len(STEPS),2).astype('f'),None,
                      cv2.INTER_LINEAR).reshape(live.shape).astype(float)
    k = np.arange(4,len(STEPS)-4)
    # Symmetric half-band means, centred at -1 and +1 mm. Both contrast
    # polarities have identical weight. Do not clip strength before argmax.
    response = abs(image[...,k-3]+image[...,k-1]-image[...,k+1]-image[...,k+3])*.5
    response *= (live[...,k-3]&live[...,k+3])
    # A wide search may hit the other side of a gap. Maximise inside
    # the geometric window, refusing peaks cut off by its endpoints.
    # Compare actual local maxima. A rising flank cut off by the search
    # boundary is not an additional edge.
    allowed = abs(STEPS[k]-exit_at[...,None])<=limit
    allowed[...,1:] &= response[...,1:]>=response[...,:-1]
    allowed[...,:-1] &= response[...,:-1]>=response[...,1:]
    allowed[...,[0,-1]] = False
    peak = np.where(allowed,response,-1.).argmax(-1)
    i,j = np.indices(peak.shape)
    strength = response[i,j,peak]
    candidate = active & allowed[i,j,peak] & (strength>=MIN_CHANGE)
    m = k[peak]
    right = response[i,j,(peak+1).clip(max=len(k)-1)]
    left = response[i,j,(peak-1).clip(min=0)]
    denom = 2*strength-left-right
    delta = np.divide(.5*(right-left),denom,out=np.zeros_like(strength),where=denom>0)
    # For a flat-topped maximum use the middle of its contiguous plateau.
    same = response==strength[...,None]
    run = np.cumprod(same | (np.arange(len(k))<peak[...,None]),axis=-1)
    width = run.sum(-1)-peak
    ray = STEPS[m]+STEP*np.where(width>1,(width-1)*.5,delta.clip(-.5,.5))
    interior = (peak>0)&(peak+width<len(k)) & (strength>=left)&(strength>=right)
    pixel = np.rint(project(base+ray[...,None]*direction,K)).astype(int)

    def read(x,y):
        sample = xyz[y.clip(0,hh-1),x.clip(0,ww-1)].astype(float)*1000.
        good = (x>=0)&(x<ww)&(y>=0)&(y<hh)&np.isfinite(sample).all(-1)&(sample[...,2]>0)
        return sample,good

    actual,known = read(*np.moveaxis(pixel,-1,0))
    height = (actual-base)@normal
    point = ((actual-base)*direction).sum(-1)
    # Never pass non-finite coordinates to IRLS, even with zero weight.
    point = np.where(known,point,0.)
    plausible = candidate & interior & known & (abs(height)<=PLANE_LIMIT)
    close = (abs(ray-exit_at)<=limit)&(abs(point-exit_at)<=limit)
    # Check the native cells between the colour edge and independent departure,
    # plus a measured inner plateau and a sustained step on the outside.
    across = np.linspace(ray,exit_at,17,axis=-1)
    # Verify the drop on either side of the actual range landmark. Colour
    # can lead the depth step. Its own pixel must still be on the board.
    tests = np.concatenate([across,exit_at[...,None]+[-9.,-6.,-4.,4.,7.,10.]],axis=-1)
    cells = np.rint(project(base[...,None,:]+tests[...,None]*direction[:,:,None,:],K)).astype(int)
    support,good = read(*np.moveaxis(cells,-1,0))
    levels = (support-base[...,None,:])@normal
    # Test the actual difference as well as each absolute level. A
    # painted line on a flat surface 8 mm below the fitted plane fails.
    inside = levels[...,-6:-3]
    outside = levels[...,-3:]
    pairs = good[...,-6:-3] & good[...,-3:] & (abs(inside)<=PLANE_LIMIT)
    falls = pairs & (outside < -7.) & (inside-outside>=7.)
    continuation = good[...,:-6].all(-1)&(falls.sum(-1)>=2)
    use = plausible & close & continuation
    return dict(ray=ray,point=point,height=height,pixel=pixel,score=strength,use=use,
                candidate=candidate,missing=candidate&~known,
                off_plane=candidate&known&(abs(height)>PLANE_LIMIT))


def lanes(C,B,u,radius):
    outward = section.OUT@B[:,:2].T
    tangent = section.TANGENT@B[:,:2].T
    base = C + tangent[:,None]*u[...,None] + outward[:,None]*radius[...,None]
    return base,outward


def optical(native,C,B,u,radius,exit_at,active,limit,info,*,refine):
    base,outward = lanes(C,B,u,radius)
    m = match(native,base,outward,B[:,2],exit_at,active,limit)
    valid = m['use']
    point = m['point']
    # Neighbour checks may veto an isolated maximum but cannot select a
    # weaker one. Keep the free four-edge solver and the V58 optical cap.
    target = (point+2.*m['ray'])/3.
    _,w,_ = section.choose(target[...,None],np.minimum(m['score']/55.,1.)[...,None],
                           radius,valid[...,None],min_votes=2)
    rgb_first.distributed(target+radius,w,14 if refine else 10,straight=refine)
    prefix = 'native_rgb_' if refine else 'rgb_'
    for field,name in [('candidate','candidates'),('missing','missing'),('off_plane','off_plane')]:
        info[prefix+name] = m[field].sum(1).tolist()
    if refine:
        info['native_rgb_stations'] = (w>0).sum(1).tolist()
        # Preserve actual native pixels for the accepted maxima in each edge.
        info['native_rejected_uv'] = [xy[a & (v==0)].tolist()
                for xy,a,v in zip(m['pixel'],m['candidate'],w)]
        info['native_peak_uv'] = [xy[v>0].tolist() for xy,v in zip(m['pixel'],w)]
        info['native_peak_height_mm'] = [h[v>0].round(2).tolist() for h,v in zip(m['height'],w)]
    else:
        info['rgb_fit_stations'] = (w>0).sum(1).tolist()
    # Joint squared residual on measured lateral XYZ and bearing. This
    # is the equivalent centre of two terms with weights 1:2. The actual
    # point must pass every test before either term can vote.
    return target,np.minimum(1.4*w,1.)


def crossings(data,radius,train,noise,*,native,c,R):
    u,_,_,valid,_,_ = data
    depth,dw,multi = section.depth_crossings(data,radius,train,noise)
    strong = dw>0
    info = dict(edge_policy='gradient_xyz',multi_xyz=multi,multi_rgb=0,
                depth_stations=strong.sum(1).tolist(),rgb_min=MIN_CHANGE,
                rgb_window_mm=[LIMIT,LIMIT],crossing_thresholds_mm=list(section.STEP_RADII),
                native_rgb_window_mm=REFINE_LIMIT,peak_height_limit_mm=PLANE_LIMIT,
                peak_search_mm=SEARCH,peak_pitch_mm=STEP,min_drop_mm=7.,peak_xyz_fraction=1./3.)
    ref = np.where(strong,depth,0.)
    point,w = optical(native,c,R,u,radius,ref,train,LIMIT,info,refine=False)
    w *= np.where(strong,3.8,1.3)/(1.+(abs(point-ref)/4.5)**4)
    present = valid[...,section.rim.BAND+np.arange(2,10)].sum(2)>=3
    contour = np.where(strong,.05,np.where(present,.35,.08))*train
    samples = np.stack((depth+radius,radius,point+radius)),np.stack((np.minimum(dw,1.),contour,w))
    return samples,info


def polish(native,C,B,half,noise,*,rgb,sectional,info):
    u,t,live,_ = direct_rim.raw_edges(native,C,B,half,noise)
    strength = direct_rim.supported_exits(t,live,noise)
    count = (strength>0).sum(1)
    zeros = np.zeros_like(t)
    radius = (abs(section.OUT)@half)[:,None]
    peak,w = optical(native,C,B,u,radius,t,strength>0,REFINE_LIMIT,info,refine=True)
    strength /= 1.+(t/8.)**2
    w *= 4./(1.+(abs(peak-t)/4.)**4)
    samples = np.stack((t,zeros,peak)),np.stack((strength,zeros,w))
    angle,offset,_ = flex_rim.solve(u,samples,np.zeros(4),np.where(count>=36,6.,13.),
                         half=half,optical_ratio=rgb_first.OPTICAL_RATIO,
                         optical_share=info['native_rgb_share'])
    return angle,offset,count


def optimize(c,R,args,fit,info,audit,*,native):
    info.update(rgb_share=[0.]*4,native_rgb_stations=[0]*4,native_rgb_share=[0.]*4)
    solve = partial(flex_rim.solve,optical_ratio=rgb_first.OPTICAL_RATIO,optical_share=info['rgb_share'])
    return section.optimize(c,R,args,fit,info,audit,native=native,
            selector=partial(crossings,native=native,c=c,R=R),solver=solve,
            polish=partial(polish,info=info))


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None,native):
    return section.candidate(o,gray,xyz,valid,K,audit,screen=screen,native=native,
            matcher=partial(section.sections,plane_fit=dense_plane.fit_plane),optimizer=optimize)


def localize(obs,gray,xyz,valid,K,audits=None,*,native):
    return section.faces.resolve(obs,gray,xyz,valid,K,audits,
            candidate=partial(candidate,native=native),postcheck=section.faces.review_projections)


def native_frame(reg):
    if reg.get('status')!='sampled_alignment_passed' or reg.get('input_unit')!='m':
        raise ValueError('V59 requires verified RGB and organized PLY in metres')
    xyz,K,_ = direct_rim.native_input(reg)
    jpg = Path(reg['source_ply']).with_suffix('.jpg')
    gray = cv2.imread(str(jpg),cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape!=xyz.shape[:2]:
        raise ValueError('V59 native JPEG/PLY size mismatch')
    return xyz,K,gray


def frame_locator(reg):
    return partial(localize,native=native_frame(reg))


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=section.faces.check_results,
                           locator_factory=frame_locator)
