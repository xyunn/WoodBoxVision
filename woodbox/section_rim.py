"""V56: measure cross-sections directly on a plane before fitting four sides.

No preliminary rectangle, no registration against a crate of a specific size.
A common heading groups samples. Each transect originates at its own visible
material endpoint. Geometry, contour and RGB enter one robust solve.
"""
from functools import partial
import cv2
import numpy as np

from metric37 import project, plane_points
from woodbox import board_template as plane, boundary_fit as rim, template_first as faces
from woodbox import direct_rim as native_rim, flex_rim as lines
from woodbox.board_template import OUT, TANGENT, record, rectangle
from woodbox.mask_recovery import run_with_checks, MIN_PAIR_FILL

VERSION = 56
# Only candidate generation changes. Downstream pose and contact gates stay fixed.
RGB_MIN = 12.
RGB_WINDOW = (8., 12.)
STEP_RADII = (5., 7., 9.)
N = rim.STATIONS
ZERO = np.zeros(2)


def heading(mask, c, n, K, points):
    """Vote on tangent direction modulo 90 degrees, without fitting a box."""
    x = np.cross(n, [0.,1.,0.])
    if np.linalg.norm(x)<1.e-6:
        x = np.cross(n, [1.,0.,0.])
    x /= np.linalg.norm(x)
    frame = np.stack((x,np.cross(n,x)),axis=1)
    paths = cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    vectors = []
    for contour in sorted(paths,key=len,reverse=True)[:4]:
        if len(contour)<60:
            continue
        # Use the mask for tangent direction only. No projected corner is a measurement.
        with np.errstate(divide='ignore',invalid='ignore'):
            q = (plane_points(contour[:,0],K,n,-c@n)-c)@frame
            k = int(np.clip(len(q)//22,6,48))
            diff = np.roll(q,-k,axis=0)-q
        length = np.linalg.norm(diff,axis=1)
        vectors.append(diff[(length>12)&(length<240)])
    if not vectors or not any(map(len,vectors)):
        return None
    v = np.vstack(vectors)
    a = np.arctan2(v[:,1],v[:,0])*4
    w = np.linalg.norm(v,axis=1)
    # A dominant mode rather than the mean prevents a missing corner from tilting the rays.
    hist = np.bincount(np.rint(np.rad2deg(a)/4).astype(int)%90,weights=w,minlength=90)
    mode = np.argmax(sum(np.roll(hist,j) for j in range(-3,4)))
    theta = np.deg2rad(float(mode))
    for scale in (8.,4.):
        weights = w/(1.+(np.sin(.5*a-2*theta)/np.sin(np.deg2rad(2*scale)))**2)
        theta += .25*np.arctan2(weights@np.sin(a-4*theta),weights@np.cos(a-4*theta))
    x = frame @ [np.cos(theta),np.sin(theta)]
    y = np.cross(n,x)
    # Resolve the 90 degree ambiguity by measured material spread only.
    xy = (points-c)@np.stack([x,y],axis=1)
    span = np.diff(np.percentile(xy,[2.,98.],axis=0),axis=0)[0]
    if span[0]>span[1]:
        x = y
    if x[np.argmax(abs(x))]<0:
        x = -x
    return np.stack([x,np.cross(n,x),n],axis=1)


def material_sections(xy):
    """For each lane find the last dense in-plane run from each direction.

    Work on anisotropic strips. Lanes can have different radii. Reject lone
    returns, do not interpolate across unknown cells or reuse an adjacent edge.
    """
    along = np.zeros((4,N))
    radius = np.zeros_like(along)
    used = np.zeros_like(along,dtype=bool)
    for j in (0,1):
        u,v = xy@TANGENT[j], xy@OUT[j]
        lo,hi = np.percentile(u,[6.,94.])
        pitch = (hi-lo)/(N-1)
        if pitch<1.e-3:
            continue
        stations = np.linspace(lo,hi,N)
        row = np.rint((u-lo)/pitch).astype(int)
        # 4 mm bins are for finding a sustained run only. Keep the actual
        # endpoint in mm, not the centre of the last occupied bin.
        col = np.floor(v/4.).astype(int)
        valid = (row>=0)&(row<N)&(abs(col)<1024)
        if not valid.any():
            continue
        cells = col[valid]-col[valid].min()
        width = int(cells.max())+1
        if width<5:
            continue
        key = width*row[valid]+cells
        count = np.bincount(key,minlength=N*width).reshape(N,width)
        occupied = count>0
        dense = np.lib.stride_tricks.sliding_window_view(occupied,5,axis=1).sum(2)>=4
        for side,sign in ((j,1),(j+2,-1)):
            direction = slice(None,None,sign)
            live = dense[:,direction] & occupied[:,direction][:,4:]
            rows = np.flatnonzero(live.any(1))
            end = width-1-live[rows,::-1].argmax(1)
            if sign<0:
                end = width-1-end
            limit = np.full(N*width,-np.inf)
            np.maximum.at(limit,key,sign*v[valid])
            along[side] = sign*stations[direction]
            rr = rows if sign>0 else N-1-rows
            radius[side,rr] = limit[rows*width+end]
            used[side,rr] = True
    return along,radius,used


def sections(mask,xyz,valid,K,audit,*,refine_size=True,plane_fit=None):
    """Sample measurable endpoints for the next step. Return no corners or pose."""
    fit_plane = plane.fit_plane if plane_fit is None else plane_fit
    found = fit_plane(mask,xyz,valid,audit)
    if found is None:
        return 'insufficient_plane',None
    c,n,noise,points = found
    facing = audit['facing'] = float(-c@n/np.linalg.norm(c))
    info = audit['template_fit'] = dict(checks=[],method='section_rim',material_points=len(points))
    if not all([record(info,'平面噪声',noise,'≤',4.,'mm'),record(info,'正视程度',facing,'≥',.48)]):
        return 'unreliable_plane',None
    R = heading(mask,c,n,K,points)
    if R is None:
        record(info,'可用截面方向',0,'≥',1)
        return 'template_cloud_insufficient',None
    xy = (points-c)@R[:,:2]
    spread = np.diff(np.percentile(xy,[.6,99.4],axis=0),axis=0)[0]
    audit['spread'] = spread.tolist()  # merge recovery only, never used for fitting
    if not all([record(info,'板面短向跨度',min(spread),'≥',144.,'mm'),
                record(info,'板面长向跨度',max(spread),'≤',max(np.linalg.norm(c)*6.,2.e4),'mm')]):
        return 'template_cloud_insufficient',None
    along,radius,ok = material_sections(xy)
    held = ok & ((np.arange(N)%3)==1)
    train = ok & ~held
    local = along[...,None]*TANGENT[:,None,:]+radius[...,None]*OUT[:,None,:]
    pts = c+local@R[:,:2].T
    # For replay store the exact sampled rays and their endpoints, no fitted box.
    origins = pts[ok]
    du = (OUT@R[:,:2].T)[np.nonzero(ok)[0]]*rim.BAND
    audit['section_lines'] = np.c_[project(origins-du,K),project(origins+du,K)].round(2).tolist()
    audit['contour_points'] = project(pts[train],K).round(2).tolist()
    audit['contour_holdout'] = project(pts[held],K).round(2).tolist()
    info.update(fit_count=int(train.sum()),holdout_count=int(held.sum()),
                section_counts=ok.sum(1).tolist())
    if not all([record(info,'每边最少拟合点',train.sum(1).min(),'≥',8),
                record(info,'每边最少复核点',held.sum(1).min(),'≥',4)]):
        return 'template_cloud_insufficient',None
    return None,(c,R,local[held],held.nonzero()[0],local[train],train.nonzero()[0],along,radius,train)


def choose(values,scores,radius,valid,*,min_votes=0):
    """Shortlist up to three separated peaks, reward compatible neighbouring rays."""
    strength = np.where(valid,scores,0.)
    short,quality = [],[]
    for _ in range(3):
        k = np.argmax(strength,axis=2)[...,None]
        val = np.take_along_axis(values,k,axis=2)
        short.append(val[...,0])
        quality.append(np.take_along_axis(strength,k,axis=2)[...,0])
        strength = np.where(abs(values-val)>2.5,strength,0.)
    v,s = np.stack(short,2), np.stack(quality,2)
    loc = v+radius[...,None]
    votes = np.zeros_like(s)
    for gap in (1,2,3,4):
        close = abs(loc[:,:-gap,:,None]-loc[:,gap:,None,:])<=3.+.45*gap
        close &= (s[:,:-gap,:,None]>0)&(s[:,gap:,None,:]>0)
        votes[:,:-gap] += close.any(3)
        votes[:,gap:] += close.any(2)
    score = np.where(votes>=min_votes,s*(.50+.125*votes),0.)
    best = score.argmax(2)[...,None]
    pos = np.take_along_axis(v,best,axis=2)[...,0]
    return pos,score.max(2),int(((s>0).sum(2)>1).sum())


def depth_crossings(data,radius,train,noise):
    """Select measured departures without using image intensities."""
    _,_,h,valid,own,_ = data
    h = np.where(valid,h,0.)
    col = rim.BAND+np.arange(-21,22)
    before,after = h[...,col],h[...,col+1]
    sign = np.sign(after)
    back = valid & own & (abs(h)<=max(9.,3.*noise))
    interior = sum(back[...,col-k].astype('u1') for k in (3,5,8,11))
    beyond = sum((valid[...,col+k]&(h[...,col+k]*sign>10.)).astype('u1') for k in (3,5,7,9))
    plausible = (train[...,None] & valid[...,col] & valid[...,col+1] & valid[...,col-2]
                 & (interior>=3) & (beyond>=3) & ((sign<0)|~own[...,col+6]|(after>38.)))
    positions,weights,usable = [],[],[]
    for gate in STEP_RADII:
        tol = max(gate,2.5*noise)
        crossed = plausible & (abs(before)<=tol) & (abs(after)>tol)
        frac = np.divide(sign*tol-before,after-before,out=np.zeros_like(before),where=crossed)
        pos = rim.STEPS[col]+frac
        quality = (.7+.075*interior+.05*beyond)/(1.+(pos/12.)**2)
        positions.append(pos)
        weights.append(quality*(1. if gate==7. else .82))
        usable.append(crossed)
    return choose(np.concatenate(positions,2),np.concatenate(weights,2),radius,
                  np.concatenate(usable,2))


def crossings(data,radius,train,noise):
    """Generate valid XYZ threshold crossings plus RGB peaks for every lane."""
    _,g,h,valid,own,live = data
    h = np.where(valid,h,0.)
    col = rim.BAND+np.arange(-21,22)
    depth,dw,n_depth = depth_crossings(data,radius,train,noise)
    strong = dw>0
    # A nearby luminance drop may refine an exit; never follow a dark line
    # through a stream of invalid depth, or across to the far side of a gap.
    gradient = (g[...,col-2]+g[...,col-3]-g[...,col+2]-g[...,col+3])*.5
    score = np.maximum(gradient,-.70*gradient)
    dist = np.broadcast_to(rim.STEPS[col],score.shape)
    gap = abs(dist-np.where(strong,depth,0.)[...,None])
    firm = valid & own & (h>=-12.) & (h<=38.)
    backing = sum(firm[...,col-j].astype('u1') for j in (5,9,13))
    cross = own[...,col-6] & ~own[...,col+7]
    opt = (train[...,None] & live[...,col-3] & live[...,col+3]
           & valid[...,col-2] & valid[...,col] & valid[...,col+2] & (backing>=2)
           & (score>=RGB_MIN) & (gap<=np.where(strong,*RGB_WINDOW)[...,None]))
    opt &= (score>=np.maximum(score[...,np.maximum(0,np.arange(len(col))-1)],
                              score[...,np.minimum(len(col)-1,np.arange(len(col))+1)]))
    strength = (np.minimum(score/65.,1.)+.12*cross)/(1.+(gap/5.)**2)
    rgb,lw,n_rgb = choose(dist,strength,radius,opt,min_votes=2)
    # Only measured sections contribute. An uncorroborated endpoint is a
    # weak cue; it cannot pass the independent edge and coverage checks.
    present = valid[...,rim.BAND+np.arange(2,10)].sum(2)>=3
    contour = np.where(strong,.05,np.where(present,.35,.08))*train
    color = np.minimum(lw,1.)*np.where(strong,.30,.70)
    # Test the actual displacement at each lane, not only its distance to
    # the mask border. A distant peak without a measured break has less
    # leverage than one next to a confirmed depth transition.
    separation = abs(rgb-np.where(strong,depth,0.))
    color *= np.where(strong,1./(1.+(separation/5.)**4),
                       .62/(1.+(separation/4.)**2))
    w = np.stack([np.minimum(dw,1.),contour,color])
    obs = np.stack([depth+radius,radius,rgb+radius])
    return (obs,w),dict(multi_xyz=n_depth,multi_rgb=n_rgb,depth_stations=strong.sum(1).tolist(),
                        rgb_fit_stations=(lw>0).sum(1).tolist(),rgb_min=RGB_MIN,
                        rgb_window_mm=list(RGB_WINDOW),crossing_thresholds_mm=list(STEP_RADII))


def finish_solution(solution,c,R,native,noise,*,rgb,polish=None):
    """One four-edge solution followed by the native-resolution verification pass."""
    theta,absolute,_ = solution
    T,d,half = lines.unpack(theta,absolute,ZERO)
    if min(half)<=0:
        return None
    correction = {}
    if native is not None:
        B = R.copy()
        B[:,:2] = R[:,:2]@T.T
        refine = native_rim.polish if polish is None else polish
        turn,shift,n = refine(native,c+R[:,:2]@d,B,half,noise,rgb=rgb,sectional=True)
        A,move,half = lines.unpack(turn,shift,half)
        d = d+move@T
        T = A@T
        theta += turn
        correction.update(native_stations=n.tolist(),native_shift_mm=shift.tolist(),
                          native_angle_deg=float(np.degrees(turn)))
    return T,d,half,theta,OUT@(d@T.T)+abs(OUT)@half,correction


def optimize(c,R,args,fit,info,audit,*,native=None,selector=None,solver=None,polish=None):
    select = crossings if selector is None else selector
    solve = lines.solve if solver is None else solver
    gray,xyz,valid,K,mask = args
    along,radius,train = fit[6:]
    noise = float(audit['noise'])
    data = rim.profiles(c,R,None,*args,sections=(along,radius))
    samples,diagnostics = select(data,radius,train,noise)
    info.update(diagnostics)
    # Expose only actually selected crossings. Coordinates denote sampled
    # rays on the plane, not independent measured 3-D contact points.
    for band,key in ((0,'section_depth_uv'),(2,'section_rgb_uv')):
        i,k = np.nonzero(samples[1][band]>0)
        local = along[i,k,None]*TANGENT[i]+samples[0][band,i,k,None]*OUT[i]
        audit[key] = project(c+local@R[:,:2].T,K).round(2).tolist()
    # Absolute positions in plane coordinates. The location statistic starts
    # IRLS, never bounds a search or adds a size term.
    pos = np.array([np.median(r[t]) for r,t in zip(radius,train)])
    # Constrain high-leverage optical fits using only real physical votes
    # from this lane group, never a nominal size or a rectangle.
    anchor = np.zeros(4)
    for j in range(4):
        good = samples[1][0,j]>.4
        if good.sum()>=12 and sum(seg.sum()>=2 for seg in np.array_split(good,5))>=3:
            pos[j] = np.median(samples[0][0,j,good])
            anchor[j] = 2.
    estimates = []
    for rgb in (True,False):
        result = solve(along,samples,pos,anchor,rgb=rgb,half=ZERO)
        if result is None:
            return 'template_edge_unsupported',None
        if rgb:
            info.update(fit_weights=result[2].tolist(),
                        joint_mm=(2*lines.unpack(result[0],result[1],ZERO)[2]).tolist())
        final = finish_solution(result,c,R,native,noise,rgb=rgb,polish=polish if rgb else None)
        if final is None:
            return 'template_geometry_conflict',None
        estimates.append(final)
    T,d,half,theta,absolute,correction = estimates[0]
    _,d0,_,theta0,control,_ = estimates[1]
    delta = absolute-control
    info.update(**correction,rgb_correction_mm=float(np.linalg.norm(d-d0)),
                rgb_correction_deg=float(np.degrees(theta-theta0)),
                rgb_edge_delta_mm=delta.tolist(),fitted_mm=(2*half).tolist())
    B = R.copy()
    B[:,:2] = R[:,:2]@T.T
    C = c+R[:,:2]@d
    info['fitted_quad'] = rectangle(C,B,K,half)
    # Nominal specifications are checked only AFTER measuring both spans.
    allowed = [record(info,name+'下限',v,'≥',lo,'mm',7) & record(info,name+'上限',v,'≤',hi,'mm',7)
               for name,v,lo,hi in zip(('拟合宽度','拟合长度'),2*half,2*plane.HALF*.80,2*plane.HALF*1.15)]
    if not all(allowed):
        return 'mask_size_or_truncation',None
    raw_ok = native_rim.native_support(native,C,B,half,noise) if native is not None else None
    return lines.verify(c,R,args,fit[:6],info,audit,T,d,half,None,data,theta,
                        absolute-pos,delta,raw_ok=raw_ok)


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None,native=None,matcher=sections,optimizer=None):
    refine = optimize if optimizer is None else optimizer
    row = faces.candidate(o,gray,xyz,valid,K,audit,screen=screen,matcher=matcher,
                          optimizer=partial(refine,native=native),refine_size=True)
    return lines.check_size(row,'section_rim')


def localize(obs,gray,xyz,valid,K,audits=None,*,native=None):
    return faces.resolve(obs,gray,xyz,valid,K,audits,candidate=partial(candidate,native=native),
                         postcheck=faces.review_projections)


def frame_locator(reg):
    return partial(localize,native=native_rim.native_input(reg))


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=faces.check_results,locator_factory=frame_locator)
