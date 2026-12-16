"""Metric board registration from measured XYZ transitions and optical edges.

All row vectors below are in the baseline face coordinate system in mm. The
template has two translation DOFs and one proper in-plane rotation. A nominal
size never contributes a synthetic contour sample.
"""
import cv2
import numpy as np

from fit37 import WIDTH, LENGTH, SIGNS
from probe import project
from woodbox.boundary_fit import OUT

HALF = np.array([WIDTH, LENGTH],float) * .5
TANGENT = np.roll(OUT,-1,axis=0)
# Uniform sampling in local metric coordinates, not in screen pixels.
PITCH = 8.
RADIUS = np.arange(-44.,45.,2.)
HEIGHT_TOL = 5.
HUBER = 3.
STARTS = ((0,0,0),(-5,-5,-2),(5,5,2),(5,-5,-2),(-5,5,2))


def rotation(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])


def closest(points,T,d,half=HALF):
    """Project observations onto finite edge segments, including their ends."""
    local = (points-d)@T.T
    nearest = np.repeat(np.clip(local,-half,half)[:,None,:],4,axis=1)
    nearest[:,0,1], nearest[:,2,1] = -half[1], half[1]
    nearest[:,1,0], nearest[:,3,0] = half[0], -half[0]
    diff = local[:,None,:]-nearest
    sq = np.einsum('ijk,ijk->ij',diff,diff)
    side = sq.argmin(axis=1)
    pair = np.arange(len(points)),side
    return nearest[pair],np.sqrt(sq[pair]),side


def register(points,weight,seed=(0,0,0),iterations=100):
    """Huber-weighted rigid Procrustes step alternating with closest points."""
    T,d = rotation(seed[2]),np.asarray(seed[:2],float)
    for iteration in range(1,iterations+1):
        q,distance,side = closest(points,T,d)
        count = np.bincount(side,minlength=4)
        if count.min()<4:
            return None
        w = weight/(np.maximum(1.,distance/HUBER)*count[side])
        w /= w.sum()
        a,b = w@q,w@points
        U,sv,Vt = np.linalg.svd(((q-a)*w[:,None]).T@(points-b))
        if sv[-1]<1e-6:
            return None
        A = U@np.diag([1.,np.sign(np.linalg.det(U@Vt))])@Vt
        shift = b-a@A
        change = (SIGNS*HALF)@(T-A)+(d-shift)
        if np.max(np.sum(change**2,axis=1)) < .005**2:
            return A,shift,iteration
        T,d = A,shift
    return None


def local_cloud(raw,scale,K,c,R,h):
    """Load native, unclipped surface and surrounding material, without RGB labels."""
    quad = project(c+(SIGNS*(h+65))@R[:,:2].T,K)
    pixels = (quad+.5)/scale-.5
    x,y,w,l = cv2.boundingRect(pixels.astype('f'))
    patch = raw[max(0,y):y+l,max(0,x):x+w].reshape(-1,3)
    ok = (patch[:,2]>0)&np.isfinite(patch).all(1)
    # The source stores metres. Reject points away from the enlarged face slab
    # only after conversion, keeping high neighbours and recessed surfaces.
    pts = (patch[ok].astype(float)*1000.-c)@R
    return pts


def bin_medians(index,z,size,min_count):
    """Vectorized exact medians of nonempty bins; leave sparse bins unknown."""
    out = np.full(size,np.nan)
    if not len(index):
        return out
    count = np.bincount(index,minlength=size)
    good = count>=min_count
    end = np.cumsum(count)[good]
    n = count[good]
    order = np.lexsort((z,index))
    sorted_z = z[order]
    out[good] = .5*(sorted_z[end-1-n//2]+sorted_z[end-1-(n-1)//2])
    return out


def extract(pts,tolerance=HEIGHT_TOL,min_count=2):
    """One measured transition per cross-section, never across a depth hole."""
    out,side,station = [],[],[]
    for j,(n,t) in enumerate(zip(OUT,TANGENT)):
        extent = int((abs(t)@HALF-20)//PITCH)
        uaxis = np.arange(-extent,extent+1)*PITCH
        vaxis = (abs(n)@HALF)+RADIUS
        axis = int(np.argmax(abs(n)))
        normal = pts[:,axis]*n[axis]
        sel = (normal>=vaxis[0]-1)&(normal<vaxis[-1]+1)
        along = pts[sel,1-axis]*t[1-axis]
        u = np.floor((along-uaxis[0]+PITCH/2)/PITCH).astype(int)
        v = np.floor((normal[sel]-vaxis[0]+1)/2).astype(int)
        keep = (u>=0)&(u<len(uaxis))&(v>=0)&(v<len(vaxis))
        idx = u[keep]*len(vaxis)+v[keep]
        z = bin_medians(idx,pts[sel,2][keep],len(uaxis)*len(vaxis),min_count)
        z = z.reshape(len(uaxis),len(vaxis))
        # Six interior bins (the last and at least four others on the plane),
        # then three consecutive *measured* departures of the same sign.
        win = np.lib.stride_tricks.sliding_window_view(z,9,axis=1)
        inner = abs(win[...,:6])<=tolerance
        outer = win[...,6:]
        event = (inner[...,-1] & (inner.sum(-1)>=5) &
                 ((outer>tolerance).all(-1)|(outer< -tolerance).all(-1)))
        rows = np.flatnonzero(event.sum(1)==1)
        k = event[rows].argmax(1)+6
        a,b = abs(z[rows,k-1]),abs(z[rows,k])
        r = vaxis[k-1]+2.*(tolerance-a)/(b-a)
        out.append(n*r[:,None]+t*uaxis[rows,None])
        side.append(np.full(len(rows),j,int))
        station.append(rows)
    return np.vstack(out),np.concatenate(side),np.concatenate(station)


def oriented_edges(gray):
    smooth = cv2.GaussianBlur(gray,(5,5),1.)
    gx,gy = (cv2.Sobel(smooth,cv2.CV_16S,i,1-i) for i in (1,0))
    canny = cv2.Canny(gx,gy,30,70,L2gradient=True)
    return canny,gx,gy


def optical(points,side,c,R,K,raster,span=12):
    """Locate a nearby parallel Canny response along the projected outward ray."""
    edge,gx,gy = raster
    steps = np.arange(-span,span+.1,.5)
    p = c+points@R[:,:2].T
    normal = OUT[side]@R[:,:2].T
    uv = project(p[:,None,:]+normal[:,None,:]*steps[None,:,None],K)
    x,y = np.moveaxis(np.rint(uv).astype(int),-1,0)
    h,w = edge.shape
    live = (x>0)&(x<w-1)&(y>0)&(y<h-1)
    x,y = x.clip(0,w-1),y.clip(0,h-1)
    tx,ty = (project(p+TANGENT[side]@R[:,:2].T,K)-project(p,K)).T
    dx,dy = gx[y,x].astype(float),gy[y,x].astype(float)
    strength = np.hypot(dx,dy)
    align = np.abs(dy*tx[:,None]-dx*ty[:,None])
    hits = live&(edge[y,x]>0)&(align>=.866*strength*np.hypot(tx,ty)[:,None])
    cost = np.where(hits,abs(steps)[None,:]-.8*np.minimum(1.,strength/160),np.inf)
    s = np.arange(len(p)),cost.argmin(1)
    # Project the actual centre of the sampled pixel back to the metric scan.
    diff = (uv[:,-1]-uv[:,0])/(2*span)
    offset = np.c_[x[s],y[s]]-project(p,K)
    delta = (offset*diff).sum(1)/np.maximum(1.e-8,(diff**2).sum(1))
    return np.where(hits.any(1),delta,np.nan)


def supported(p,s,minimum):
    for j,t in enumerate(TANGENT):
        u = p[s==j]@t
        if len(u)<minimum or min(-u.min(),u.max())<.30*(abs(t)@HALF):
            return False
    return True


def propose(pts,h,c,R,K,raster,info,min_count,audit=None,native=None):
    p,side,idx = extract(pts,HEIGHT_TOL,min_count)
    hold = idx%3==1
    train = ~hold
    info.update(fit_count=int(train.sum()),holdout_count=int(hold.sum()))
    if audit is not None:
        xy = project(c+p@R[:,:2].T,K).round(1)
        audit.update(contour_points=xy[train].tolist(),contour_holdout=xy[hold].tolist())
    if not supported(p[train],side[train],8) or not supported(p[hold],side[hold],4):
        return 'insufficient_contour', None
    # If a parallel RGB transition agrees with a measured height transition,
    # increase its weight. A lone shadow can never supply a missing side.
    rgb = optical(p,side,c,R,K,raster,16)
    agreement = np.isfinite(rgb)&(abs(rgb)<=5.)
    w = np.where(agreement,1.5,1.)
    fused = p+.22*np.where(agreement,rgb,0)[:,None]*OUT[side]
    solves = [register(fused[train],w[train],seed) for seed in STARTS]
    if any(t is None for t in solves):
        return 'unstable_fit',None
    T,d,it = solves[0]
    corners = SIGNS*HALF
    jitter = max(float(np.linalg.norm(corners@(A-T)+t-d,axis=1).max()) for A,t,_ in solves[1:])
    angle = float(np.degrees(np.arctan2(T[0,1],T[0,0])))
    info.update(iterations=it,shift_mm=float(np.linalg.norm(d)),angle_deg=angle,
                jitter_mm=jitter,shift_xy_mm=d.tolist(),rgb_agree_count=int(agreement[train].sum()))
    if jitter>1.5 or abs(angle)>3. or info['shift_mm']>12.:
        return 'unstable_fit',None
    if native is not None:
        locked = native.constrain(c,R,h,T,d,HALF,fused[train],info)
        if locked is None:
            return 'optical_conflict',None
        T,d = locked
        angle = float(np.degrees(np.arctan2(T[0,1],T[0,0])))
        info.update(shift_mm=float(np.linalg.norm(d)),angle_deg=angle,shift_xy_mm=d.tolist())
    local = (p-d)@T.T
    signed = (local*OUT[side]).sum(1)-np.abs(OUT[side])@HALF
    # Independent measured spans: points are NOT snapped to the fitted model.
    offset = np.array([np.median(signed[side==j]) for j in range(4)])
    dims = 2*HALF+offset[[1,0]]+offset[[3,2]]
    info.update(contour_wh_mm=dims.tolist(),side_error_mm=offset.tolist())
    def measure(A,t,H):
        _,dist,which = closest(p[hold],A,t,H)
        return np.percentile(dist,[50,90]),which
    before,_ = measure(np.eye(2),np.zeros(2),h)
    after,which = measure(T,d,HALF)
    info.update(before_median_mm=float(before[0]),before_p90_mm=float(before[1]),
                after_median_mm=float(after[0]),after_p90_mm=float(after[1]))
    per_side = [float(np.median(abs(signed[hold&(side==j)]))) for j in range(4)]
    info['holdout_sides_mm'] = per_side
    if (np.any(which!=side[hold]) or after[0]>3.5 or after[1]>8. or max(per_side)>5.
            or np.max(abs(offset))>5.):
        return 'ambiguous_fit',None
    if after[0]>before[0]-.25 or after[1]>before[1]+.5:
        return 'no_gain',None
    for j in (0,2):
        k=hold&(side==j)
        if np.median(abs(signed[k]))>np.median(abs(p[k]@OUT[j]-h[1]))+1.5:
            return 'edge_conflict',None
    # A near-plane termination independently anchored to a nearby optical or
    # geometric step. This evidence is separate from the V47 rim score.
    supported_arc = (abs(signed)<=4.) & np.isfinite(rgb) & (rgb+signed>=-5.) & (rgb+signed<=16.)
    return None,(T,d,dims,offset,p,side,supported_arc)
