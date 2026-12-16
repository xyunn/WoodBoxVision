"""Rigid matching in the fitted board plane. No RGB gradients or prior poses."""
import cv2
import numpy as np

from metric37 import _plane, project
from fit37 import SIGNS
from woodbox.contour_registration import HALF, OUT, TANGENT, closest


def register(points,weight,seed,iterations=360):
    """Robust 2-D Procrustes ICP with smooth, non-flat opposing-side errors.

    The piecewise linear tails of a Huber objective can give a continuum
    of equivalent centres when both observed sides are inside the template.
    Use smooth pseudo-Huber and an exact proper-rotation solution in 2D.
    """
    theta=np.deg2rad(seed[2])
    T=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    d=np.array(seed[:2],float)
    for step in range(1,iterations+1):
        q,error,side=closest(points,T,d)
        count=np.bincount(side,minlength=4)
        if min(count)<4:
            return None
        # The normal direction is sampled in 4 mm bins. Weight each side
        # equally and attenuate remote returns continuously.
        w=weight/(count[side]*np.hypot(4.,error))
        w/=w.sum()
        a,b=w@q,w@points
        H=((q-a)*w[:,None]).T@(points-b)
        co,si=H[0,0]+H[1,1],H[0,1]-H[1,0]
        length=np.hypot(co,si)
        if length<1e-8:
            return None
        A=np.array([[co,si],[-si,co]])/length
        shift=b-a@A
        delta=(SIGNS*HALF)@(A-T)+shift-d
        if np.max((delta*delta).sum(1))<.005**2:
            return A,shift,step
        T,d=A,shift
    return None


def record(info,name,value,op,threshold,unit='',stage=6):
    """Keep exact operands in the replay, including the failing comparison."""
    info['checks'].append(dict(name=name,value=float(value),op=op,
                               threshold=float(threshold),unit=unit,stage=stage))
    return value>=threshold if op=='≥' else value<=threshold


def rectangle(c,R,K,half=HALF):
    return project(c+(SIGNS*half)@R[:,:2].T,K).round(3).tolist()


def fit_plane(mask,xyz,valid,audit):
    """Use the common plane estimator, stopping before any box or edge fit."""
    x,y,w,h=cv2.boundingRect(mask)
    audit['bbox']=[x,y,w,h]
    if min(w,h)<42:
        return None
    step=max(1,round(min(w,h)/65))
    roi=np.s_[y:y+h:step,x:x+w:step]
    inner=cv2.erode(mask[roi],np.ones((5,5),np.uint8),borderValue=0)>0
    yy,xx=np.nonzero(inner & valid[roi])
    pts=xyz[roi][yy,xx].astype(float)
    stride=max(1,(len(xx)+399)//400)
    audit.update(stride=step,sample_points=len(pts),interior=int(inner.sum()),
                 samples=np.c_[x+xx*step,y+yy*step][::stride].tolist())
    if len(pts)<120:
        return None
    fit=_plane(pts,audit)
    if fit is None:
        return None
    n,d,noise=fit
    # Improve plane sampling density for the footprint. Only actual XYZ
    # samples near this plane and in the instance can initialize the template.
    s=max(1,min(w,h)//280)
    roi=np.s_[y:y+h:s,x:x+w:s]
    raw=xyz[roi][valid[roi] & (mask[roi]>0)].astype(float)
    live=raw[abs(raw@n+d)<=max(7.,3.*noise)]
    audit['plane_material_count']=len(live)
    if len(live)<120:
        return None
    center=live.mean(0)
    center-=n*(center@n+d)
    return center,n,noise,live


def principal_axes(P,c,n):
    """Search orientations in the metric plane; never use a projected mask box.

    Trim tails in each direction to avoid isolated neighbouring points. A
    small footprint term disambiguates the two orthogonal assignments.
    """
    a=np.cross(n,[0.,1.,0.])
    if np.linalg.norm(a)<1e-5:
        a=np.cross(n,[1.,0.,0.])
    a/=np.linalg.norm(a)
    basis=np.stack([a,np.cross(n,a)],1)
    xy=(P-c)@basis
    thin=xy[::max(1,len(xy)//2300)]
    def search(theta):
        v=np.array([np.cos(theta),np.sin(theta)])
        dims=thin@np.concatenate((v,v[::-1]*[[-1],[1]]),1)
        lo,hi=np.percentile(dims,[.6,99.4],axis=0)
        span=(hi-lo).reshape(2,-1)
        cost=np.prod(span,axis=0)+.32*((span-(2*HALF)[:,None])**2).sum(0)
        return theta[cost.argmin()]
    theta=search(np.deg2rad(np.arange(0.,180.,3.)))
    theta=search(theta+np.deg2rad(np.arange(-3.,3.01,.25)))
    X=basis@np.array([np.cos(theta),np.sin(theta)])
    if X[np.argmax(abs(X))]<0:
        X=-X
    R=np.stack([X,np.cross(n,X),n],axis=1)
    local=(P-c)@R[:,:2]
    lo,hi=np.percentile(local,[.6,99.4],axis=0)
    mid=(lo+hi)*.5
    return c+R[:,:2]@mid,R,hi-lo,local-mid


def observed_rim(xy,half=HALF):
    """End of a contiguous run of observed face material per metric station.

    The last actual point of a run is a provisional anchor, never sufficient
    to validate an edge. A depth void cannot itself confirm an edge.
    """
    points=[];sides=[];stations=[]
    for j,(n,t) in enumerate(zip(OUT,TANGENT)):
        radius=float(abs(n)@half)
        extent=int((abs(t)@half-24.)//8.)
        u=xy@t
        v=xy@n
        col=np.floor((v-radius+60.)/4.).astype(int)
        row=np.floor((u+4.)/8.).astype(int)+extent
        h=2*extent+1
        keep=(row>=0)&(row<h)&(col>=0)&(col<29)
        ii=29*row[keep]+col[keep]
        count=np.bincount(ii,minlength=h*29).reshape(h,29)
        occupied=count>0
        windows=np.lib.stride_tricks.sliding_window_view(occupied,5,axis=1)
        dense=(windows.sum(2)>=4)&windows[:,:,4]
        # Break at a material discontinuity. A detached outer slat cannot
        # restart the run and extend the plate.
        started=np.maximum.accumulate(dense,axis=1)
        absent=(~occupied[:,4:])&(~occupied[:,3:-1])
        stop=np.maximum.accumulate(absent&started,axis=1)
        known=dense&~stop
        k=np.flatnonzero(known.any(1))
        last=28-known[k,::-1].argmax(1)
        dist=np.full(h*29,-np.inf)
        np.maximum.at(dist,ii,v[keep])
        val=dist[k*29+last]
        points.append(n*val[:,None]+t*((k-extent)*8.)[:,None])
        sides.append(np.full(len(k),j,int))
        stations.append(k)
    return np.vstack(points),np.concatenate(sides),np.concatenate(stations)


def distances(p,c,R):
    _,dist,_=closest(p,R,c)
    return np.percentile(dist,[50,90])


def match(mask,xyz,valid,K,audit,*,refine_size=False):
    seed=fit_plane(mask,xyz,valid,audit)
    if seed is None:
        return 'insufficient_plane',None
    center,n,noise,points=seed
    facing=float(-center@n/np.linalg.norm(center))
    info=audit['template_fit']=dict(checks=[],material_points=len(points))
    audit['facing']=facing
    if not all([record(info,'平面噪声',noise,'≤',4.,'mm'),
                record(info,'正视程度',facing,'≥',.48)]):
        return 'unreliable_plane',None
    c,R,span,xy=principal_axes(points,center,n)
    info.update(seed_quad=rectangle(c,R,K),seed_span_mm=span.tolist())
    audit.update(seed_size=span.tolist(),spread=span.tolist(),initial=info['seed_quad'])
    ok=[record(info,name+'下限',v,'≥',l,'mm') & record(info,name+'上限',v,'≤',u,'mm')
        for name,v,l,u in zip(('点云宽度','点云长度'),span,2*HALF*.80,2*HALF*1.15)]
    if not all(ok):
        return 'mask_size_or_truncation',None
    p,side,idx=observed_rim(xy)
    held=idx%3==1
    train=~held
    # Publish actual observed positions without snapping them to the template.
    pixels=project(c+p@R[:,:2].T,K).round(2)
    audit.update(contour_points=pixels[train].tolist(),contour_holdout=pixels[held].tolist())
    info.update(fit_count=int(train.sum()),holdout_count=int(held.sum()))
    if not all([record(info,'每边最少拟合点',np.bincount(side[train],minlength=4).min(),'≥',8),
                record(info,'每边最少复核点',np.bincount(side[held],minlength=4).min(),'≥',4)]):
        return 'template_cloud_insufficient',None
    # Only training samples determine this first rigid model.
    w=np.ones(train.sum())
    solves=[register(p[train],w,seed) for seed in ((0,0,0),(-5,5,-2),(5,-5,2))]
    if any(s is None for s in solves):
        return 'template_registration_unstable',None
    T,shift,iterations=solves[0]
    jitter=max(np.linalg.norm((SIGNS*HALF)@(A-T)+t-shift,axis=1).max() for A,t,_ in solves[1:])
    angle=float(np.degrees(np.arctan2(T[0,1],T[0,0])))
    C=c+R[:,:2]@shift
    B=R.copy()
    B[:,:2]=R[:,:2]@T.T
    check=(p[held]-shift)@T.T
    median,p90=distances(check,np.zeros(2),np.eye(2))
    info.update(iterations=int(iterations),angle_deg=angle,jitter_mm=float(jitter),
                shift_mm=float(np.linalg.norm(shift)),seed_error_mm=float(distances(p[held],np.zeros(2),np.eye(2))[0]),
                cloud_error_mm=float(median),cloud_p90_mm=float(p90),cloud_quad=rectangle(C,B,K))
    if not all([record(info,'多初值角点差',jitter,'≤',2.,'mm'),
                record(info,'点云配准平移',info['shift_mm'],'≤',32.,'mm'),
                record(info,'点云配准转角',abs(angle),'≤',7.,'°')]):
        return 'template_registration_unstable',None
    # V54 evaluates holdout residuals on the final, variable-size plate.
    # A nominal span alone does not certify or veto those edge measurements.
    if not refine_size and not all([record(info,'点云配准中位距离',median,'≤',10.,'mm'),
                record(info,'点云配准 P90',p90,'≤',25.,'mm')]):
        return 'template_alignment_uncertain',None
    return None,(C,B,check,side[held],(p[train]-shift)@T.T,side[train])
