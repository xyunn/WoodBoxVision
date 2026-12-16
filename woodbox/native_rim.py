"""Check the two reference edges at sensor resolution before updating a pose."""
import cv2
import numpy as np

from probe import project

ARC = np.linspace(-.88,.88,65)
LIMIT = 16.
# Tangential search allows a one-pixel break in a diagonal Canny edge.
STRIP = np.stack(np.mgrid[-17:18,-2:3],axis=-1).reshape(-1,2)


def compatible(before,after):
    # One source pixel on average, never more than the 1.5 px sampling
    # half-band on either reference side. Don't cancel opposing drifts.
    change = np.subtract(after,before)
    return change.max()<=1.5 and change.mean()<=1.


class NativeRim:
    def __init__(self,xyz,load_gray):
        self.xyz = xyz
        self.load_gray = load_gray
        self.raster = None

    def prepare(self):
        if self.raster is not None:
            return
        gray = self.load_gray()
        if gray is None or gray.shape!=self.xyz.shape[:2]:
            raise ValueError('Raw image and XYZ lattice disagree')
        # Reconstruct the native projection without assuming how downsampling
        # rounded a particular pixel. load_frame has verified paired input.
        h,w = gray.shape
        step = max(1,min(h,w)//42)
        y,x = np.mgrid[:h:step,:w:step]
        q = self.xyz[y,x].astype(float)
        ok = (q[...,2]>0)&np.isfinite(q).all(2)
        q = q[ok]
        rays = np.c_[q[:,:2]/q[:,2:],np.ones(len(q))]
        uv = np.c_[x[ok],y[ok]]
        k,_,rank,_ = np.linalg.lstsq(rays[::2],uv[::2],rcond=None)
        self.usable = (rank==3 and len(q)>=100 and
                       np.percentile(np.linalg.norm(project(q[1::2],k)-uv[1::2],axis=1),95)<1.)
        self.K = k
        g = cv2.GaussianBlur(gray,(5,5),1.)
        gx,gy = (cv2.Sobel(g,cv2.CV_16S,i,1-i) for i in (1,0))
        self.raster = cv2.Canny(gx,gy,30,70,L2gradient=True),gx,gy

    def sample(self,c,R,h,offsets=None):
        """Mean normal offset per edge and raw material checks 8 mm inside."""
        self.prepare()
        if not self.usable:
            return None,0,0
        edge,gx,gy = self.raster
        height,width = edge.shape
        normal = np.array([-1.,1.])[:,None,None]*R[:,1]
        stations = c+ARC[None,:,None]*h[0]*R[:,0] + h[1]*normal
        uv = project(stations,self.K)
        t = uv[:,-1]-uv[:,0]
        t /= np.linalg.norm(t,axis=1,keepdims=True)
        n = t[:,::-1]*[-1,1]
        band = STRIP[None,:,:1]*n[:,None]+STRIP[None,:,1:]*t[:,None]
        q = np.rint(uv[:,:,None]+band[:,None]).astype(int)
        x,y = np.moveaxis(q,-1,0)
        good = (x>=1)&(x<width-1)&(y>=1)&(y<height-1)
        a,b,j = np.nonzero(good & (edge[y.clip(0,height-1),x.clip(0,width-1)]!=0))
        x,y = x[a,b,j],y[a,b,j]
        delta = q[a,b,j]-uv[a,b]
        grad = np.c_[gx[y,x],gy[y,x]].astype(float)
        aligned = (abs((delta*t[a]).sum(1))<=1.5)&(
            abs((grad*n[a]).sum(1))>=np.cos(np.deg2rad(25))*np.linalg.norm(grad,axis=1))
        dist = np.full(uv.shape[:2],LIMIT)
        signed = (delta*n[a]).sum(1)
        np.minimum.at(dist,(a[aligned],b[aligned]),abs(signed[aligned]))
        if offsets is not None:
            rate = ((project(stations+R[:,1],self.K)-uv)*n[:,None]).sum(2)
            near = aligned & (abs(signed)==dist[a,b]) & (abs(signed)<LIMIT) & (abs(rate[a,b])>.01)
            offsets[a[near],b[near]] = signed[near]/rate[a[near],b[near]]
        x,y = np.moveaxis(np.rint(project(stations-8.*normal,self.K)).astype(int),-1,0)
        live = (x>=0)&(x<width)&(y>=0)&(y<height)
        inside = self.xyz[y.clip(0,height-1),x.clip(0,width-1)].astype(float)*1000.
        known = live & (inside[...,2]>0)&np.isfinite(inside).all(2)
        toward = R[:,2] if R[:,2]@c<0 else -R[:,2]
        gaps = ((inside[known]-c)@toward)<-15.
        return dist.mean(1),int(gaps.sum()),int((~known).sum())

    @staticmethod
    def anchors(offset,h,half,x):
        """Fit an observed reference line on each side of the prior frame.

        Native offsets use the same +Y direction on both sides. Require
        distributed inliers and actual contrast. Do not extrapolate a line
        from a few samples at a corner or rely on a saturated distance.
        """
        for s,dy in zip((-1.,1.),offset):
            use = np.isfinite(dy)&(abs(dy)<=5.)
            u = ARC*h[0]
            if use.sum()<len(ARC)*.4 or np.ptp(u[use])<h[0]:
                continue
            a = np.c_[u[use],np.ones(use.sum())]
            y = dy[use]
            slope,intercept = 0.,np.median(y)
            for _ in range(4):
                weight = np.minimum(1.,1./np.maximum(.01,abs(y-a@[slope,intercept])))
                w = np.sqrt(weight[:,None])
                slope,intercept = np.linalg.lstsq(a*w,y*w[:,0],rcond=None)[0]
            ok = abs(y-a@[slope,intercept])<=1.5
            if ok.sum()<len(ARC)*.4 or np.ptp(a[ok,0])<h[0]:
                continue
            # Once the consensus has been selected, remove the influence of
            # rejected sections, including outliers near either line end.
            slope,intercept = np.linalg.lstsq(a[ok],y[ok],rcond=None)[0]
            v = np.arctan(slope)
            yshift = intercept+x*slope+s*(h[1]-half[1]/np.cos(v))
            yield v,np.array([x,yshift]),'rgb_'+('a' if s<0 else 'b')

    def lateral(self,c,R,h,T,d,half,info):
        """Separate the effect of the physical width from lateral pose drift.

        Compare with BOTH the original estimate and a same-centre template.
        Never trade a new material drop for a smaller optical residual.
        """
        def measure(origin,axes,size):
            return self.sample(origin,axes[:,[1,0,2]]*[-1,1,1],size[::-1])
        B = R.copy()
        B[:,:2] = R[:,:2]@T.T
        old,far,missing = measure(c,R,h)
        fixed,_,_ = measure(c,R,half)
        trial,low,unknown = measure(c+R[:,:2]@d,B,half)
        if old is None or fixed is None or trial is None:
            return False
        info.update(side_mean_px=[float(x.mean()) for x in (old,fixed,trial)],
                    side_far_counts=[far,low],side_unknown_counts=[missing,unknown])
        return (low<=far and unknown<=missing and
                trial.mean()<=max(old.mean(),fixed.mean())+1.)

    def constrain(self,c,R,h,T,d,half,train,info):
        """Search between the full rigid update and the optical A/B anchor.

        Move along the width using the registered position. Progressively
        lock the other two degrees of freedom to the prior edge solution.
        Every option is exactly the same size. No holdout points are used.
        """
        offset = np.full((2,len(ARC)),np.nan)
        old,low,missing = self.sample(c,R,h,offset)
        if old is None:
            return None
        info['native_ab_before_px'] = old.tolist()
        theta = np.arctan2(T[0,1],T[0,0])
        best = None
        choices = [(theta*p,d*[1.,p],f'icp_{p:g}') for p in (1.,.5,0.)]
        choices.extend(self.anchors(offset,h,half,d[0]))
        for v,shift,method in choices:
            if (abs(v)>np.deg2rad(3.) or np.linalg.norm(shift)>12. or
                    abs(v-theta)>np.deg2rad(1.) or abs(shift[1]-d[1])>4.):
                continue
            A = np.array([[np.cos(v),np.sin(v)],[-np.sin(v),np.cos(v)]])
            B = R.copy()
            B[:,:2] = R[:,:2]@A.T
            new,far,unknown = self.sample(c+R[:,:2]@shift,B,half)
            if method=='icp_1':
                info['native_ab_proposed_px'] = new.tolist()
            if not compatible(old,new) or far>low or unknown>missing:
                continue
            # Truncated signed-distance cost combines real contour residuals
            # in mm and source pixel drift with their respective tolerances.
            q = abs((train-shift)@A.T)-half
            cost = np.minimum(abs(q.max(1)),8.).mean()/3. + (new-old).mean()
            if best is None or cost<best[0]:
                best = (cost,A,shift,method,new)
        if best is None:
            return None
        _,A,shift,method,new = best
        info.update(native_ab_after_px=new.tolist(),alignment_source=method)
        return A,shift
