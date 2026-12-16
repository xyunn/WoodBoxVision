from detect37 import *
from metric37 import _plane, project, plane_points, _fit_projection as fit_projection
def estimate(mask,xyz,valid,K,audit=None):
    x,y,w,h=cv2.boundingRect(mask)
    if audit is not None:audit['bbox']=[x,y,w,h]
    if min(w,h)<42:return
    stride=max(1,round(min(w,h)/65))
    roi=np.s_[y:y+h:stride,x:x+w:stride]
    inner=cv2.erode(mask[roi],np.ones((5,5),np.uint8),borderValue=0)>0
    pts=xyz[roi][inner&valid[roi]].astype(float)
    if audit is not None:
        yy,xx=np.nonzero(inner&valid[roi])
        step=max(1,(len(xx)+399)//400)
        audit.update(stride=stride,sample_points=len(pts),interior=int(inner.sum()),
                     samples=np.stack([x+xx*stride,y+yy*stride],1)[::step].tolist())
    if len(pts)<120:return
    plane=_plane(pts,audit)
    if plane is None:return
    n,d,noise=plane
    b=np.cross(n,[0,1,0]);b/=np.linalg.norm(b)
    A=np.stack([b,np.cross(n,b)])
    q=np.vstack(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]).reshape(-1,2)
    if len(q)<4:return
    xyzq=plane_points(q,K,n,d)
    if audit is not None:
        bad=~np.isfinite(xyzq).all(axis=1) | (xyzq[:,2]<=0)
        audit.update(projection_invalid_count=int(bad.sum()),projection_count=len(xyzq))
    if not np.isfinite(xyzq).all() or (xyzq[:,2]<=0).any():return
    m=xyzq@A.T
    box=cv2.boxPoints(cv2.minAreaRect(m.astype('f')))@A-d*n
    v=np.roll(box,-1,0)-box
    lens=np.linalg.norm(v,axis=1)
    if audit is not None:audit['initial_short_mm']=float(min(lens))
    if min(lens)<40:return
    a=v[lens.argmin()]/lens.min()
    if a[np.argmax(abs(a))]<0:a*=-1
    B=np.stack([a,np.cross(n,a),n],1)
    c=box.mean(0)
    good=pts[abs(pts@n+d)<max(7,noise*4)]
    return c,B,np.sort(lens[:2]),noise,np.ptp((good-c)@B,axis=0)[:2]
