from fit37 import HEIGHT,np,cv2
def blocked(r,xyz,valid,audit=None,*,components=None):
    q=np.float32(r['body_corners'])
    center=np.mean(r['body_corners_3d_mm'],0)
    n=np.array(r['rotation_matrix'])[:,2]
    x,y,w,h=cv2.boundingRect(q)
    sub=np.s_[y:y+h,x:x+w]
    inside=cv2.fillConvexPoly(np.zeros((h,w),'u1'),np.int32(np.rint(q-[x,y])),1)
    inside=cv2.erode(inside,np.ones((5,5),'u1'),borderValue=0)
    fg=(inside>0)&valid[sub]&(((xyz[sub]-center)@n)>max(42.,.30*HEIGHT))
    if audit is not None:audit['foreground']=float(fg.mean())
    if 'model_width_length_mm' in r:
        if not fg.any():
            if audit is not None:audit['occlusion']=0.
            return False
    elif fg.mean()<.003:return False
    _,labels,regions,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(fg.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1')))
    if components is not None:
        components.update(x=x,y=y,inside=int(inside.sum()),fg=fg,labels=labels,areas=regions[:,4])
    if audit is not None:audit['occlusion']=float(regions[1:,4].max()/inside.sum()) if len(regions)>1 else 0.
    return bool(len(regions)>1 and regions[1:,4].max()>.012*inside.sum())
