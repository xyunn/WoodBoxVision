"""Export original measurements on the V37 working grid. No synthetic face samples."""
from run37 import *
from metric37 import PALETTE,VERTEX,identify,save_cloud
def caption(img,s,p,size=.65,col=(255,255,255)):
    for color,w in [((12,17,20),5),(col,2)]:
        cv2.putText(img,s,tuple(p),cv2.FONT_HERSHEY_SIMPLEX,size,color,w,cv2.LINE_AA)

def draw(im,q,ref,ident,ok):
    q=np.rint(q).astype('i')
    cv2.polylines(im,[q],True,(40,218,95),1,cv2.LINE_AA)
    for j in (0,2):
        a,b=q[j],q[j+1]
        cv2.line(im,a,b,(245,113,22) if ok else (10,177,252),1,cv2.LINE_AA)
        if not ref:continue
        p=ref[j//2]
        cv2.circle(im,tuple(np.rint(p).astype('i')),3,(30,45,255) if ok else (0,208,255),-1 if ok else 1,cv2.LINE_AA)
    caption(im,ident[4:],np.int32(q.mean(0))+[-14,6],.60)

def export(d, *, prepared=None, observations=None):
    a=json.loads((d/'result.json').read_text())
    c=a['registration']['camera'];p=Path(a['image'])
    im,xyz,v,rgb,reg=prepared if prepared is not None else load_frame(p,c)
    if prepared is not None:
        assert reg['source_ply'] == str(p.with_suffix('.ply').resolve())
        im = im.copy()
    assert reg['source_shape']==a['registration']['source_shape'] and reg['status']=='sampled_alignment_passed'
    h,w=v.shape
    rows=[r for r in a['instances'] if r['valid_pose_6d']]
    def marks(row):
        if a['version'] in (44,45,47,49,50,52,53,54,55,56,57,58,59,60):
            return row['grasp_references']
        return row['observed_width_edge_centers']
    labels=np.zeros((h,w),'i')
    masks={o['instance_id']:o['mask'] for o in (read(c,p) if observations is None else observations)}
    lut=np.zeros((1+max([0]+[identify(r) for r in rows]),3),'u1')
    for i,r in enumerate(rows):
        key=identify(r);lut[key]=PALETTE[i%len(PALETTE)]
        q=np.array(r['body_corners'])
        inside=cv2.fillConvexPoly(np.zeros((h,w),'u1'),np.rint(q).astype('i'),1)
        ys,xs=np.nonzero(v&(inside>0)&(masks[r['instance_id']]>0))
        R=np.array(r['rotation_matrix'])
        center=np.mean(r['body_corners_3d_mm'],0)
        z=(xyz[ys,xs]-center)@R
        keep=(abs(z[:,:2])<=np.array(r.get('model_width_length_mm',r['measured_width_length_mm']))*.5).all(1)&(z[:,2]>=-12)&(z[:,2]<=38)
        y,x=ys[keep],xs[keep]
        labels[y,x]=np.where(labels[y,x]==0,key,-1)
        draw(im,q,[t['pixel'] for t in marks(r)],r['instance_id'],r['valid_grasp_reference'])
    y,x=np.nonzero(labels>0)
    data=np.empty(len(x),VERTEX)
    data['xyz']=xyz[y,x];data['label']=labels[y,x];data['rgb']=lut[labels[y,x]];data['original']=rgb[y,x]
    H,W=reg['source_shape']
    ix=cv2.resize(np.arange(W,dtype='f')[None,:],(w,1),interpolation=cv2.INTER_NEAREST_EXACT).ravel().astype(int)
    iy=cv2.resize(np.arange(H,dtype='f')[:,None],(1,h),interpolation=cv2.INTER_NEAREST_EXACT).ravel().astype(int)
    data['pixel']=iy[y]*W+ix[x]
    assert set(data['label'])=={identify(r) for r in rows}
    save_cloud(d/'instances.ply',data)
    counts=np.bincount(data['label'])
    for r in rows:r.update(points=int(counts[identify(r)]),color_rgb=lut[identify(r)].tolist())
    a['cloud_points']=len(data)
    (d/'result.json').write_text(json.dumps(a,allow_nan=False))
    view=np.full_like(im,(26,21,17))
    bg=xyz[::2,::2][v[::2,::2]]
    ax,ay=np.deg2rad([17,-16])
    co,s=np.cos,np.sin
    R=np.float32([[co(ay),0,s(ay)],[0,1,0],[-s(ay),0,co(ay)]])@np.float32([[1,0,0],[0,co(ax),-s(ax)],[0,s(ax),co(ax)]])
    proj=bg@R
    low,high=np.percentile(proj[:,:2],[4,96],axis=0)
    if rows:
        corners=np.float32([r['body_corners_3d_mm'] for r in rows]).reshape(-1,3)@R
        low=np.minimum(low,corners[:,:2].min(0));high=np.maximum(high,corners[:,:2].max(0))
    scale=.93*min(np.array([w,h])/np.maximum(high-low,1))
    offset=np.array([w,h])/2-(low+high)*scale/2
    def uv(p):return np.rint(p[...,:2]*scale+offset).astype(np.int32)
    def paint(points,colors):
        xy=uv(points)
        x,y=xy.T
        use=(x>=0)&(x<w)&(y>=0)&(y<h)
        view[y[use],x[use]]=colors[use]
    paint(proj,np.full((len(bg),3),(79,71,64),np.uint8))
    if len(data):
        pts=data['xyz']@R
        shading=np.clip(.48+data['original'].mean(1)/260,.55,1.16)
        colors=np.clip(data['rgb'][:,::-1]*shading[:,None],0,255).astype('u1')
        order=np.argsort(-pts[:,2])
        paint(pts[order],colors[order])
    for r in rows:
        draw(view,uv(np.float32(r['body_corners_3d_mm'])@R),[uv(np.float32(t['camera_mm'])@R) for t in marks(r)],r['instance_id'],r['valid_grasp_reference'])
    combo=np.vstack([np.full((62,w*2,3),(26,21,17),np.uint8),np.hstack([im,view])])
    caption(combo,f"V{a['version']}  /  {c}  {p.stem}   /   {len(rows)} visible faces",(22,42),.85)
    caption(combo,"PLY   /   blue: reference pair   /   amber: review",(w+18,42),.81)
    for name,x in [('final_result.jpg',im),('ply_overlay.jpg',view),('comparison.jpg',combo)]:
        assert cv2.imwrite(str(d/name),x,[1,92])
    return len(data)

if __name__=='__main__':
    cv2.setNumThreads(1)
    dst=HERE/sys.argv[1]
    paths=sorted(dst.glob('frames/*/*/result.json'))
    total=0
    with ProcessPoolExecutor(5) as pool:
        for i,n in enumerate(pool.map(export,[p.parent for p in paths]),1):
            total+=n
            if i%50==0 or i==len(paths):print(i,total,flush=True)
