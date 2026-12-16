"""V37. Metric face recovery with joint opposite-side scoring; no part detector."""
from probe import estimate,project,np,cv2
from metric37 import _euler,_angles
WIDTH,LENGTH,HEIGHT=340.,390.,150.
ANGLES=np.arange(-6,6.1,.5)
T=np.arange(-104.,85.,2)
SIGNS=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])

def fail(o,why):
    return dict(instance_id=o['instance_id'],confidence=o['confidence'],valid_pose_6d=False,
                valid_grasp_reference=False,grasp_ready=False,failure_reason=why)

def edge(c,B,j,sign,gray,xyz,valid,K,mask,debug=None,adjust=None):
    # Tangents use the central 78% to avoid confusing the endpoints with side walls.
    span=(WIDTH,LENGTH)
    a=np.linspace(-.39,.39,49)*span[1-j]
    b=span[j]*.5+T
    u=c+B[:,1-j]*a[:,None]
    grid=u[:,None,:]+sign*b[None,:,None]*B[:,j]
    xy=project(grid,K)
    xx,yy=np.rint(xy).astype(int).transpose(2,0,1)
    h,w=gray.shape
    live=(xx>=1)&(xx<w-1)&(yy>=1)&(yy<h-1)
    xx=xx.clip(0,w-1);yy=yy.clip(0,h-1)
    valid=valid[yy,xx]&live
    z=(xyz[yy,xx]-c)@B[:,2]
    board=valid&(abs(z)<10)
    owned=mask[yy,xx]>0
    material=board&owned
    g=cv2.remap(gray,xy.astype('f'),None,cv2.INTER_LINEAR).astype('f')
    # Score measured transitions, not the extent of an ideal rectangle.
    shift=lambda f,n:np.roll(f,-n,1)
    inside=sum(shift(material,-i).astype('f') for i in (3,6,9,12,15))/5
    outside=sum(shift(valid&(z<-11),i).astype('f') for i in (2,4,6))/3
    exitmask=(shift(owned,-4)&~shift(owned,4)).astype('f')
    optical=np.maximum(abs(shift(g,1)-shift(g,-1)),.7*abs(shift(g,2)-shift(g,-2)))
    optical=np.clip((optical-5)/38,0,1)
    fall=valid&shift(valid,3)&shift(valid,-3)&(shift(z,-3)-shift(z,3)>9)
    peak=(.45*optical+.19*outside+.16*exitmask+.12*fall+.08*inside)
    support=(inside>=.4)&((optical>.19)|(fall&(outside>.3))|(exitmask.astype(bool)&(outside>.3)))
    if adjust is not None:
        peak,support=adjust(peak,support,material,valid,z,exitmask,inside,optical)
    peak*=np.minimum(1,inside*1.55)*live*shift(live,3)
    peak[:, :15]=0;peak[:,-7:]=0
    # For each in-plane rotation evaluate a family of parallel lines.
    shiftidx=np.rint(np.tan(np.deg2rad(ANGLES))[:,None]*a/2*(2*j-1)*sign).astype(int)
    off=np.arange(15,len(T)-7)
    idx=(off[None,None,:]+shiftidx[:,:,None]).clip(0,len(T)-1)
    inds=np.arange(len(a))[None,:,None],idx
    vals=peak[inds];v=support[inds]&(vals>.13)
    coverage=v.mean(1)
    sectors=np.stack([p.mean(1) for p in np.array_split(v,5,axis=1)])
    score=vals.mean(1)+.20*coverage
    score[(coverage<.35)|((sectors>.25).sum(0)<3)]=-10
    if debug is not None:
        debug.append((xy,idx,v,peak))
    return score,coverage,b[off]

def pair(e1,e2,size):
    a,_,d=e1;b,_,_=e2
    span=d[:,None]+d
    center=(d-d[:,None])/2
    # Saturate the prior for an exposed patch. Never stretch past a measured exit.
    penalty=.22*np.minimum(abs(span-size)/(size*.065),1.45)+.08*abs(center)/28
    invalid=(span<size*(.90 if size==WIDTH else .915))|(span>size*1.07)|(abs(center)>39)
    score=a[:,:,None]+b[:,None,:]-penalty
    score[:,invalid]=-25
    best=score.reshape(len(ANGLES),-1).argmax(1)
    i,j=np.unravel_index(best,span.shape)
    return score[np.arange(len(i)),i,j],i,j

def fit(o,gray,xyz,valid,K,audit=None):
    m=o['mask']
    seed=estimate(m,xyz,valid,K,audit)
    if seed is None:return fail(o,'insufficient_plane')
    return fit_seed(o,gray,xyz,valid,K,seed,audit)


def fit_seed(o,gray,xyz,valid,K,seed,audit=None,adjust=None,*,model_fit=None,seed_limits=None,min_spread=.68*WIDTH,span_limits=None):
    """Use a measured plane seed with the same four-side and reference checks."""
    m=o['mask']
    c,B,size,noise,spread=seed
    if audit is not None:
        audit.update(seed_size=size.tolist(),spread=spread.tolist(),facing=float((-c@B[:,2])/np.linalg.norm(c)),
                     initial=project(c+(SIGNS*size*.5)@B[:,:2].T,K).round(2).tolist())
    if seed_limits is None:
        seed_limits=((WIDTH*.81,WIDTH*1.28),(LENGTH*.77,LENGTH*1.44))
    elif audit is not None:
        audit.update(seed_limits_mm=seed_limits, min_spread_mm=min_spread)
    if span_limits is not None:
        if audit is not None:audit['span_limits_mm']=span_limits
        if not all(lo < sz < hi for (lo,hi),sz in zip(span_limits,sorted(spread))):
            return fail(o,'mask_size_or_truncation')
    if not (all(lo < sz < hi for (lo,hi),sz in zip(seed_limits,size)) and min(spread)>min_spread):
        return fail(o,'mask_size_or_truncation')
    if noise>4. or (-c@B[:,2])/np.linalg.norm(c)<.48:return fail(o,'unreliable_plane')
    debug=[] if audit is not None else None
    E=[edge(c,B,j,s,gray,xyz,valid,K,m,debug,adjust) for j in (0,1) for s in (-1,1)]
    pairs=[pair(*E[:2],WIDTH),pair(*E[2:],LENGTH)]
    score=pairs[0][0]+pairs[1][0]-.005*abs(ANGLES)
    k=score.argmax()
    ids=[v[k] for pair_ in pairs for v in pair_[1:]]
    if model_fit is not None:
        score,ids,translation,model,info=model_fit(E,score,ids)
        k=score.argmax()
    if audit is not None:
        audit.update(angle=float(ANGLES[k]),joint_score=float(score[k]),scan=[],
                     angle_scores=score.round(5).tolist())
        for i,(xy,idx,supported,peak) in enumerate(debug):
            rows=np.arange(len(xy))
            cols=idx[k,:,ids[i]]
            audit['scan'].append(dict(samples=xy[rows,cols].round().astype(int).tolist(),
                support=supported[k,:,ids[i]].astype(int).tolist(),
                strength=peak[rows,cols].round(3).tolist(),
                sectors=[int(t.sum()) for t in np.array_split(supported[k,:,ids[i]],5)],
                admissible=bool(E[i][0][k,ids[i]]>-9)))
    if score[k]<1.05:return fail(o,'insufficient_four_edges')
    distances=np.array([e[2][i] for e,i in zip(E,ids)]).reshape(2,2)
    supports=np.array([e[1][k,i] for e,i in zip(E,ids)])
    a=np.deg2rad(ANGLES[k])
    X,Y,N=B.T
    R=np.stack([X*np.cos(a)+Y*np.sin(a),Y*np.cos(a)-X*np.sin(a),N],axis=1)
    dims=distances.sum(1)*np.cos(a)
    if model_fit is None:
        translation=(distances[:,1]-distances[:,0])*.5*np.cos(a)
        model=dims
    elif audit is not None:
        audit['size_fit']=info
    center=c+R[:,:2]@translation
    return evaluate_face(o,xyz,valid,K,center,R,model,dims,supports,score[k],
                         None if model_fit is None else info,audit)


def evaluate_face(o,xyz,valid,K,center,R,model,dims,supports,quality,info,audit=None,*,fitted_probes=False):
    """Recompute all material checks, transforms and references for the supplied rectangle."""
    m=o['mask']
    N=R[:,2]
    p=center+(SIGNS*model*.5)@R[:,:2].T
    q=project(p,K)
    if audit is not None:audit.update(quad=q.tolist(),dims=dims.tolist())
    h,w=m.shape
    if (q<1).any() or (q>np.array([w-2,h-2])).any():return fail(o,'clipped')
    uv=np.stack(np.meshgrid(np.linspace(-.46,.46,39),np.linspace(-.46,.46,49)),-1)
    x,y=np.rint(project(center+(uv*model)@R[:,:2].T,K)).astype(int).transpose(2,0,1)
    z=(xyz[y,x]-center)@N
    known=valid[y,x]
    owned=m[y,x]>0
    on=known&owned&(abs(z)<10)
    # Allow raised surface structure without requiring any specific count or orientation.
    material=known&owned&(z>=-12)&(z<=38)
    if audit is not None:
        audit.update(owned=float(owned.mean()),on=float(on.mean()),material=float(material.mean()),
                     sections=[float(t.mean()) for t in np.array_split(material,5)],
                     mixed=float((known&((z>42)|(z<-35))).mean()),
                     grid=np.where(material[::3,::3],2,np.where(known[::3,::3],1,0)).tolist(),
                     grid_xy=np.stack([x[::3,::3],y[::3,::3]],axis=-1).tolist())
    if owned.mean()<.84 or on.mean()<.43 or material.mean()<.67 or min(t.mean() for t in np.array_split(material,5))<.36:
        return fail(o,'incomplete_face_coverage')
    if (known&((z>42)|(z<-35))).mean()>.09:return fail(o,'mixed_depth')
    okwidth=abs(dims[0]-WIDTH)<=.065*WIDTH
    oklength=abs(dims[1]-LENGTH)<=.05*LENGTH
    if not okwidth or dims[1]<1.06*dims[0]:return fail(o,'width_or_orientation_uncertain')
    refs=[]
    for i,s in [(0,1),(2,-1)]:
        point=(p[i]+p[i+1])/2
        inward=s*R[:,1]
        probes=point+np.linspace(-20,20,13)[:,None,None]*R[:,0]+np.array([4,8,12,16,20])[None,:,None]*inward
        x,y=np.rint(project(probes,K)).astype(int).transpose(2,0,1)
        support=valid[y,x]&(m[y,x]>0)&(abs((xyz[y,x]-center)@N)<=9)
        refs.append(dict(edge_index=i,camera_mm=point.tolist(),pixel=project(point,K).tolist(),
                   inward_camera=inward.tolist(),backing=float(support.mean()),**_angles(inward)))
    # A second test samples the whole end, in addition to the centre probes.
    probe_width,probe_length = model if fitted_probes else (WIDTH,LENGTH)
    nominal=[]
    for side in [-1,1]:
        end=center+side*R[:,1]*(probe_length/2)
        probes=end+np.linspace(-.36,.36,31)[:,None,None]*probe_width*R[:,0]-side*np.arange(4,25,4)[None,:,None]*R[:,1]
        x,y=np.rint(project(probes,K)).astype(int).transpose(2,0,1)
        live=(x>=0)&(x<w)&(y>=0)&(y<h)
        x=x.clip(0,w-1);y=y.clip(0,h-1)
        ok=live&valid[y,x]&(m[y,x]>0)&(abs((xyz[y,x]-center)@N)<=10)
        nominal.append(dict(camera_mm=end.tolist(),pixel=project(end,K).tolist(),
                       backing=float(ok.mean()),visible=float(live.mean())))
    width_consistent=abs(dims[0]-WIDTH)<=.05*WIDTH
    confirmed=width_consistent and min(pt['backing'] for pt in nominal)>=.55 and oklength and min(r['backing'] for r in refs)>=.60 and min(supports[2:])>=.5
    mat=np.eye(4);mat[:3,:3]=R;mat[:3,3]=center
    extra={} if info is None else dict(model_width_length_mm=model.tolist(),size_fit=info)
    extra['fitted_end_probes' if fitted_probes else 'nominal_end_probes']=nominal
    return dict(instance_id=o['instance_id'],confidence=o['confidence'],valid_pose_6d=True,**extra,
        body_corners=q.tolist(),body_corners_3d_mm=p.tolist(),rotation_matrix=R.tolist(),
        transformation_matrix=mat.tolist(),pose_6d=dict(zip(['x','y','z','rx','ry','rz'],[*center,*_euler(R)])),
        symmetry_180_deg=True,measured_width_length_mm=dims.tolist(),edge_support=supports[[2,1,3,0]].tolist(),
        score=float(quality),size_consistent=bool(width_consistent and oklength),valid_grasp_reference=bool(confirmed),grasp_ready=False,
        grasp_references=refs if confirmed else [],grasp_reference_edge_indices=[0,2] if confirmed else [],
        observed_width_edge_centers=refs,
        failure_reason=None if confirmed else ('width_unconfirmed' if not width_consistent else 'length_unconfirmed' if not oklength else 'edge_backing_unconfirmed'))

def resolve(rows,audits=None):
    keep=[]; accepted_ids=[]
    for i in sorted([j for j,r in enumerate(rows) if r['valid_pose_6d']],key=lambda j:-rows[j]['score']):
        p=np.float32(rows[i]['body_corners'])
        if audits is not None:
            checks=[(cv2.intersectConvexConvex(p,q)[0]/min(cv2.contourArea(p),cv2.contourArea(q)),name)
                    for q,name in zip(keep,accepted_ids)]
            audits[rows[i]['instance_id']]['overlap']=max(checks,default=(0,None))
        if any(cv2.intersectConvexConvex(p,q)[0]>.025*min(cv2.contourArea(p),cv2.contourArea(q)) for q in keep):
            rows[i]=fail(rows[i],'overlapping_faces')
        else:keep.append(p);accepted_ids.append(rows[i]["instance_id"])
    return rows
