"""Replay the archived masks through the geometry version pinned to each result."""
import json,os,threading
from pathlib import Path
import cv2
import numpy as np
from paired_input import load_frame
from probe import fit_projection
from fit37 import fit,resolve,fail
from screen37 import blocked
from metric37 import VERTEX

OUT=Path(__file__).resolve().parents[1]/'experiments'/'analysis_1'
_locks=[threading.Lock() for i in range(12)]
_slots=threading.BoundedSemaphore(3)

def anchor(x,y):
    if not len(x):return None
    x,y=np.asarray(x),np.asarray(y)
    k=((x-x.mean())**2+(y-y.mean())**2).argmin()
    return [int(x[k]),int(y[k])]

def read_ply(p):
    with p.open('rb') as f:
        for _ in range(32):
            if f.readline(512)==b'end_header\n':return np.fromfile(f,dtype=VERTEX)
    raise ValueError('Invalid instance PLY')

def project_cloud(xyz,v,pts,extra=()):
    h,w=v.shape
    rx,ry=np.deg2rad([17,-16])
    c,s=np.cos,np.sin
    R=np.float32([[c(ry),0,s(ry)],[0,1,0],[-s(ry),0,c(ry)]])@np.float32([[1,0,0],[0,c(rx),-s(rx)],[0,s(rx),c(rx)]])
    bg=xyz[::2,::2][v[::2,::2]]@R
    low,high=np.percentile(bg[:,:2],[1,99],axis=0)
    if len(extra):
        ext=(np.float32(extra)@R)[:,:2]
        low=np.minimum(low,ext.min(0));high=np.maximum(high,ext.max(0))
    # Fit the observed field of view, including rejected candidates.
    scale=.935*np.min(np.array([w,h])/np.maximum(high-low,1))
    offset=np.array([w,h])/2-(low+high)*scale/2
    def uv(q):return np.rint(q[...,:2]*scale+offset).astype(np.int32)
    def pixels(q):
        x,y=uv(q).T
        return x,y,(x>=0)&(y>=0)&(x<w)&(y<h)
    image=np.full((h,w,3),(26,24,23),'u1')
    x,y,good=pixels(bg)
    image[y[good],x[good]]=(98,93,89)
    if len(pts):
        q=pts['xyz']@R
        x,y,good=pixels(q)
        order=np.argsort(-q[:,2]);order=order[good[order]]
        light=np.clip(.48+pts['original'].mean(1)/260,.55,1.16)
        image[y[order],x[order]]=np.clip(pts['rgb'][order,::-1]*light[order,None],0,255).astype('u1')
    return image,lambda a:uv(np.float32(a)@R),pixels,R

def build(d,out):
    out.mkdir(parents=True,exist_ok=True)
    r=json.loads((d/'result.json').read_bytes())
    run=d.parents[2];cam=d.parent.name
    joint = r['version'] in (40,41,42,43,44,45,47,49,50,52,53,54,55,56,57,58,59,60)
    field = r.get('geometry_version', r['version']) == 38
    if field:
        from woodbox.field_geometry import fit_candidate, finish
    fitter = fit_candidate if field else fit
    p=run/'input'/cam/(d.name+'.jpg')
    im,xyz,v,_,reg=load_frame(p,cam)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    K,pr=fit_projection(xyz,v)
    if K is None:raise ValueError('点云投影校验未通过')
    pts=read_ply(d/'instances.ply')
    # Include a real point of each candidate even if it falls outside the 1–99% view.
    extra=[]
    archive=run/'masks'/cam/(d.name+'.npz')
    with np.load(archive) as cache:
        for bits in cache['bits']:
            flat=np.flatnonzero(np.unpackbits(bits,count=v.size).reshape(v.shape)&v)
            if flat.size:extra.append(xyz.reshape(-1,3)[flat[len(flat)//2]])
    img,uv,pixels,R=project_cloud(xyz,v,pts,extra)
    ranges=np.percentile(xyz[...,2][v],[2,98])
    depth=np.zeros(v.shape,'u1')
    depth[v]=np.clip((xyz[...,2][v]-ranges[0])*255/max(1,np.ptp(ranges)),0,255).astype('u1')
    colored=cv2.applyColorMap(255-depth,cv2.COLORMAP_VIRIDIS)
    colored[~v]=[21,21,21]
    data=dict(projection=pr,valid=int(v.sum()),total=v.size,range_mm=ranges.tolist(),boxes={})
    boxes=data['boxes'];rows=[]
    original={q['instance_id']:q for q in r['instances']}
    with np.load(run/'masks'/cam/(d.name+'.npz')) as z:
        assert tuple(z['shape'])==v.shape
        for idx,bits in zip(z['ids'],z['bits']):
            ident='box_%02d'%idx
            mask=np.unpackbits(bits,count=v.size).reshape(v.shape)
            y,x=np.nonzero(mask)
            known=v[y,x]; yv,xv=y[known],x[known]
            xx,yy,visible=pixels(xyz[yv,xv]@R)
            cloud_anchor=anchor(xx[visible],yy[visible])
            # Actual material points, never a synthetic 3D box for rejected masks.
            q=original[ident]
            if q['valid_pose_6d']:
                published=pts[pts['label']==idx]
                xq,yq,good=pixels(published['xyz']@R)
                cloud_anchor=anchor(xq[good],yq[good]) or cloud_anchor
            a=boxes[ident]=dict(rgb=anchor(x,y),cloud=cloud_anchor,known=len(xv),area=len(x),
                visible=int(visible.sum()),reason=q['failure_reason'])
            if len(xv):
                a['depth_mm']=np.percentile(xyz[yv,xv,2],[5,50,95]).tolist()
            if q['valid_pose_6d']:
                a['cloud_quad']=uv(q['body_corners_3d_mm']).tolist()
                a['cloud_refs']=uv([t['camera_mm'] for t in q['observed_width_edge_centers']]).tolist()
            else:
                # A small thumbnail of the mask's real projected points for context.
                dots=np.zeros(v.shape,'u1')
                dots[yy[visible],xx[visible]]=1
                dots=cv2.morphologyEx(dots,cv2.MORPH_CLOSE,np.ones((5,5),'u1'))
                a['cloud_paths']=[cv2.approxPolyDP(cnt,2,True).reshape(-1,2).tolist()
                    for cnt in sorted(cv2.findContours(dots,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],
                                      key=cv2.contourArea,reverse=True)[:6] if cv2.contourArea(cnt)>12]
            observation=dict(mask=mask,confidence=q['confidence'],instance_id=ident)
            row=observation if joint else fitter(observation,gray,xyz,v,K,audit=a)
            rows.append(row)
    assert set(boxes)==set(original)
    if r['version'] in (45,47,49,50,52,53,54,55,56,57,58,59,60):
        # Re-evaluate the original SAM3 candidates; the final mask cache alone
        # cannot explain the original rejection or verify the subtracted pixels.
        from woodbox.mask_recovery import replay
        locator=None
        if r['version'] in (50,52,53,54,55,56,57,58,59,60):
            if r['version'] in (55,56,57,58,59,60):
                if r['version']==60:
                    from woodbox.visible_pipeline import frame_locator
                elif r['version']==59:
                    from woodbox.gradient_rim import frame_locator
                elif r['version']==58:
                    from woodbox.rgb_first import frame_locator
                elif r['version']==57:
                    from woodbox.dense_plane import frame_locator
                elif r['version']==56:
                    from woodbox.section_rim import frame_locator
                else:
                    from woodbox.direct_rim import frame_locator
                locator=frame_locator(reg)
            elif r['version']==54:
                from woodbox.flex_rim import localize as locator
            elif r['version']==53:
                from woodbox.hybrid_rim import localize as locator
            else:
                from woodbox.template_first import localize as locator
        resolved=replay(run,cam,d.name,rows,gray,xyz,v,K,audits=boxes,locator=locator)
        if r['version']==49:
            from woodbox.contour_fit import check_results
            resolved=check_results(resolved,reg,rows,gray,xyz,v,K,boxes)
            for row in resolved:
                if original[row['instance_id']].get('registration_fit')!=row.get('registration_fit'):
                    raise ValueError('轮廓配准重放不一致 '+row['instance_id'])
        if r['version'] in (47,50,52,53,54,55,56,57,58,59,60):
            if r['version'] in (50,52,53,54,55,56,57,58,59,60):
                from woodbox.template_first import check_results
            else:
                from woodbox.depth_completeness import check_results
            resolved=check_results(resolved,reg,boxes)
            if r['version'] in (50,52,53,54,55,56,57,58,59,60):
                for row in resolved:
                    saved=original[row['instance_id']]
                    for field in ('template_fit','reference_depth'):
                        if saved.get(field)!=row.get(field):
                            raise ValueError('板面拟合回放不一致 '+row['instance_id']+' '+field)
        if r['version'] in (47,49,50,52,53,54,55,56,57,58,59,60):
            for row in resolved:
                if original[row['instance_id']].get('depth_check')!=row.get('depth_check'):
                    raise ValueError('板面缺测数据重放不一致 '+row['instance_id'])
        if len(resolved)!=len(original) or {t['instance_id'] for t in resolved}!=set(original):
            raise ValueError('消歧重放候选编号不一致')
    elif joint:
        if r['version']==44:
            from woodbox.boundary_fit import localize
        elif r['version']==43:
            from woodbox.geometry_guard import localize
        elif r['version']==42:
            from woodbox.visibility import localize
        elif r['version']==41:
            from woodbox.size_fit import localize
        else:
            from woodbox.edge_occlusion import localize
        resolved=localize(rows,gray,xyz,v,K,audits=boxes)
    else:
        resolved = finish(rows,xyz,v,boxes) if field else resolve(rows,audits=boxes)
    for t in resolved:
        key=t['instance_id'];a=boxes[key];q=original[key]
        if not (field or joint) and t['valid_pose_6d'] and blocked(t,xyz,v,a):t=fail(t,'foreground_occlusion')
        if any(q[k]!=t[k] for k in ['failure_reason','valid_pose_6d','valid_grasp_reference','grasp_ready']):
            raise ValueError('重放结果与原结果不一致 '+key)
        if r['version'] in (41,42,43,44,45,47,49,50,52,53,54,55,56,57,58,59,60) and t['valid_pose_6d']:
            for k in ('model_width_length_mm','measured_width_length_mm','body_corners_3d_mm','body_corners'):
                if not np.allclose(t[k],q[k],rtol=1e-8,atol=1e-5):
                    raise ValueError('板面约束重放不一致 '+key)
            if not np.allclose([x['camera_mm'] for x in t['grasp_references']],
                               [x['camera_mm'] for x in q['grasp_references']],rtol=1e-8,atol=1e-5):
                raise ValueError('抓取参考点重放不一致 '+key)
        if t['valid_pose_6d'] and not np.allclose(t['transformation_matrix'],q['transformation_matrix'],atol=1e-5):
            raise ValueError('位姿重放不一致 '+key)
    for name,x in [('cloud',img),('depth',colored)]:
        if not cv2.imwrite(str(out/(name+'.jpg')),x,[1,90]):raise OSError('写入分析图失败')
    temp=out/'audit.tmp'
    temp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
    temp.replace(out/'audit.json')
    return data

def ensure(d,refresh=False):
    out=OUT/d.parents[2].name/d.parent.name/d.name
    with _locks[hash(d)%len(_locks)]:
        if refresh or not (out/'audit.json').is_file():
            with _slots:build(d,out)
    return out

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    cv2.setNumThreads(1)
    def one(d):
        try:ensure(d,True);return 1
        except Exception:
            import traceback
            print(d,flush=True);traceback.print_exc();return 0
    frames=sorted(p.parent for p in (OUT.parent/'ui_24/frames').glob('*/*/result.json'))
    with ProcessPoolExecutor(5) as pool:
        ok=0
        for i,x in enumerate(pool.map(one,frames),1):
            ok+=x
            if i%50==0 or i==len(frames):print(i,ok,flush=True)

