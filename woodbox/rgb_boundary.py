"""Visible wooden crate edges from consensus RGB contrast and organized XYZ.

The previous pose gives the sampling coordinate frame only. The winning line
is chosen before reading any depth. No pose, height or size prior can pull
the measured 3D edge back to the board. Coordinates are camera millimetres.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from metric37 import project
from woodbox.gradient_rim import native_frame

VERSION = 60
N = 121
LIMIT_MM = 20.
PITCH_MM = .5
CONTRAST_MIN = 12.
OFFSETS = np.arange(-LIMIT_MM-2.,LIMIT_MM+2.01,PITCH_MM)
COLUMNS = np.flatnonzero(abs(OFFSETS)<=LIMIT_MM)
NAMES = ('A','+X','B','-X')


def choose_edge(gray, K, origins, direction):
    """Maximise the median absolute contrast at a single shared offset."""
    rays=origins[:,None,:]+OFFSETS[None,:,None]*direction
    uv=project(rays,K)
    h,w=gray.shape
    x,y=uv.transpose(2,0,1)
    valid=(x>=0)&(x<w-1)&(y>=0)&(y<h-1)&(rays[...,2]>0)
    light=cv2.remap(gray,uv.astype('f'),None,cv2.INTER_LINEAR).astype(float)
    k=COLUMNS
    ok=valid[:,k-3]&valid[:,k+3]&valid[:,k]
    contrast=abs((light[:,k-3]+light[:,k-1]-light[:,k+1]-light[:,k+3])*.5)
    scores=np.median(np.where(ok,contrast,0.),axis=0)
    peak=int(np.argmax(scores))
    value=float(scores[peak])
    support=ok[:,peak]&(contrast[:,peak]>=CONTRAST_MIN)
    status='matched'
    if value<CONTRAST_MIN or sum(s.mean()>.4 for s in np.array_split(support,5))<3:
        status='no_contrast'
    elif peak in (0,len(scores)-1):
        status='window_limit'
    return status,float(OFFSETS[k[peak]]),value,int(support.sum())


def fit_xyz(t, xyz, valid):
    """Robust total least squares. No projection of observations onto the lid."""
    if valid.sum()<12:
        return None
    pts=xyz[valid]
    s=t[valid]
    first,last=np.percentile(s,[28,72])
    axis=np.median(pts[s>=last],0)-np.median(pts[s<=first],0)
    if np.linalg.norm(axis)<1.:
        return None
    axis/=np.linalg.norm(axis)
    center=np.median(pts,axis=0)
    for _ in range(6):
        distance=np.linalg.norm(np.cross(pts-center,axis),axis=1)
        w=1./(1.+(distance/4.)**2)**2
        if w.sum()<5.:
            return None
        center=np.average(pts,axis=0,weights=w)
        dif=pts-center
        vec=np.linalg.eigh((dif*w[:,None]).T@dif)[1][:,-1]
        axis=vec if axis@vec>=0 else -vec
    residual=np.linalg.norm(np.cross(pts-center,axis),axis=1)
    good=residual<=8.
    keep=np.zeros(len(t),bool)
    keep[valid]=good
    # Require distributed support for a single physical line. Do not merge
    # unrelated short fragments or bridge gaps when displaying/exporting.
    if (good.sum()<max(20,.55*len(pts)) or np.ptp(s[good])<.5*np.ptp(t)
            or sum(a.sum()>=3 for a in np.array_split(keep,5))<3):
        return None
    dist=(pts[good]-center)@axis
    if np.ptp(dist)<.45*np.ptp(t):
        return None
    line=center+np.array([dist.min(),dist.max()])[:,None]*axis
    return keep,line,round(float(np.percentile(residual[good],90)),3)


def intervals(keep, xyz):
    indices=np.flatnonzero(keep)
    if not len(indices):
        return []
    jump=np.linalg.norm(np.diff(xyz[indices],axis=0),axis=1)
    cuts=np.flatnonzero((np.diff(indices)!=1)|(jump>10.))+1
    return [[int(part[0]),int(part[-1])] for part in np.split(indices,cuts)]


def measure_edge(native, corners, normal, side):
    xyz,K,gray=native
    a,b=corners[side],corners[(side+1)%4]
    center=.5*(a+b)
    outward=center-corners.mean(0)
    length=np.linalg.norm(a-b)
    if min(length,np.linalg.norm(outward))<1.:
        raise ValueError('Degenerate scan frame')
    outward/=np.linalg.norm(outward)
    tangent=(b-a)/length
    span=min(120.,.4*length)
    t=np.linspace(-span,span,N)
    status,offset,contrast,support=choose_edge(gray,K,center+t[:,None]*tangent,outward)
    edge=dict(side=side,name=NAMES[side],status=status,contrast=contrast,support=support,
              offset_mm=None,height_mm=None,lateral_mm=None,uv=[],xyz=[],inliers=[],
              segments=[],line_mm=None,center_mm=None,residual_p90_mm=None)
    if status!='matched':
        return edge
    # Carry the same RGB edge out towards the corners without reselecting
    # peaks there. The central region is kept exactly as in the contrast plot.
    extra=np.arange(span+2.,length*.5-1.,2.)
    t=np.r_[-extra[::-1],t,extra]
    mid=len(t)//2
    rays=center+t[:,None]*tangent+offset*outward
    px=np.rint(project(rays,K)).astype(int)
    h,w=gray.shape
    x,y=px.T
    visible=(x>=0)&(y>=0)&(x<w)&(y<h)&(rays[:,2]>0)
    points=np.full((len(t),3),np.nan)
    points[visible]=xyz[y[visible],x[visible]].astype(float)*1000.
    valid=visible&np.isfinite(points).all(1)&(points[:,2]>0)
    central=valid&(abs(t)<=span)
    edge.update(offset_mm=offset,center_index=mid,central_valid=int(central.sum()),
                uv=[p if ok else None for p,ok in zip(px.tolist(),visible)],
                xyz=[p if ok else None for p,ok in zip(points.round(4).tolist(),valid)],
                inliers=[False]*len(t))
    if not valid.any():
        edge['status']='no_depth'
        return edge
    if central.any():
        rel=points[central]-center
        edge.update(height_mm=round(float(np.median(rel@normal)),2),
                    lateral_mm=round(float(np.median(rel@outward)),2))
    result=fit_xyz(t,points,valid)
    if result is None:
        edge['status']='fragmented'
        return edge
    keep,line,residual=result
    edge.update(inliers=keep.tolist(),segments=intervals(keep,points),
                center_mm=edge['xyz'][mid] if keep[mid] else None,
                line_mm=line.round(4).tolist(),residual_p90_mm=residual)
    return edge


def measure_box(native, row):
    corners=np.asarray(row['body_corners_3d_mm'],float)
    normal=np.asarray(row['rotation_matrix'],float)[:,2]
    if corners.shape!=(4,3) or not np.isfinite(corners).all() or not np.isfinite(normal).all():
        raise ValueError('Invalid scan frame')
    edges=[measure_edge(native,corners,normal,j) for j in range(4)]
    a,b=edges[0]['center_mm'],edges[2]['center_mm']
    span=None if a is None or b is None else round(float(np.linalg.norm(np.subtract(a,b))),2)
    return dict(edges=edges,ab_mm=span,grasp_ready=False)


def measure_frame(frame_dir):
    root=Path(frame_dir)
    doc=json.loads((root/'result.json').read_bytes())
    reg=doc['registration']
    if reg['camera']!=root.parent.name or doc['frame']!=root.name:
        raise ValueError('RGB / XYZ frame mismatch')
    folder=root.parents[2]/'input'/reg['camera']
    ply=folder/(root.name+'.ply')
    if not ply.samefile(reg['source_ply']):
        raise ValueError('PLY differs from the registered source')
    rows=[r for r in doc['instances'] if r['valid_pose_6d']]
    native=native_frame(dict(reg,source_ply=str(ply))) if rows else None
    return dict(version=VERSION,source_version=doc['version'],frame=root.name,camera=reg['camera'],
                units='mm',space='PLY camera',source_shape=reg['source_shape'],
                boxes={r['instance_id']:measure_box(native,r) for r in rows})
