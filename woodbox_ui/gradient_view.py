"""Read-only full-width diagnostic on the two fitted V59 reference edges."""
import json
import threading

import cv2
import numpy as np
from flask import abort
from woodbox import gradient_rim as fit

_slots = threading.BoundedSemaphore(2)


def wide_peaks(native, corners, normal, side):
    # Survey a 240 mm central segment. Reuse the local gradient definition,
    # but remove the depth window to show what an unconstrained peak sees.
    a,b = corners[side:side+2]
    center = (a+b)*.5
    out = center-corners.mean(0)
    length = np.linalg.norm(b-a)
    if min(length,np.linalg.norm(out))<1.:
        raise ValueError('degenerate edge')
    out /= np.linalg.norm(out)
    span = min(120.,length*.4)
    origins = center+np.linspace(-span,span,121)[:,None]*(b-a)/length
    m = fit.match(native,origins[None,:,:],out[None,:],normal,
                  np.zeros((1,121)),np.ones((1,121),bool),fit.SEARCH)
    indices = np.flatnonzero(m['candidate'][0])
    if len(indices)==0:
        return dict(samples=[],offset=None,height=None,known=0)
    pixel = m['pixel'][0,indices]
    points = native[0][pixel[:,1],pixel[:,0]].astype(float)*1000.
    valid = np.isfinite(points).all(1)&(points[:,2]>0)
    h = m['height'][0,indices]
    t = m['ray'][0,indices]
    samples = [dict(uv=uv.tolist(),xyz=q.round(2).tolist() if ok else None,
                    h=round(float(level),2) if ok else None,offset=round(float(ray),2))
               for uv,q,level,ray,ok in zip(pixel,points,h,t,valid)]
    return dict(samples=samples,known=int(valid.sum()),offset=round(float(np.median(t)),2),
                height=round(float(np.median(h[valid])),2) if valid.any() else None)


def register(app,get_frame):
    @app.get('/api/gradient/<int:n>/<int:i>/<int:box>')
    def gradient(n,i,box):
        frame=get_frame(n,i)
        doc=json.loads((frame/'result.json').read_bytes())
        row=next((b for b in doc['instances'] if b['instance_id']==f'box_{box:02}'),None)
        if doc['version']!=fit.VERSION or row is None or not row['valid_pose_6d']:
            abort(404,description='无可用的 V59 箱面')
        corners=np.asarray(row['body_corners_3d_mm'],float)
        normal=np.asarray(row['rotation_matrix'],float)[:,2]
        reg=dict(doc['registration'],source_ply=str(frame.parents[2]/'input'/frame.parent.name/(frame.name+'.ply')))
        with _slots:
            try:
                native=fit.native_frame(reg)
                return {str(s):wide_peaks(native,corners,normal,s) for s in (0,2)}
            except (OSError,ValueError,IndexError,KeyError,cv2.error) as exc:
                app.logger.warning('Gradient inspection unavailable: %s',exc)
                abort(409,description='原始 RGB 或点云不可用')
