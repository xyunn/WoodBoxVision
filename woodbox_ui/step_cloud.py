"""Measurement grid for the 11-step viewer. Read only, no new inference.

WBS1 is little-endian: magic, u32 width, height and mask count, three
float32 arrays in camera mm, u16 exported instance labels, u8 luminance,
then repeated u16 ID + original packed binary mask. A zero Z is missing.
"""
import json
import struct
import threading
import zlib

import cv2
import numpy as np
from flask import Response, abort, request

from paired_input import load_frame
from replay import read_ply

_slots=threading.BoundedSemaphore(2)


def _sample_positions(source, working):
    return cv2.resize(np.arange(source,dtype='f')[None,:],(working,1),
                      interpolation=cv2.INTER_NEAREST_EXACT).ravel().astype(int)


def payload(frame):
    result=json.loads((frame/'result.json').read_bytes())
    run,cam=frame.parents[2],frame.parent.name
    _,points,valid,rgb,reg=load_frame(run/'input'/cam/(frame.name+'.jpg'),cam)
    old=result['registration']
    if (points is None or reg['status']!='sampled_alignment_passed'
            or any(old[k]!=reg[k] for k in
                   ('source_shape','working_shape','camera','input_unit','algorithm_unit','status'))):
        raise ValueError('Unverified measurement grid')
    h,w=valid.shape
    H,W=reg['source_shape']
    n=h*w
    exported=read_ply(frame/'instances.ply')
    ix=_sample_positions(W,w)
    iy=_sample_positions(H,h)
    sy,sx=np.divmod(exported['pixel'],W)
    x=np.searchsorted(ix,sx)
    y=np.searchsorted(iy,sy)
    # Check each pixel index and XYZ. Never paint final labels on nearest
    # neighbours or use an extrapolated rectangle to assign a point.
    if (len(exported)!=result['cloud_points'] or np.any(x>=w) or np.any(y>=h)
            or not np.array_equal(ix[x],sx) or not np.array_equal(iy[y],sy)
            or not valid[y,x].all() or not np.array_equal(points[y,x],exported['xyz'])):
        raise ValueError('Point export does not match input grid')
    with np.load(run/'masks'/cam/(frame.name+'.npz'),allow_pickle=False) as masks:
        ids,bits=masks['ids'],masks['bits']
        size=(n+7)//8
        if (tuple(masks['shape'])!=(h,w) or (len(ids) and bits.dtype!=np.uint8) or len(ids)!=len(bits)
                or (len(ids) and bits.shape!=(len(ids),size))
                or {int(i) for i in ids}!={int(r['instance_id'][4:]) for r in result['instances']}):
            raise ValueError('Mask grid mismatch')
        data=bytearray(16+15*n+len(ids)*(2+size))
        struct.pack_into('<4sIII',data,0,b'WBS1',w,h,len(ids))
        points[~valid]=0
        np.ndarray((3,h,w),'<f4',data,16)[:]=points.transpose(2,0,1)
        labels=np.ndarray((h,w),'<u2',data,16+12*n)
        labels[y,x]=exported['label']
        if np.count_nonzero(labels)!=len(exported):
            raise ValueError('Duplicate export pixel')
        # Brightness is from the same sampled vertices as the XYZ arrays.
        np.ndarray((h,w),'u1',data,16+14*n)[:]=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        off=16+15*n
        for ident,packed in zip(ids,bits):
            struct.pack_into('<H',data,off,int(ident))
            data[off+2:off+2+size]=packed.tobytes()
            off+=2+size
    return data


def register(app,get_frame):
    @app.get('/api/step-cloud/<int:n>/<int:i>')
    def step_cloud(n,i):
        frame=get_frame(n,i)
        with _slots:
            try:
                data=payload(frame)
            except (OSError,IndexError,ValueError,KeyError,struct.error) as exc:
                app.logger.warning('Step cloud unavailable for %s: %s',frame,exc)
                abort(409,description='测量网格与归档点云不一致或文件缺失')
            headers={'Vary':'Accept-Encoding'}
            if request.accept_encodings['gzip']>0:
                c=zlib.compressobj(1,wbits=31)
                body=c.compress(data)+c.flush()
                headers['Content-Encoding']='gzip'
            else:
                body=bytes(data)
        return Response(body,mimetype='application/octet-stream',headers=headers)

