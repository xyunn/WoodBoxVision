"""V60 edge data and original-pixel, inlier-only PLY exports."""
import json
import threading
from functools import lru_cache

import cv2
from flask import Response, abort, jsonify

from woodbox.rgb_boundary import measure_frame, VERSION

_slots=threading.BoundedSemaphore(2)


def boundary_ply(box):
    rows=[]
    for e in box['edges']:
        if e['status']!='matched':
            continue
        for pt,uv,keep in zip(e['xyz'],e['uv'],e['inliers'],strict=True):
            if keep:
                rows.append(' '.join(map(str,[*pt,e['side'],*uv])))
    if not rows:
        abort(404,description='无匹配的三维边缘点')
    header=['ply','format ascii 1.0','comment camera XYZ millimeters',
            'comment side 0 A, 1 +X, 2 B, 3 -X','element vertex '+str(len(rows)),
            'property double x','property double y','property double z',
            'property uchar side','property int u','property int v','end_header']
    return ('\n'.join(header+rows)+'\n').encode('ascii')


@lru_cache(maxsize=10)
def _compute(frame,stamp):
    with _slots:
        return measure_frame(frame)


def register(app,get_frame):
    def load(n,i):
        frame=get_frame(n,i)
        root=frame.parents[2]
        src=frame/'result.json'
        archive=frame/'rgb_rim.json'
        try:
            result=json.loads(src.read_bytes())
            if result.get('version')!=VERSION:
                abort(404,description='当前批次不支持实测边')
            if archive.is_file():
                data=json.loads(archive.read_bytes())
            else:
                key=root/'input'/frame.parent.name/frame.name
                stamps=tuple(p.stat().st_mtime_ns for p in (src,key.with_suffix('.jpg'),key.with_suffix('.ply')))
                data=_compute(frame,stamps)
            ids={r['instance_id'] for r in result['instances'] if r['valid_pose_6d']}
            if ((data['version'],data['source_version'],data['camera'],data['frame'])!=
                    (60,result['version'],frame.parent.name,frame.name) or set(data['boxes'])!=ids):
                raise ValueError('Edge archive does not match this frame')
            return data
        except (OSError,ValueError,IndexError,KeyError,cv2.error) as exc:
            app.logger.warning('Boundary measurement unavailable: %s',exc)
            abort(409,description='无法核对这帧的 RGB 与点云')

    @app.get('/api/rgb-rim/<int:n>/<int:i>')
    def rim_frame(n,i):
        return jsonify(load(n,i))

    @app.get('/api/rgb-rim/<int:n>/<int:i>/<int:box>.<fmt>')
    def rim_file(n,i,box,fmt):
        data=load(n,i)
        ident=f'box_{box:02d}'
        if ident not in data['boxes'] or fmt not in ('json','ply'):
            abort(404)
        row=data['boxes'][ident]
        if fmt=='json':
            out=jsonify({**data,'boxes':{ident:row}})
        else:
            out=Response(boundary_ply(row),mimetype='application/octet-stream')
        out.headers['Content-Disposition']=f'attachment; filename="V60_{n}_{i}_{ident}.{fmt}"'
        return out
