"""Read-only, progressive full-resolution scene for the workbench.

The 16 tiles are interleaved sub-grids, never voxelized. For tile t take
source[t//4::4, t%4::4] in C order. The body contains X[], Y[], Z[] (f32 m),
RGBA[][4] (u8), then [candidate_id, final_id][] (u16). All are little-endian.
A zero Z denotes a missing point. Zero labels mean unassigned.
"""
import json
import threading
import zlib
from functools import lru_cache

import cv2
import numpy as np
from flask import Response, abort, request
from metric37 import identify, raw_map

# Cap concurrent working buffers, including when clients cancel a load.
_slots = threading.BoundedSemaphore(4)
_guard = threading.Lock()


def _pixel_index(source, working):
    """Assign a raw pixel center to a working pixel, preserving export37 samples."""
    if not 0 < working <= source:
        raise ValueError("Invalid working grid")
    original = np.arange(source, dtype=np.int32)
    index = ((2 * original + 1) * working) // (2 * source)
    sampled = cv2.resize(original.astype('f')[None, :], (working, 1),
                         interpolation=cv2.INTER_NEAREST_EXACT).ravel().astype(int)
    index[sampled] = np.arange(working)
    return index


def _stamp(path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns


@lru_cache(maxsize=3)
def _scene(result_path, masks_path, version):
    """Cache only working masks, coordinate lookups and fit metadata."""
    result = json.loads(result_path.read_bytes())
    reg = result['registration']
    if (reg['status'] != 'sampled_alignment_passed' or reg['input_unit'] != 'm'
            or reg['algorithm_unit'] != 'mm'):
        raise ValueError("Unverified registration or units")
    H, W = reg['source_shape']
    h, w = reg['working_shape']
    xs, ys = _pixel_index(W, w), _pixel_index(H, h)
    boxes = {identify(row): row for row in result['instances']}
    candidate = np.zeros((h, w), dtype=np.int32)
    faces = []
    with np.load(masks_path, allow_pickle=False) as masks:
        ids, bits = masks['ids'], masks['bits']
        if (tuple(masks['shape']) != (h, w) or len(bits) != len(ids)
                or len(ids) != len(boxes) or set(ids) != set(boxes)):
            raise ValueError("Mask and pose records disagree")
        for number, packed in zip(ids, bits):
            number = int(number)
            mask = np.unpackbits(packed, count=h*w).reshape(h, w).astype(bool)
            # Unresolved overlaps carry no candidate ID. A unique final fit
            # may still resolve ownership below.
            candidate[mask] = np.where(candidate[mask] == 0, number, -1)
            row = boxes[number]
            if not row['valid_pose_6d']:
                continue
            inside = np.zeros((h, w), np.uint8)
            quad = np.rint(row['body_corners']).astype(np.int32)
            cv2.fillConvexPoly(inside, quad, 1)
            inside &= mask
            x, y, bw, bh = cv2.boundingRect(inside)
            if not bw or not bh:
                continue
            faces.append((number, x, y, inside[y:y+bh, x:x+bw].copy(),
                          np.mean(row['body_corners_3d_mm'], axis=0),
                          np.asarray(row['rotation_matrix']),
                          np.asarray(row.get('model_width_length_mm',row['measured_width_length_mm'])) * .5))
    candidate[candidate < 0] = 0
    return (H, W), xs, ys, candidate.astype('<u2'), faces


def _label_part(xyz, valid, xs, ys, candidate, faces, labels):
    """Project the mask support, but test each original XYZ against the actual fit."""
    labels[..., 0] = candidate[np.ix_(ys, xs)]
    labels[~valid, 0] = 0
    final = np.zeros(valid.shape, np.int32)
    for number, x, y, inside, center, rotation, half in faces:
        bh, bw = inside.shape
        x0, x1 = np.searchsorted(xs, (x, x+bw))
        y0, y1 = np.searchsorted(ys, (y, y+bh))
        support = inside[np.ix_(ys[y0:y1] - y, xs[x0:x1] - x)]
        j, i = np.nonzero(support & valid[y0:y1, x0:x1])
        j += y0
        i += x0
        # Match the coordinate frame and floating-point conversion in export37.
        local = (xyz[:, j, i].T * np.float32(1000.) - center) @ rotation
        ok = ((np.abs(local[:, :2]) <= half).all(axis=1)
              & (local[:, 2] >= -12) & (local[:, 2] <= 38))
        j, i = j[ok], i[ok]
        final[j, i] = np.where(final[j, i] == 0, number, -1)
    winner = final > 0
    labels[..., 1] = np.maximum(0, final)
    labels[winner, 0] = final[winner]


def scene_part(frame, part):
    if not 0 <= part < 16:
        raise ValueError("Invalid tile")
    run, cam = frame.parents[2], frame.parent.name
    result = frame / 'result.json'
    masks = run / 'masks' / cam / (frame.name + '.npz')
    with _guard:
        shape, xs, ys, candidate, faces = _scene(
            result, masks, (_stamp(result), _stamp(masks)))
    raw = raw_map(run/'input'/cam/(frame.name+'.ply'), shape)
    ys, xs = ys[part//4::4], xs[part%4::4]
    pixels = raw[part//4::4, part%4::4]
    h, w = pixels.shape
    n = h*w
    payload = bytearray(20*n)
    xyz = np.ndarray((3, h, w), '<f4', payload)
    rgba = np.ndarray((h, w, 4), np.uint8, payload, 12*n)
    ids = np.ndarray((h, w, 2), '<u2', payload, 16*n)
    xyz[:] = pixels['xyz'].transpose(2, 0, 1)
    valid = np.isfinite(xyz).all(axis=0) & (xyz[2] > 0)
    xyz[:, ~valid] = 0
    rgba[..., :3] = pixels['rgb']
    rgba[..., 3] = 255
    _label_part(xyz, valid, xs, ys, candidate, faces, ids)
    return payload, int(valid.sum())


def register_fullcloud(app, get_frame):
    @app.get('/api/fullcloud/<int:n>/<int:i>/<int:part>')
    def fullcloud(n, i, part):
        if part >= 16:
            abort(404)
        frame = get_frame(n, i)
        with _slots:
            try:
                payload, count = scene_part(frame, part)
            except (OSError, ValueError, KeyError, IndexError) as error:
                app.logger.warning("Scene read failed for %s: %s", frame, error)
                abort(409, description='整帧点云与本帧记录不匹配或文件缺失')
            headers = {'Vary': 'Accept-Encoding', 'X-Valid-Points': str(count)}
            if request.accept_encodings['gzip'] > 0:
                compressor = zlib.compressobj(1, wbits=31)
                body = compressor.compress(payload) + compressor.flush()
                headers['Content-Encoding'] = 'gzip'
            else:
                body = bytes(payload)
        return Response(body, mimetype='application/octet-stream', headers=headers)

