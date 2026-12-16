"""Protocol and alignment checks for the full-resolution scene viewer."""
import gzip
import json

import cv2
import numpy as np
import pytest
from flask import Flask

from fullcloud import register_fullcloud, scene_part
from metric37 import SOURCE, raw_map
from replay import read_ply


def _unpack(blob, shape):
    h, w = shape
    n = h*w
    assert len(blob) == 20*n
    xyz = np.frombuffer(blob, '<f4', count=3*n).reshape(3, h, w).transpose(1, 2, 0)
    rgba = np.frombuffer(blob, 'u1', count=4*n, offset=12*n).reshape(h, w, 4)
    ids = np.frombuffer(blob, '<u2', offset=16*n).reshape(h, w, 2)
    return xyz, rgba, ids


def _fixture(root, active=True):
    d = root/'frames'/'testcam'/'scene'
    masks = root/'masks'/'testcam'
    src = root/'input'/'testcam'
    for folder in (d, masks, src):
        folder.mkdir(parents=True)
    shape = (9, 13)  # Exercises uneven tiles and odd row lengths.
    raw = np.zeros(shape, dtype=SOURCE)
    yy, xx = np.indices(shape)
    raw['xyz'] = np.stack([xx/100, yy/100, xx*0+1], axis=-1)
    raw['rgb'] = np.stack([xx, yy, xx*10+yy], axis=-1)
    raw['xyz'][1, 2, 2] = 0
    raw['xyz'][1, 3, 1] = np.nan
    raw['xyz'][1, 4, 2] = -1
    raw['xyz'][2, 2, 2] = 1.1  # outside the board's allowed residual
    with (src/'scene.ply').open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex 117\n'
                 'property float x\nproperty float y\nproperty float z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                 'end_header\n').encode())
        raw.tofile(f)
    face = dict(valid_pose_6d=True, body_corners=[[0,0],[12,0],[12,8],[0,8]],
                body_corners_3d_mm=[[0,0,1000],[120,0,1000],[120,80,1000],[0,80,1000]],
                measured_width_length_mm=[120,80], rotation_matrix=np.eye(3).tolist())
    ids = [1, 2, 300] if active else []
    rows = [dict(face, instance_id='box_01'), dict(face, instance_id='box_02'),
            dict(valid_pose_6d=False, instance_id='box_300')] if active else []
    bits = [np.packbits(x) for x in [xx < 6, (xx >= 5)&(xx < 9), (xx == 10)]] if active else []
    np.savez(masks/'scene.npz', ids=ids, bits=bits, shape=shape)
    reg = dict(status='sampled_alignment_passed', input_unit='m', algorithm_unit='mm',
               source_shape=shape, working_shape=shape)
    (d/'result.json').write_text(json.dumps(dict(instances=rows, registration=reg)))
    return d, raw


def test_all_tiles_have_original_xyz_rgb_and_unique_labels(tmp_path):
    d, raw = _fixture(tmp_path)
    app = Flask(__name__)
    register_fullcloud(app, lambda n, i: d)
    client = app.test_client()
    assert client.get('/api/fullcloud/1/0/16').status_code == 404
    assert client.get('/api/fullcloud/1/0/0').data == scene_part(d, 0)[0]
    labels = np.zeros((*raw.shape, 2), dtype=np.uint16)
    seen = np.zeros(raw.shape, dtype='u1')
    for part in range(16):
        r = client.get(f'/api/fullcloud/1/0/{part}', headers={'Accept-Encoding':'gzip'})
        assert r.status_code == 200 and r.headers['Content-Encoding'] == 'gzip'
        selection = np.s_[part//4::4, part%4::4]
        pts = raw[selection]
        xyz, rgb, ids = _unpack(gzip.decompress(r.data), pts.shape)
        valid = np.isfinite(pts['xyz']).all(axis=-1) & (pts['xyz'][..., 2] > 0)
        assert int(r.headers['X-Valid-Points']) == valid.sum()
        np.testing.assert_array_equal(xyz, np.where(valid[..., None], pts['xyz'], 0.))
        np.testing.assert_array_equal(rgb[..., :3], pts['rgb'])
        assert np.all(rgb[..., 3] == 255)
        assert not ids[~valid].any()
        labels[selection] = ids
        seen[selection] += 1
    assert (seen == 1).all()
    assert (labels[3, 3] == [1, 1]).all()
    assert (labels[3, 7] == [2, 2]).all()
    assert (labels[2, 2] == [1, 0]).all()
    assert (labels[3, 10] == [300, 0]).all()  # rejected candidate
    assert not labels[:, 5].any()  # overlapping fits
    assert not labels[:, 11].any()  # background remains in the scene


def test_scene_without_candidates_still_has_measured_points(tmp_path):
    d, raw = _fixture(tmp_path, active=False)
    packet, count = scene_part(d, 0)
    sub = raw[::4, ::4]
    xyz, _, labels = _unpack(packet, sub.shape)
    assert count == sub.size
    np.testing.assert_array_equal(xyz, sub['xyz'])
    assert not labels.any()


def test_reject_unverified_frame(tmp_path):
    d, _ = _fixture(tmp_path)
    result = json.loads((d/'result.json').read_bytes())
    result['registration']['status'] = 'unverified'
    (d/'result.json').write_text(json.dumps(result))
    app = Flask(__name__)
    register_fullcloud(app, lambda n, i: d)
    assert app.test_client().get('/api/fullcloud/1/0/0').status_code == 409


def test_real_frame_agrees_with_exported_points():
    from test_archive_inputs import BATCH as base
    f = base/'frames'/'FemtoBolt'/'20261121_195115_600'
    if not (f/'status.json').exists():
        pytest.skip('requires a saved field frame')
    result = json.loads((f/'result.json').read_bytes())
    H, W = result['registration']['source_shape']
    h, w = result['registration']['working_shape']
    raw = raw_map(base/'input'/f.parent.name/(f.name+'.ply'), (H,W))
    expected = read_ply(f/'instances.ply')
    ix = cv2.resize(np.arange(W, dtype='f')[None,:], (w,1), interpolation=cv2.INTER_NEAREST_EXACT).ravel().astype(int)
    iy = cv2.resize(np.arange(H, dtype='f')[:,None], (1,h), interpolation=cv2.INTER_NEAREST_EXACT).ravel().astype(int)
    labels = np.zeros((H,W), dtype=np.uint16)
    for part in range(16):
        grid = np.s_[part//4::4, part%4::4]
        packet, count = scene_part(f, part)
        xyz, rgb, ids = _unpack(packet, raw[grid].shape)
        measured = raw[grid]['xyz']
        valid = np.isfinite(measured).all(axis=2) & (measured[...,2] > 0)
        assert int(valid.sum()) == count
        np.testing.assert_array_equal(xyz, np.where(valid[...,None], measured, 0.))
        np.testing.assert_array_equal(rgb[...,:3], raw[grid]['rgb'])
        assert np.all((ids[...,1] == 0) | (ids[...,0] == ids[...,1]))
        labels[grid] = ids[...,1]
    assert np.count_nonzero(labels[np.ix_(iy,ix)]) == len(expected)
    np.testing.assert_array_equal(labels.ravel()[expected['pixel']], expected['label'])

