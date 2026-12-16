"""V60 CPU 自检。仅生成合成点阵和预置掩膜，不读取现场照片或模型权重。"""
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'
sys.path[:0] = [str(ROOT), str(EXP / 'size_geometry_37'), str(ROOT / 'woodbox_ui')]
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import cv2
import numpy as np
from metric37 import SOURCE
from pairing import digest
from proposals import select
from woodbox.mask_archive import save_raw
from woodbox.visible_pipeline import MIN_PAIR_FILL, VERSION, run
from fullcloud import scene_part
from replay import build
from step_cloud import payload

CAM, KEY = '435le', 'synthetic_01'
TITLE = '合成演示（预置掩膜）'


def save(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def fixture(photo):
    # 针孔相机，焦距 1000 px。板面深度 1 m，此处每像素对应 1 mm。
    y, x = np.mgrid[-288:288, -512:512]
    masks = []
    pixels = np.full((*x.shape, 3), (47, 42, 39), np.uint8)  # BGR
    for cx, angle, width, length in [(-200, 12, 340, 390), (215, -8, 220, 310)]:
        a = np.deg2rad(angle)
        u = (x-cx)*np.cos(a) + y*np.sin(a)
        v = y*np.cos(a) - (x-cx)*np.sin(a)
        mask = (abs(u) <= width/2) & (abs(v) <= length/2)
        masks.append(mask)
        pixels[mask] = (142, 186, 218) if cx < 0 else (131, 167, 190)
    if not cv2.imwrite(str(photo), pixels, [cv2.IMWRITE_JPEG_QUALITY, 98]):
        raise OSError(photo)
    bgr = cv2.imread(str(photo))
    z = np.where(masks[0] | masks[1], 1., 1.08)
    grid = np.empty(z.shape, dtype=SOURCE)
    grid['xyz'] = np.stack([x*z/1000, y*z/1000, z], axis=-1)
    grid['rgb'] = bgr[:, :, ::-1]
    with photo.with_suffix('.ply').open('wb') as stream:
        stream.write(('ply\nformat binary_little_endian 1.0\n'
                      f'element vertex {z.size}\n'
                      'property float x\nproperty float y\nproperty float z\n'
                      'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                      'end_header\n').encode('ascii'))
        grid.tofile(stream)
    return bgr, masks


def prepare(batch, frame, photo):
    frame.mkdir(parents=True)
    photo.parent.mkdir(parents=True)
    bgr, masks = fixture(photo)
    item = dict(cam=CAM, key=KEY, name='合成示例（掩膜和分数均预置）.jpg', source='synthetic',
                jpg=digest(photo), ply=digest(photo.with_suffix('.ply')))
    save(batch/'manifest.json', dict(title=TITLE, version=VERSION, items=[item],
                                    min_pair_fill=MIN_PAIR_FILL, rgb_edges='joint_fit', synthetic=True))
    # 两个 1.0 均为测试占位值，没有使用目标检测器。
    raw, trace, decisions = [], [], {}
    for i, mask in enumerate(masks, 1):
        image = mask.view('u1')
        x, y, w, h = cv2.boundingRect(image)
        bounds = [x, y, x+w, y+h]
        raw.append((bounds, 1., 'synthetic', mask, None))
        contours = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        paths = [cv2.approxPolyDP(c, 1.15, True).reshape(-1, 2).tolist() for c in contours]
        trace.append(dict(instance_id=f'box_{i:02d}', confidence=1., bounds=bounds,
                          paths=paths, synthetic=True))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    select(raw, None, gray, None, None, trace=decisions, min_pair_fill=MIN_PAIR_FILL)
    for i, entry in enumerate(trace, 1):
        entry['decision'] = decisions.get(i)
    save_raw(batch/'raw_masks'/CAM/(KEY+'.npz'), raw, gray.shape)
    save(frame/'trace.json', trace)
    (frame/'rgb.jpg').write_bytes(photo.read_bytes())
    thumb = cv2.resize(bgr, (192, 108), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(frame/'thumb.jpg'), thumb):
        raise OSError('缩略图写入失败')


def main():
    cv2.setNumThreads(1)
    target = EXP/'ui_1'
    with tempfile.TemporaryDirectory(prefix='.check-', dir=EXP) as tmp:
        batch = Path(tmp)/'ui_1'
        frame = batch/'frames'/CAM/KEY
        photo = batch/'input'/CAM/(KEY+'.jpg')
        prepare(batch, frame, photo)
        stats = run((CAM, photo, batch), save_views=True)
        data = json.loads((frame/'result.json').read_bytes())
        rows = {r['instance_id']: r for r in data['instances']}
        print('合成演示。未运行 SAM3，掩膜和分数均为预置值。')
        print('候选判定', stats['reasons'])
        if VERSION != 60 or stats['poses'] != 1 or stats['pairs'] != 1 or not stats['points']:
            raise RuntimeError('V60 合成板面定位自检失败')
        valid, small = rows['box_01'], rows['box_02']
        if not valid['valid_grasp_reference'] or small['valid_pose_6d'] or not small['failure_reason']:
            raise RuntimeError('候选判定异常')
        center = [valid['pose_6d'][axis] for axis in 'xyz']
        np.testing.assert_allclose(center, [-200, 0, 1000], atol=2)
        np.testing.assert_allclose(valid['model_width_length_mm'], [340, 390], atol=2)
        build(frame, Path(tmp)/'replay')
        if payload(frame)[:4] != b'WBS1' or sum(scene_part(frame, i)[1] for i in range(16)) != 1024*576:
            raise RuntimeError('点云重放自检失败')
        print('自检通过，1 个位姿、1 对参考点，#01 板面中心 (mm)', np.round(center, 2))
        # 自检完成后再发布。保留已有批次及其分析记录。
        cache = EXP/'analysis_1'/'ui_1'
        if os.path.lexists(target) or os.path.lexists(cache):
            print('已保留原有第 1 批或其分析缓存。本次仅自检，不写入网站。')
            return
        final_photo = target/photo.relative_to(batch)
        data.update(synthetic=True, image=str(final_photo), confidence_source='synthetic_placeholder')
        data['registration']['source_ply'] = str(final_photo.with_suffix('.ply'))
        save(frame/'result.json', data)
        save(frame/'status.json', dict(raw=2, selected=len(rows), refs=stats['pairs'],
             **{k: stats[k] for k in ('poses', 'points', 'matched_edges', 'matched_ab', 'matched_four')}))
        save(batch/'done.json', dict(count=1))
        target.mkdir(exist_ok=False)
        for path in sorted(batch.iterdir(), key=lambda p: p.name == 'manifest.json'):
            path.rename(target/path.name)
        print('已生成 experiments/ui_1。在工作台选择“合成演示（预置掩膜）”。')


if __name__ == '__main__':
    main()

