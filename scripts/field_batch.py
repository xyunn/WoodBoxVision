"""Replay immutable SAM3 observations with the current field geometry."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'
BASE = EXP / 'ui_1'
GEO = EXP / 'size_geometry_37'
sys.path[:0] = [str(ROOT / 'woodbox_ui'), str(GEO), str(ROOT)]
from scenes import tags


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def link(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        os.link(src, dest)
    if not src.samefile(dest):
        raise RuntimeError(f'Input conflict: {dest}')


def prepare(job):
    row, index, dst = job
    cam, key = row['cam'], row['key']
    files = BASE / 'frames' / cam / key
    for ext, field in [('jpg', 'rgb_sha256'), ('ply', 'ply_sha256')]:
        path = BASE / 'input' / cam / f'{key}.{ext}'
        if digest(path) != index[field]:
            raise ValueError(f'Digest mismatch: {path}')
        link(path, dst / 'input' / cam / path.name)
    mask = BASE / 'masks' / cam / (key + '.npz')
    link(mask, dst / 'masks' / cam / mask.name)
    for name in ('trace.json', 'thumb.jpg', 'rgb.jpg'):
        link(files / name, dst / 'frames' / cam / key / name)
    return dict(row, jpg=index['rgb_sha256'], ply=index['ply_sha256'], **tags(cam, index['rgb_sha256']))


def run_one(job):
    from woodbox.field_geometry import run
    row, dst = job
    cam, key = row['cam'], row['key']
    frame = dst / 'frames' / cam / key
    if (frame / 'status.json').exists():
        return
    status = run((cam, dst / 'input' / cam / (key + '.jpg'), dst), save_views=True)
    raw = json.loads((frame / 'trace.json').read_bytes())
    status = dict(raw=len(raw), selected=len(status['reasons']), poses=status['poses'],
                  refs=status['pairs'], points=status['points'])
    temp = frame / 'status.tmp'
    temp.write_text(json.dumps(status))
    temp.replace(frame / 'status.json')


def validation(job):
    from woodbox.field_geometry import run
    ref, dst = job
    run((ref['camera'], ROOT / 'datasets/woodbox_20261121' / ref['rgb_path'], dst))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare','run','validation'])
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    dst = args.destination.resolve()
    if dst == BASE or (dst / 'done.json').exists():
        raise RuntimeError('Select an unused output directory')
    dst.mkdir(parents=True, exist_ok=True)
    import cv2
    cv2.setNumThreads(1)
    if args.mode == 'validation':
        os.environ['WOODBOX37_CACHE'] = str(GEO / 'masks_1')
        refs = json.loads((GEO / 'validation/reference.json').read_bytes())
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(validation, [(ref, dst) for ref in refs]))
        return
    os.environ['WOODBOX37_CACHE'] = str(dst / 'masks')
    if args.mode == 'prepare':
        with (ROOT / 'datasets/woodbox_selected_2/pairs.csv').open() as f:
            index = {(r['camera'], r['frame']): r for r in csv.DictReader(f)}
        items = json.loads((BASE / 'manifest.json').read_bytes())['items']
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(prepare, [(r, index[r['cam'], r['key']], dst) for r in items]))
        meta = dict(title='现场分类 · V38', version=38, baseline=1, items=rows)
        (dst / 'manifest.json').write_text(json.dumps(meta, ensure_ascii=False))
        print('verified pairs', len(rows), 'tagged', sum(bool(r['scenes']) for r in rows))
    else:
        meta = json.loads((dst / 'manifest.json').read_bytes())
        if meta.get('version') != 38 or meta.get('baseline') != 1:
            raise RuntimeError('Expected a V38 replay')
        with ProcessPoolExecutor(7) as pool:
            for i, _ in enumerate(pool.map(run_one, [(r, dst) for r in meta['items']]),1):
                if i % 50 == 0:
                    print(i, flush=True)
        (dst / 'done.json').write_text(json.dumps(dict(count=len(meta['items']))))


if __name__ == '__main__':
    main()
