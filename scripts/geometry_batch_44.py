"""Re-fit the 417 verified V43 frames using their existing SAM3 observations.

  ../woodbox_runtime_1/bin/python -B -u scripts/geometry_batch_44.py --workers 10
  ../woodbox_runtime_1/bin/python -B scripts/geometry_batch_44.py --publish

Inspect experiments/geometry_44 before publication. No V43 review is treated
as a label for a changed V44 prediction. The site keeps separate review files.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from visibility_batch import (ASSETS, EXP, OUT, build, deduplicate,
                              digest, evaluate_runs, link, np, quantiles,
                              read, require, save, write_csv)

BASE = EXP / 'ui_8'
DEST = EXP / 'ui_9'
ANALYSIS = OUT / DEST.name
LOG = EXP / 'geometry_44'


def manifest():
    source = read(BASE / 'manifest.json')
    items = source['items']
    require((source['version'], source['min_pair_fill'], source['folder_only']) == (43, .70, True), BASE)
    require(len({(e['cam'], e['key']) for e in items}) == len(items) == read(BASE/'done.json')['count'], BASE)
    require(Counter(e['cam'] for e in items) == {'435le': 238, 'FemtoBolt': 179}, BASE)
    require(sum(len(e['folder_scenes']) for e in items) == 667, 'Folder memberships changed')
    return dict(source, version=44, source_run=8, title='箱面边界拟合 · V44')


def check_pose(row, projection=None):
    """Verify the exported pose and its own fitted board, not the nominal prior."""
    from metric37 import _euler, project

    ident = row['instance_id']

    def check(actual, expected, field, tol=1e-5):
        a, b = np.asarray(actual, float), np.asarray(expected, float)
        require(a.shape == b.shape and np.isfinite(a).all() and
                np.allclose(a, b, rtol=0, atol=tol), (ident, field))

    require(row['grasp_ready'] is False, (ident, 'grasp_ready'))
    if not row['valid_pose_6d']:
        require(not row['valid_grasp_reference'] and not row.get('grasp_references') and
                not row.get('grasp_reference_edge_indices') and not row.get('pose_6d') and
                not row.get('transformation_matrix'), (ident, 'stale pose or references'))
        return

    model = np.asarray(row['model_width_length_mm'], float)
    observed = np.asarray(row['measured_width_length_mm'], float)
    require(model.shape == observed.shape == (2,) and np.isfinite([model, observed]).all()
            and 0 < model[0] < model[1] and np.all(observed > 0), (ident, 'width and length'))
    mat = np.asarray(row['transformation_matrix'], float)
    R = np.asarray(row['rotation_matrix'], float)
    corners = np.asarray(row['body_corners_3d_mm'], float)
    require(mat.shape == (4, 4) and R.shape == (3, 3) and corners.shape == (4, 3)
            and np.all(corners[:, 2] > 0), (ident, 'matrix or corners'))
    check(R.T @ R, np.eye(3), 'orthogonal axes')
    check(np.linalg.det(R), 1., 'right-handed axes')
    check(mat[:3, :3], R, 'pose rotation')
    check(mat[3], [0, 0, 0, 1], 'homogeneous row')
    center = mat[:3, 3]
    check(corners.mean(0), center, 'face center', .01)
    # Checking all four local corner vectors also rules out a skewed or crossed quad.
    local = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * [*model, 0.] / 2
    check((corners - center) @ R, local, 'fitted rectangle', .01)
    edges = np.roll(corners, -1, axis=0) - corners
    check(np.linalg.norm(edges, axis=1), np.tile(model, 2), 'fitted lengths', .01)
    check([row['pose_6d'][k] for k in ('x','y','z','rx','ry','rz')],
          [*center, *_euler(R)], '6D pose')
    if projection is not None:
        check(row['body_corners'], project(corners, projection), 'corner projection', .01)

    selected = [0, 2] if row['valid_grasp_reference'] else []
    require(row['grasp_reference_edge_indices'] == selected, (ident, 'reference indices'))
    review = row.get('occlusion_review') or {}
    if review.get('kind') == 'separated_projection' or row['failure_reason'] == 'projection_reference_withheld':
        require(not selected, (ident, 'projection cannot authorize references'))
    for key, sides in [('observed_width_edge_centers', [0, 2]), ('grasp_references', selected)]:
        refs = row[key]
        require([r['edge_index'] for r in refs] == sides, (ident, key))
        for ref in refs:
            i = ref['edge_index']
            midpoint = corners[i:i+2].mean(0)
            check(ref['camera_mm'], midpoint, key + ' midpoint', .01)
            check(ref['inward_camera'], R[:, 1] if i == 0 else -R[:, 1], key + ' inward')
            if projection is not None:
                check(ref['pixel'], project(midpoint, projection), key + ' projection', .01)


def compare(i, entry, old, new, audit, projection):
    check_pose(new, projection)
    key = new['instance_id']
    require(new['confidence'] == old['confidence'] and audit['reason'] == new['failure_reason'],
            (i, key, 'candidate mismatch'))
    if new['valid_pose_6d']:
        require(new['points'] > 0, (i, key, 'missing PLY points'))
    model = new.get('model_width_length_mm') or [None, None]
    row = dict(index=i, camera=entry['cam'], frame=entry['key'], box=key,
               model_width44=model[0], model_length44=model[1],
               center_delta_mm=None, axis_delta_deg=None)
    for version, rec in [('43', old), ('44', new)]:
        dims = rec.get('measured_width_length_mm') or [None, None]
        row.update({'pose'+version: rec['valid_pose_6d'], 'ref'+version: rec['valid_grasp_reference'],
                    'reason'+version: rec['failure_reason'], 'width'+version: dims[0], 'length'+version: dims[1]})
    if row['pose43'] and row['pose44']:
        a, b = (np.asarray(r['transformation_matrix']) for r in (old, new))
        row['center_delta_mm'] = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
        row['axis_delta_deg'] = float(np.degrees(np.arccos(np.clip(abs(a[:3, 0] @ b[:3, 0]), 0., 1.))))
    return row


def process(job):
    from woodbox.boundary_fit import run
    work, i, entry, fill = job
    cam, key = entry['cam'], entry['key']
    name = Path(cam) / key
    stage = work / DEST.name
    prev, new = [p / 'frames' / name for p in (BASE, stage)]
    for ext in ('jpg', 'ply'):
        rel = Path('input') / name.with_suffix('.'+ext)
        require(digest(BASE / rel) == entry[ext], rel)
        link(BASE / rel, stage / rel)
    mask = Path('masks') / name.with_suffix('.npz')
    link(BASE / mask, stage / mask)
    for asset in ('rgb.jpg', 'thumb.jpg', 'trace.json'):
        link(prev / asset, new / asset)

    rel = Path('input') / name.with_suffix('.jpg')
    status = run((cam, stage / rel, stage), save_views=True, min_pair_fill=fill)
    old, result = [read(p / 'result.json') for p in (prev, new)]
    for version, data in ((43, old), (44, result)):
        require((data['version'], data['min_pair_fill'], data['frame']) == (version, fill, key), name)
    require(result['grasp_ready'] is False and result['model_width_length_mm'] == [340, 390] and
            Path(result['image']) == stage / rel and
            result['registration'] == dict(old['registration'], source_ply=str((stage/rel).with_suffix('.ply'))),
            (name, 'registration'))
    for k in ('coordinate_frame', 'length_unit', 'model_width_length_mm', 'rotation_convention'):
        require(result[k] == old[k], (name, k))

    # Replay the produced geometry against the same frame, then write permanent paths.
    output = work / 'analysis' / name
    evidence = build(new, output)
    audit = evidence['boxes']
    projection = np.asarray(evidence['projection']['ray_to_working_pixel'])
    result['image'] = str(DEST / rel)
    result['registration']['source_ply'] = str((DEST / rel).with_suffix('.ply'))
    save(new / 'result.json', result)
    for p in (output / 'audit.json', new / 'result.json'):
        require(str(work).encode() not in p.read_bytes(), (name, 'temporary path in export'))
    before, after = [{r['instance_id']: r for r in d['instances']} for d in (old, result)]
    require(before.keys() == after.keys() == audit.keys() and
            len(before) == len(result['instances']) == len(old['instances']), (name, 'mask IDs'))
    rows = [compare(i, entry, before[k], after[k], audit[k], projection) for k in before]
    require((sum(r['pose44'] for r in rows), sum(r['ref44'] for r in rows),
             sum(r.get('points', 0) for r in after.values())) ==
            (status['poses'], status['pairs'], status['points']), (name, 'status counts'))
    save(new / 'status.json', dict(raw=read(prev/'status.json')['raw'], selected=len(rows),
                                   poses=status['poses'], refs=status['pairs'], points=status['points']))
    return rows, sum(deduplicate(new / a, prev / a) for a in ASSETS)


def summary(rows):
    stats = dict(candidates=len(rows))
    for ver in ('43', '44'):
        stats['poses'+ver] = sum(r['pose'+ver] for r in rows)
        stats['refs'+ver] = sum(r['ref'+ver] for r in rows)
        stats['reasons'+ver] = dict(Counter(r['reason'+ver] or 'reference' for r in rows))
    for key in ('pose', 'ref'):
        stats[key+'_gained'] = sum(not r[key+'43'] and r[key+'44'] for r in rows)
        stats[key+'_lost'] = sum(r[key+'43'] and not r[key+'44'] for r in rows)
    for key in ('center_delta_mm', 'axis_delta_deg'):
        stats[key] = quantiles(r[key] for r in rows)
    return stats


def generate(work, mf, workers):
    import detect37
    stage = work / DEST.name
    detect37.CACHE = stage / 'masks'
    os.environ['WOODBOX37_CACHE'] = str(detect37.CACHE)
    items = mf['items']
    jobs = [(work, i, entry, mf['min_pair_fill']) for i, entry in enumerate(items)]
    start = monotonic()
    rows, saved = [], 0
    with ProcessPoolExecutor(workers) as pool:
        for n, (entries, reused) in enumerate(pool.map(process, jobs), 1):
            rows.extend(entries)
            saved += reused
            if n == 1 or n % 25 == 0 or n == len(items):
                print(n, '/', len(items), 'frames', round(monotonic()-start, 1), 's',
                      'poses', sum(r['pose44'] for r in rows), 'refs', sum(r['ref44'] for r in rows), flush=True)
    report = dict(frames=len(items), shared_export_bytes=saved, total=summary(rows))
    for cam in sorted({e['cam'] for e in items}):
        report[cam] = summary([r for r in rows if r['camera'] == cam])
        report[cam]['frames'] = sum(e['cam'] == cam for e in items)
    write_csv(work / 'instances.csv', rows)
    save(work / 'stats.json', report)
    coarse = evaluate_runs(BASE, stage)
    coarse['runs']['candidate'] = str(DEST)
    save(work / 'coarse.json', coarse)
    save(stage / 'verified.json', dict(read(BASE / 'verified.json'), source_run=8,
         reviews_copied=0, replayed=len(items), model_wh_mm=[340, 390], shared_export_bytes=saved))
    save(stage / 'done.json', dict(count=len(items)))
    save(stage / 'manifest.json', mf)
    print(report, flush=True)


def publish(mf):
    stage = LOG / DEST.name
    require(read(stage / 'manifest.json') == mf and
            read(stage / 'verified.json')['replayed'] == len(mf['items']), 'Incomplete run or changed baseline')
    for e in mf['items']:
        name = Path(e['cam']) / e['key']
        for path in [LOG / 'analysis' / name / 'audit.json', stage / 'frames' / name / 'status.json',
                     stage / 'frames' / name / 'result.json']:
            require(path.is_file(), path)
    (LOG / 'analysis').rename(ANALYSIS)
    try:
        stage.rename(DEST)  # Flask discovers only complete runs.
    except OSError:
        ANALYSIS.rename(LOG / 'analysis')
        raise
    print('Published', DEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--publish', action='store_true', help='Publish a verified staged batch without recomputing')
    args = parser.parse_args()
    mf = manifest()
    with (EXP / '.geometry_44.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in (DEST, ANALYSIS):
            require(not os.path.lexists(path), ('Will not overwrite', path))
        if args.publish:
            publish(mf)
        else:
            require(not os.path.lexists(LOG), ('Staged batch already exists', LOG))
            with TemporaryDirectory(prefix='.building_44-', dir=EXP) as tmp:
                work = Path(tmp) / LOG.name
                generate(work, mf, args.workers)
                work.rename(LOG)
                print('Staged at', LOG)


if __name__ == '__main__':
    main()

