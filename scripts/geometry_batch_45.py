"""Stage V45 on the immutable V44 pairs, then publish a reviewed run separately.

    ../woodbox_runtime_1/bin/python -B -u scripts/geometry_batch_45.py --workers 10
    ../woodbox_runtime_1/bin/python -B scripts/geometry_batch_45.py --publish

The SAM replay must have completed first. Frame numbers in CSV are zero-based
manifest indices. Repeated appearances in different frames count separately.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from geometry_batch_44 import check_pose
from visibility_batch import (ASSETS, EXP, OUT, build, deduplicate, digest,
                              evaluate_runs, link, np, read, require, save, write_csv)
from replay import read_ply

BASE = EXP / 'ui_9'
RAW = EXP / '.sam_replay_45'
LOG = EXP / 'geometry_45'
DEST = EXP / 'ui_10'
ANALYSIS = OUT / DEST.name


def manifest():
    source = read(BASE / 'manifest.json')
    items = source['items']
    require((source['version'], source['min_pair_fill'], source['folder_only']) == (44, .70, True), BASE)
    require(len({(e['cam'], e['key']) for e in items}) == len(items) == read(BASE/'done.json')['count'], BASE)
    require(Counter(e['cam'] for e in items) == {'435le': 238, 'FemtoBolt': 179}, BASE)
    return dict(source, version=45, source_run=9, title='差集消歧 · V45')


def verify_sources(items):
    cached = read(RAW / 'verified.json')
    require(len(cached) == len(items), 'SAM replay is incomplete')
    for i, (entry, row) in enumerate(zip(items, cached)):
        name = Path(entry['cam']) / entry['key']
        require((row['index'], row['camera'], row['frame']) == (i, entry['cam'], entry['key']), name)
        require((RAW / name.with_suffix('.npz')).is_file(), name)
        status = read(BASE/'frames'/name/'status.json')
        require((row['raw'], row['kept']) == (status['raw'], status['selected']), (i, 'SAM counts'))
    return cached


def verify_trace(before, after, raw, trace):
    """Return the V44 rejection associated with each re-admitted SAM ID."""
    require(len(raw) == len(trace), 'SAM count changed')
    require([r['instance_id'] for r in raw if r['decision'] is None] == list(before),
            'Inconsistent V44 trace')
    require([r['instance_id'] for r in trace if r['decision'] is None] == list(after),
            'V45 output must follow the original SAM ranking')
    require([k for k in after if k in before] == list(before), 'Missing or reordered V44 IDs')
    restored = {}
    for a,b in zip(raw,trace):
        ident = a['instance_id']
        require(all(a[k] == b[k] for k in ('instance_id', 'confidence', 'bounds', 'paths')),
                (ident, 'Original SAM observation changed'))
        if ident in after and ident not in before:
            rec = after[ident]
            require(a['decision'] and b.get('previous_decision') == a['decision'] and
                    rec['valid_pose_6d'] and (rec.get('recovery') or {}).get('accepted') is True,
                    (ident, 'Missing original rejection or verified recovery'))
            restored[ident] = dict(instance_id=ident, confidence=a['confidence'], valid_pose_6d=False,
                                   valid_grasp_reference=False, failure_reason=a['decision']['reason'])
        else:
            require(a['decision'] == b['decision'], (ident, 'Unrelated trace decision changed'))
    return restored


def compare(i, entry, old, new, audit, projection, *, selected44=True):
    ident = old['instance_id']
    require(ident == new['instance_id'] and new['confidence'] == old['confidence'] and
            audit['reason'] == new['failure_reason'], (i, ident, 'candidate mismatch'))
    check_pose(new, projection)
    if old['valid_pose_6d']:
        # Check numerical identity, including A/B order and the orientation angles.
        for field in ('valid_pose_6d', 'valid_grasp_reference', 'failure_reason', 'pose_6d',
                      'rotation_matrix', 'transformation_matrix', 'body_corners', 'body_corners_3d_mm',
                      'model_width_length_mm', 'measured_width_length_mm', 'observed_width_edge_centers',
                      'grasp_reference_edge_indices', 'grasp_references'):
            require(new.get(field) == old[field], (i, ident, 'V44 prediction changed', field))
    elif new['valid_pose_6d']:
        require(new.get('recovery'), (i, ident, 'Missing recovery provenance'))
    if new['valid_pose_6d']:
        require(new['points'] > 0, (i, ident, 'missing PLY points'))
    row = dict(index=i, camera=entry['cam'], frame=entry['key'], box=ident,
               selected44=selected44, selected45=True)
    for v, rec in [('44', old), ('45', new)]:
        row.update({'pose'+v: rec['valid_pose_6d'], 'ref'+v: rec['valid_grasp_reference'],
                    'reason'+v: rec['failure_reason'], 'points'+v: rec.get('points', 0)})
    row['pose_gained'] = row['pose45'] and not row['pose44']
    row['ref_gained'] = row['ref45'] and not row['ref44']
    row['model_width45'], row['model_length45'] = new.get('model_width_length_mm') or [None, None]
    recovery = new.get('recovery') or {}
    row['method'] = recovery.get('method')
    row['children'] = ' '.join(map(str, recovery.get('children') or []))
    row['recovery'] = json.dumps(recovery, ensure_ascii=False, allow_nan=False,
                                 separators=(',', ':')) if recovery else ''
    return row


def verify_output(name, stage, rows, total):
    archive = Path('masks') / name.with_suffix('.npz')
    with np.load(BASE / archive) as old, np.load(stage / archive) as new:
        require(np.array_equal(old['shape'], new['shape']), (name, 'mask resolution'))
        before, after = old['bits'], new['bits']
        ids = [f'box_{j:02d}' for j in new['ids']]
        prior = [f'box_{j:02d}' for j in old['ids']]
        require(ids == [r['box'] for r in rows] and len(ids) == len(after) and
                prior == [r['box'] for r in rows if r['selected44']] and len(prior) == len(before),
                (name, 'mask order'))
        masks = dict(zip(prior,before))
        for record, b in zip(rows, after):
            if not record['pose_gained']:
                require(np.array_equal(masks[record['box']], b), (name, record['box'], 'V44 mask changed'))
    pts = read_ply(stage/'frames'/name/'instances.ply')
    require(len(pts) == total and np.isfinite(pts['xyz']).all() and (pts['xyz'][:,2] > 0).all()
            and (pts['pixel'][1:] > pts['pixel'][:-1]).all(), (name, 'invalid or duplicated PLY points'))
    counts = np.bincount(pts['label'])
    require({i:int(counts[i]) for i in np.flatnonzero(counts)} ==
            {int(r['box'][4:]):r['points45'] for r in rows if r['pose45']}, (name, 'PLY labels'))


def process(job):
    from woodbox.mask_recovery import run
    work, i, entry, fill = job
    cam, key = entry['cam'], entry['key']
    name = Path(cam) / key
    stage = work / DEST.name
    prev, new = [p / 'frames' / name for p in (BASE, stage)]
    for ext in ('jpg','ply'):
        rel = Path('input') / name.with_suffix('.'+ext)
        require(digest(BASE / rel) == entry[ext], rel)
        link(BASE / rel, stage / rel)
    raw = name.with_suffix('.npz')
    link(RAW / raw, stage / 'raw_masks' / raw)
    for asset in ('rgb.jpg','thumb.jpg'):
        link(prev / asset, new / asset)
    # V45 can re-admit suppressed IDs. Never expose the V44 trace inode to a writer.
    baseline_hash = digest(prev/'trace.json')
    shutil.copyfile(prev/'trace.json', new/'trace.json')

    rel = Path('input') / name.with_suffix('.jpg')
    status = run((cam, stage / rel, stage), save_views=True, min_pair_fill=fill)
    old, result = [read(p / 'result.json') for p in (prev, new)]
    for version, data in ((44,old),(45,result)):
        require((data['version'], data['min_pair_fill'], data['frame']) == (version,fill,key), name)
    require(result['grasp_ready'] is False and Path(result['image']) == stage / rel and
            result['registration'] == dict(old['registration'], source_ply=str((stage/rel).with_suffix('.ply'))),
            (name, 'registration'))
    for field in ('coordinate_frame','length_unit','model_width_length_mm','rotation_convention'):
        require(result[field] == old[field], (name, field))

    # Run the website's own recomputation while its paths are still private.
    output = work / 'analysis' / name
    evidence = build(new, output)
    audit = evidence['boxes']
    projection = np.asarray(evidence['projection']['ray_to_working_pixel'])
    before, after = [{r['instance_id']:r for r in d['instances']} for d in (old,result)]
    require(after.keys() == audit.keys() and len(before) == len(old['instances']) and
            len(after) == len(result['instances']), (name, 'mask IDs'))
    require(digest(prev/'trace.json') == baseline_hash, (name, 'V44 trace changed'))
    restored = verify_trace(before, after, read(prev/'trace.json'), read(new/'trace.json'))
    prior = {**before, **restored}
    rows = [compare(i, entry, prior[k], after[k], audit[k], projection, selected44=k in before)
            for k in after]
    require((sum(r['pose45'] for r in rows), sum(r['ref45'] for r in rows),
             sum(r['points45'] for r in rows), result['cloud_points']) ==
            (status['poses'], status['pairs'], status['points'], status['points']), (name, 'counts'))
    verify_output(name, stage, rows, status['points'])
    result['image'] = str(DEST / rel)
    result['registration']['source_ply'] = str((DEST / rel).with_suffix('.ply'))
    save(new / 'result.json', result)
    for p in (output/'audit.json', new/'result.json'):
        require(str(work).encode() not in p.read_bytes(), (name, 'temporary path in export'))
    save(new / 'status.json', dict(raw=read(prev/'status.json')['raw'], selected=len(rows),
                                   poses=status['poses'], refs=status['pairs'], points=status['points']))
    return rows, sum(deduplicate(new / a, prev / a) for a in (*ASSETS, 'trace.json'))


def summary(rows):
    added = [r for r in rows if not r['selected44']]
    gained = [r for r in rows if r['pose_gained']]
    stats = dict(candidates=len(rows), candidates44=len(rows)-len(added), candidates45=len(rows),
                 added_candidates=len(added), added_from=dict(Counter(r['reason44'] for r in added)),
                 gained_by_method=dict(Counter(r['method'] or 'unspecified' for r in gained)),
                 gained_from=dict(Counter(r['reason44'] or 'unspecified' for r in gained)),
                 recovery_records=sum(bool(r['recovery']) for r in rows))
    for ver in ('44','45'):
        stats['poses'+ver] = sum(r['pose'+ver] for r in rows)
        stats['refs'+ver] = sum(r['ref'+ver] for r in rows)
        stats['reasons'+ver] = dict(Counter(r['reason'+ver] or 'reference'
                                             for r in rows if r['selected'+ver]))
    for key in ('pose','ref'):
        stats[key+'_gained'] = sum(r[key+'_gained'] for r in rows)
        stats[key+'_lost'] = sum(r[key+'44'] and not r[key+'45'] for r in rows)
        stats[key+'_gained_frames'] = len({r['index'] for r in rows if r[key+'_gained']})
        require(stats[key+'_lost'] == 0, key+' regression')
    return stats


def generate(work, mf, workers):
    import detect37
    stage = work / DEST.name
    items = mf['items']
    sam = verify_sources(items)
    detect37.CACHE = stage / 'masks'
    os.environ['WOODBOX37_CACHE'] = str(detect37.CACHE)
    jobs = [(work, i, entry, mf['min_pair_fill']) for i, entry in enumerate(items)]
    start = monotonic()
    rows, saved = [], 0
    with ProcessPoolExecutor(workers) as pool:
        for n, (entries, reused) in enumerate(pool.map(process, jobs), 1):
            rows.extend(entries)
            saved += reused
            if n == 1 or n % 25 == 0 or n == len(items):
                print(n, '/', len(items), 'frames', round(monotonic()-start, 1), 's',
                      'poses', sum(r['pose45'] for r in rows), 'refs', sum(r['ref45'] for r in rows),
                      'gained', sum(r['pose_gained'] for r in rows), flush=True)
    report = dict(frames=len(items), raw=sum(r['raw'] for r in sam), shared_export_bytes=saved,
                  total=summary(rows))
    require(sum(r['kept'] for r in sam) == report['total']['candidates44'], 'V44 candidate count changed')
    for cam, count in Counter(e['cam'] for e in items).items():
        report[cam] = dict(summary([r for r in rows if r['camera']==cam]), frames=count)
    write_csv(work / 'instances.csv', rows)
    with (work/'gained.csv').open('w', newline='', encoding='utf-8-sig') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(r for r in rows if r['pose_gained'])
    save(work / 'stats.json', report)
    coarse = evaluate_runs(BASE, stage)
    coarse['runs']['candidate'] = str(DEST)
    save(work / 'coarse.json', coarse)
    save(stage/'raw_masks'/'verified.json', sam)
    save(stage/'verified.json', dict(read(BASE/'verified.json'), source_run=9, reviews_copied=0,
         replayed=len(items), model_wh_mm=[340,390], shared_export_bytes=saved,
         verified_raw_masks=report['raw'], unchanged_poses=report['total']['poses44'],
         unchanged_reference_pairs=report['total']['refs44']))
    save(stage/'done.json', dict(count=len(items)))
    save(stage/'manifest.json', mf)
    print(report, flush=True)


def vacant(path):
    require(not os.path.lexists(path), ('Will not overwrite', path))


def publish(mf):
    stage = LOG / DEST.name
    verified = read(stage/'verified.json')
    total = read(LOG/'stats.json')['total']
    require(read(stage/'manifest.json') == mf and verified['replayed'] == len(mf['items']) and
            verified['unchanged_poses'] == total['poses44'] and not total['pose_lost'] and
            verified['unchanged_reference_pairs'] == total['refs44'] and not total['ref_lost'],
            'Incomplete run or changed baseline')
    for e in mf['items']:
        name = Path(e['cam']) / e['key']
        for path in [LOG/'analysis'/name/'audit.json', stage/'masks'/name.with_suffix('.npz'),
                     stage/'raw_masks'/name.with_suffix('.npz'), stage/'frames'/name/'status.json',
                     stage/'frames'/name/'result.json', stage/'frames'/name/'trace.json',
                     *(stage/'frames'/name/a for a in ASSETS)]:
            require(path.is_file() and path.stat().st_size, path)
    vacant(ANALYSIS)
    vacant(DEST)
    (LOG/'analysis').rename(ANALYSIS)
    try:
        stage.rename(DEST)
    except OSError:
        ANALYSIS.rename(LOG/'analysis')
        raise
    print('Published', DEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--publish', action='store_true', help='Publish the already verified stage')
    args = parser.parse_args()
    mf = manifest()
    with (EXP/'.geometry_45.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        vacant(DEST)
        vacant(ANALYSIS)
        if args.publish:
            publish(mf)
        else:
            vacant(LOG)
            with TemporaryDirectory(prefix='.building_45-', dir=EXP) as tmp:
                work = Path(tmp)/LOG.name
                generate(work,mf,args.workers)
                vacant(LOG)
                work.rename(LOG)
                print('Staged at', LOG)


if __name__=='__main__':
    main()
