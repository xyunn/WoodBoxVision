"""Replay paired V41 frames with V42, preserving V40 and V41 as immutable baselines.

Run from the project root with ../woodbox_runtime_1/bin/python -B scripts/visibility_batch.py
Use --refresh only to rebuild this script's own V42 output.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'
OLD, BASE, DEST = (EXP / ('ui_' + str(i)) for i in (4, 5, 6))
LOG = EXP / 'visibility_42'
sys.path[:0] = [str(ROOT / 'woodbox_ui'), str(EXP / 'size_geometry_37'), str(ROOT), str(ROOT / 'scripts')]
os.environ['WOODBOX37_CACHE'] = str(DEST / 'masks')
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import cv2
import numpy as np
from field_batch import digest, link
from replay import build, OUT
from evaluate_scenes import evaluate_runs

cv2.setNumThreads(1)
BLOCKED = 'foreground_occlusion'
VERSIONS = ('40', '41', '42')
ASSETS = ('instances.ply', 'final_result.jpg', 'ply_overlay.jpg', 'comparison.jpg')


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def require(test, context):
    if not test:
        raise RuntimeError(str(context))


def reserve(refresh):
    previous, source = [read(p / 'manifest.json') for p in (OLD, BASE)]
    items = source['items']
    require((previous['version'], source['version']) == (40, 41), 'Unexpected baseline versions')
    require(previous['items'] == items and previous['min_pair_fill'] == source['min_pair_fill'] == .70,
            'Baselines have different inputs or mask thresholds')
    require(len(items) == len({(r['cam'], r['key']) for r in items}) == 500, 'Invalid manifest')
    manifest = dict(title='三维遮挡复核 · V42', version=42, baseline=5, min_pair_fill=.70, items=items)
    marker = DEST / '.visibility_42.json'
    identity = dict(owner=Path(__file__).name, version=42,
                    sources=[digest(p / 'manifest.json') for p in (OLD, BASE)])
    if refresh:
        require(not DEST.is_symlink() and marker.is_file() and read(marker) == identity,
                'Only the V42 batch created by this script can be refreshed')
        old = DEST / 'manifest.json'
        require(not old.exists() or read(old) == manifest, 'V42 manifest changed')
        require(not (DEST / 'pid').exists(), 'This is an uploaded batch')
    else:
        DEST.mkdir(exist_ok=False)
        save(marker, identity)
    return manifest


def check_pose(row):
    ident = row['instance_id']
    require(not row['grasp_ready'], ident)
    if not row['valid_pose_6d']:
        require(not row['valid_grasp_reference'] and not row.get('grasp_references'), ident)
        return
    points = np.asarray(row['body_corners_3d_mm'])
    mat = np.asarray(row['transformation_matrix'])
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    require(np.allclose(lengths, [340,390,340,390], atol=.01), (ident, lengths))
    require(np.allclose(mat[:3,3], points.mean(axis=0), atol=.01), (ident, 'center'))
    require(np.isclose(np.linalg.det(mat[:3,:3]), 1., atol=1.e-5), (ident, 'rotation'))
    refs = row['grasp_references']
    require(len(refs) == (2 if row['valid_grasp_reference'] else 0), (ident, 'references'))
    for ref in refs:
        j = ref['edge_index']
        require(j in (0,2) and np.allclose(ref['camera_mm'], points[j:j+2].mean(axis=0), atol=.01),
                (ident, 'reference midpoint'))
    review = row.get('occlusion_review') or {}
    if review.get('kind') == 'separated_projection' or row['failure_reason'] == 'projection_reference_withheld':
        require(not refs and not row['valid_grasp_reference'], (ident, 'projection cannot authorize references'))


def record(i, entry, records, audits):
    key = records[0]['instance_id']
    row = dict(index=i, camera=entry['cam'], frame=entry['key'], box=key, scene4=4 in entry['scenes'])
    for v, rec, audit in zip(VERSIONS, records, audits, strict=True):
        require(rec['instance_id'] == key, (entry['key'], key))
        review = rec.get('occlusion_review') or audit.get('occlusion_review') or {}
        raw = review.get('raw_ratio', audit.get('occlusion'))
        regions = review.get('regions', [])
        # Report the dominant remaining component, never add component areas.
        region = max((p for p in regions if p.get('reason') != 'neighbor_step'),
                     key=lambda p:p.get('fraction',0), default=regions[0] if regions else {})
        dims = rec.get('measured_width_length_mm') or audit.get('dims') or [None,None]
        values = dict(pose=rec['valid_pose_6d'], ref=rec['valid_grasp_reference'],
                      reason=rec['failure_reason'], width=dims[0], length=dims[1],
                      raw=raw, remaining=review.get('remaining_ratio',raw),
                      occlusion_kind=review.get('kind'), occlusion_reason=region.get('reason'),
                      checked=bool(audit.get('foreground') is not None or review))
        for field in ('neighbor','span','edge','inward_p95_mm','spread_mm','height_step_mm',
                      'outside_ratio','margin_mm','core_ratio','board_support',
                      'model_inside_points','model_outside_points',
                      'height_median_mm','separation_mm','nominal_separation_mm','top_support'):
            values[field] = region.get(field)
        row.update({k+v: val for k,val in values.items()})
    current = records[-1]
    check_pose(current)
    before = records[1]
    require(before['valid_grasp_reference'] == current['valid_grasp_reference'], (i,key,'grasp flag'))
    if before['valid_pose_6d']:
        require(current['valid_pose_6d'] and before['transformation_matrix']==current['transformation_matrix']
                and before['body_corners']==current['body_corners']
                and before['grasp_references']==current['grasp_references'], (i,key,'previous geometry'))
    elif current['valid_pose_6d']:
        require(before['failure_reason']==BLOCKED and current['failure_reason']=='projection_reference_withheld'
                and not current.get('grasp_references'),(i,key,'unsafe new result'))
    row.update(center_delta_mm=None, axis_delta_deg=None)
    if row['pose41'] and row['pose42']:
        a,b = [np.asarray(r['transformation_matrix']) for r in records[1:]]
        row['center_delta_mm'] = float(np.linalg.norm(a[:3,3] - b[:3,3]))
        cosine = float(np.clip(abs(a[:3,0] @ b[:3,0]), 0., 1.))
        row['axis_delta_deg'] = float(np.rad2deg(np.arccos(cosine)))
    return row


def deduplicate(staged, previous):
    """Replace a complete, byte-verified private export, never edit a source inode."""
    size = staged.stat().st_size
    require(size > 0 and staged.stat().st_nlink == 1, staged)
    if size == previous.stat().st_size and digest(staged) == digest(previous):
        staged.unlink()
        link(previous, staged)
        return size
    return 0


def process(job):
    from woodbox.visibility import run
    stage, i, entry = job
    cam, key = entry['cam'], entry['key']
    name = Path(cam) / key
    first, prev, new = [p / 'frames' / name for p in (OLD, BASE, stage)]
    for ext in ('jpg','ply'):
        relative = Path('input') / name.with_suffix('.'+ext)
        source = BASE / relative
        require(digest(source) == entry[ext], source)
        link(source, DEST / relative)
    mask = Path('masks') / name.with_suffix('.npz')
    for rel in (mask, Path('frames') / name / 'trace.json'):
        require(digest(BASE / rel) == digest(OLD / rel), rel)
    link(BASE / mask, DEST / mask)
    for asset in ('rgb.jpg', 'thumb.jpg', 'trace.json'):
        link(prev / asset, new / asset)
    image = DEST / 'input' / name.with_suffix('.jpg')
    status = run((cam, image, stage), save_views=True, min_pair_fill=.70)
    results = [read(p / 'result.json') for p in (first, prev, new)]
    for v, result in zip(VERSIONS, results, strict=True):
        require((result['version'], result['min_pair_fill'], result['frame']) == (int(v),.70,key), name)
    result = results[-1]
    require(not result['grasp_ready'] and Path(result['image']) == image and
            Path(result['registration']['source_ply']) == image.with_suffix('.ply'), name)
    output = stage / 'analysis' / name
    audit = build(new, output)['boxes']
    for path in (output / 'audit.json', new / 'result.json'):
        require(str(stage).encode() not in path.read_bytes(), (name, 'temporary path in export'))
    audits = [read(OUT / p.name / name / 'audit.json')['boxes'] for p in (OLD, BASE)] + [audit]
    grouped = [{r['instance_id']:r for r in data['instances']} for data in results]
    for lookup, data in zip(grouped, results, strict=True):
        require(lookup.keys() == grouped[0].keys() and len(lookup)==len(data['instances']), name)
    rows = [record(i,entry,[d[k] for d in grouped],[b[k] for b in audits]) for k in grouped[0]]
    require((sum(r['pose42'] for r in rows),sum(r['ref42'] for r in rows)) ==
            (status['poses'],status['pairs']), (name,'status counts'))
    save(new / 'status.json',dict(raw=read(prev / 'status.json')['raw'], selected=len(rows),
                                 poses=status['poses'], refs=status['pairs'], points=status['points']))
    # Replay previews are writable caches and must not share inodes with V41.
    # The frame exports are immutable and all future refreshes use a fresh stage.
    saved = {a:deduplicate(new/a,prev/a) for a in ASSETS}
    return rows, saved


def transition(rows, old, new):
    before, after = 'reason'+old, 'reason'+new
    stay = [r for r in rows if r[before] == r[after] == BLOCKED]
    enter = [r for r in rows if r[before] != BLOCKED and r[after] == BLOCKED]
    leave = [r for r in rows if r[before] == BLOCKED and r[after] != BLOCKED]
    def reasons(group, field):
        default = 'reference' if field in (before,after) else 'unclassified'
        return dict(Counter(r[field] or default for r in group))
    result = dict(retained=len(stay), entered=len(enter), exited=len(leave), net=len(enter)-len(leave),
                  entered_from=reasons(enter,before), exited_to=reasons(leave,after),
                  entered_reasons=reasons(enter,'occlusion_reason'+new),
                  retained_reasons=reasons(stay,'occlusion_reason'+new),
                  exited_reasons=reasons(leave,'occlusion_reason'+old),
                  from_pose=sum(r['pose'+old] for r in enter),from_ref=sum(r['ref'+old] for r in enter),
                  to_pose=sum(r['pose'+new] for r in leave),to_ref=sum(r['ref'+new] for r in leave))
    for metric in ('pose','ref'):
        result[metric+'_gained'] = sum(not r[metric+old] and r[metric+new] for r in rows)
        result[metric+'_lost'] = sum(r[metric+old] and not r[metric+new] for r in rows)
    return result


def quantiles(values):
    vals = [v for v in values if v is not None]
    return dict(n=len(vals), median=float(np.median(vals)) if vals else None,
                p95=float(np.percentile(vals,95)) if vals else None, maximum=max(vals,default=None))


def summary(rows):
    s = dict(candidates=len(rows))
    for v in VERSIONS:
        s['poses'+v] = sum(r['pose'+v] for r in rows)
        s['refs'+v] = sum(r['ref'+v] for r in rows)
        s['blocked'+v] = sum(r['reason'+v] == BLOCKED for r in rows)
        s['checked'+v] = sum(r['checked'+v] for r in rows)
    s['v40_to_41'] = transition(rows,'40','41')
    s['v41_to_42'] = change = transition(rows,'41','42')
    for field in ('pose_gained','pose_lost','ref_gained','ref_lost'):
        s[field] = change[field]
    s.update(old_blocked=s['blocked41'],new_blocked=s['blocked42'],
             old_blocked_to_pose=change['to_pose'],old_blocked_to_ref=change['to_ref'],
             pose_to_blocked=change['from_pose'],
             projection_withheld=sum(r['reason42']=='projection_reference_withheld' for r in rows))
    for field in ('center_delta_mm','axis_delta_deg'):
        s[field] = quantiles(r[field] for r in rows)
    return s


def collect(rows, items):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['index']].append(row)
    frames = []
    for i,entry in enumerate(items):
        stats = summary(grouped[i])
        values = {k:v for k,v in stats.items() if isinstance(v,int)}
        for t in ('v40_to_41','v41_to_42'):
            for field in ('entered','retained','exited','net','from_pose','to_pose','from_ref','to_ref'):
                values[t+'_'+field] = stats[t][field]
        frames.append(dict(index=i,camera=entry['cam'],frame=entry['key'],scene4=4 in entry['scenes'],**values))
    changes = [r for r in rows if any(r[k+'41'] != r[k+'42'] for k in ('pose','ref','reason'))]
    report = dict(frames=len(items), changes=changes,per_frame=frames)
    groups = ['total','scene4'] + sorted({e['cam'] for e in items})
    for group in groups:
        ids = {f['index'] for f in frames if group=='total' or group==f['camera'] or (group=='scene4' and f['scene4'])}
        data = summary([r for r in rows if r['index'] in ids])
        data['frames'] = len(ids)
        data['changed_frames'] = len({r['index'] for r in changes if r['index'] in ids})
        report[group] = data
    report['scene4_frames'] = report['scene4']['frames']
    return report


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(stage, manifest, saved):
    for sub, dst in [('frames', DEST / 'frames'), ('analysis', OUT / DEST.name)]:
        for src in (stage / sub).glob('*/*/*'):
            target = dst / src.relative_to(stage / sub)
            target.parent.mkdir(exist_ok=True,parents=True)
            src.replace(target)
    for name in ('instances.csv','frames.csv','stats.json','coarse.json'):
        (stage / name).replace(LOG / name)
    count = len(manifest['items'])
    save(DEST/'verified.json',dict(pairs=count,replayed=count,sha256_checked=True,model_wh_mm=[340,390],
                                   shared_export_bytes=saved))
    save(DEST/'done.json',dict(count=count))
    save(DEST/'manifest.json',manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true',help='Rebuild only the V42 batch owned by this script')
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    LOG.mkdir(exist_ok=True)
    with (LOG/'.batch.lock').open('a') as lock, TemporaryDirectory(prefix='.pending-',dir=LOG) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = reserve(args.refresh)
        items = manifest['items']
        stage = Path(tmp)
        for sub in ('input','masks'):
            (stage/sub).symlink_to(DEST/sub,target_is_directory=True)
        jobs = [(stage,i,e) for i,e in enumerate(items)]
        jobs.sort(key=lambda j:(j[2]['cam']!='435le',4 not in j[2]['scenes']))
        rows, saved, files = [], Counter(), Counter()
        start = monotonic()
        with ProcessPoolExecutor(args.workers) as pool:
            for n,(entries,reused) in enumerate(pool.map(process,jobs),1):
                rows.extend(entries)
                saved.update(reused)
                files.update(k for k,num in reused.items() if num)
                if n%50==0:
                    s = summary(rows)
                    print(n,'frames',round(monotonic()-start,2),'s','poses',s['poses41'],s['poses42'],
                          'references',s['refs41'],s['refs42'],'occlusions',s['blocked41'],s['blocked42'],flush=True)
        rows.sort(key=lambda r:(r['index'],r['box']))
        report = collect(rows,items)
        report['shared_export_bytes'] = dict(saved)
        report['shared_exports'] = dict(files)
        write_csv(stage/'instances.csv',rows)
        write_csv(stage/'frames.csv',report['per_frame'])
        coarse = evaluate_runs(BASE,stage)
        coarse['runs']['candidate']=str(DEST)
        save(stage/'coarse.json',coarse)
        save(stage/'stats.json',report)
        publish(stage,manifest,dict(saved))
        from visibility_report import report as make_report
        make_report()
        for group in ('total','435le','FemtoBolt','scene4'):
            print(group,report[group],flush=True)


if __name__ == '__main__':
    main()

