"""Replay the V56 input archive using dense plane samples and contour cross-sections.

From the project root:
    ../woodbox_runtime_1/bin/python -B -u scripts/geometry_batch_57.py --frame 49
    ../woodbox_runtime_1/bin/python -B -u scripts/geometry_batch_57.py --workers 9

Use --check-current after publication to replay the archived masks and check every result.
The completed batch and its replay live under experiments/geometry_57_1.
This command leaves the website registry and previous runs untouched.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from geometry_batch_50 import prepare, check_new, verify_points
from visibility_batch import ASSETS, EXP, build, deduplicate, np, read, require, save

BASE = EXP / 'ui_20'
LOG = EXP / 'geometry_57_1'
DEST = LOG / 'ui_21'


def source_manifest():
    mf = read(BASE / 'manifest.json')
    items = mf['items']
    sam = read(BASE / 'raw_masks/verified.json')
    require((BASE.name, mf['version']) in (('ui_20',56),('ui_21',57)) and mf['folder_only'] and mf['min_pair_fill'] == .70
            and len(sam) == len(items) == read(BASE / 'done.json')['count'] == 417
            and len({(e['cam'], e['key']) for e in items}) == len(items)
            and Counter(e['cam'] for e in items) == {'435le': 238, 'FemtoBolt': 179},
            'Unexpected input archive')
    collection = EXP.parent / 'datasets' / mf['dataset']
    with (collection / 'pairs.csv').open(encoding='utf-8-sig', newline='') as stream:
        index = {(r['camera'], r['frame']): (r['rgb_sha256'], r['ply_sha256'])
                 for r in csv.DictReader(stream)}
    require(index == {(e['cam'], e['key']): (e['jpg'], e['ply']) for e in items},
            'RGB or PLY fingerprint mismatch')
    mf.update(version=57, source_run=int(BASE.name[3:]), rgb_edges='joint_fit',
              title='V57 板面加密采样与截面四边拟合')
    return mf, sam


def check_fitted_box(name, row):
    """Check both A/B midpoints and their distance against this fitted face."""
    ctx = (name, row['instance_id'])
    # A recovered mask records its provenance separately from the actual fit.
    source = 'mask_recovery' if row.get('recovery',{}).get('accepted') else 'section_rim'
    require(row['geometry_source'] == source and row['template_fit']['method'] == 'section_rim',
            (ctx, 'unexpected localization method'))
    width, length = row['model_width_length_mm']
    corners = np.asarray(row['body_corners_3d_mm'], float)
    edge_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    require(np.allclose(edge_lengths, [width, length, width, length], rtol=0, atol=.01),
            (ctx, '3D corners do not follow the fitted size'))
    key = 'grasp_references' if row['valid_grasp_reference'] else 'observed_width_edge_centers'
    points = row[key]
    require([pt['edge_index'] for pt in points] == [0, 2], (ctx, 'A/B order'))
    ab = np.asarray([pt['camera_mm'] for pt in points], float)
    require(np.allclose(ab, (corners[::2] + corners[1::2]) / 2, rtol=0, atol=.01)
            and np.isclose(np.linalg.norm(ab[1]-ab[0]), length, rtol=0, atol=.01),
            (ctx, 'A/B mismatch'))


def check_sampling(ctx, box, shape):
    """Validate the recorded plane gate and source pixels for each localized box."""
    gate = box['plane_gate_mm']
    rounds = box['rounds']
    require(np.isfinite(gate) and gate>0 and rounds and rounds[-1][0]==gate,
            (ctx,'plane gate differs from the final refinement threshold'))
    count, inliers = box['edge_sample_count'], box['edge_inlier_count']
    require(type(count) is int and type(inliers) is int and 0<=inliers<=count,
            (ctx,'invalid edge sample or inlier counts'))
    points = np.asarray(box['edge_samples'], dtype=float)
    require((count==0 and len(points)==0) or
            (points.ndim==2 and points.shape[1]==2 and 0<len(points)<=count
             and np.isfinite(points).all() and (points>=0).all()
             and (points<np.asarray(shape)[::-1]).all()),
            (ctx,'invalid edge samples in the working pixel grid'))


def process(job):
    from woodbox import dense_plane

    work, i, entry, fill, archived = job
    stage = work / DEST.name
    name, rgb, trace = prepare(stage, i, entry, fill, archived, source=BASE)
    d = stage / 'frames' / name
    status = dense_plane.run((entry['cam'], rgb, stage), save_views=True, min_pair_fill=fill)
    doc = read(d / 'result.json')
    reg = doc['registration']
    require((doc['version'], doc['min_pair_fill'], doc['grasp_ready'], doc['rgb_edges'])
            == (57, fill, False, 'joint_fit')
            and doc['frame'] == entry['key'] and reg['camera'] == entry['cam']
            and Path(doc['image']) == rgb and Path(reg['source_ply']) == rgb.with_suffix('.ply')
            and reg['status'] == 'sampled_alignment_passed' and reg['input_unit'] == 'm'
            and reg['algorithm_unit'] == 'mm' and doc['length_unit'] == 'mm',
            (name, 'registration or version'))

    output = work / 'analysis' / name
    audit = build(d, output)
    # check_new validates the SAM trace, pose, observed dimensions, projection,
    # depth checks and rejection records. V57 fits both dimensions independently.
    check_new(d, doc, audit['boxes'], trace, audit['projection']['ray_to_working_pixel'],
              rigid=False)
    rows = doc['instances']
    poses = [r for r in rows if r['valid_pose_6d']]
    refs = [r for r in poses if r['valid_grasp_reference']]
    for row in poses:
        check_fitted_box(name, row)
        box = audit['boxes'][row['instance_id']]
        check_sampling((name,row['instance_id']), box, reg['working_shape'])
        sections = np.asarray(box['section_lines'], dtype=float)
        require(sections.ndim == 2 and sections.shape[1] == 4 and len(sections) > 0
                and np.isfinite(sections).all(), (name, row['instance_id'], 'section sampling'))
        require(not {'initial_mm', 'cloud_quad', 'seed_quad', 'seed_span_mm'}.intersection(box['template_fit']),
                (name, row['instance_id'], 'unexpected preliminary rectangle'))
    require((len(poses), len(refs), sum(r.get('points', 0) for r in rows)) ==
            (status['poses'], status['pairs'], status['points']), (name, 'counts'))
    verify_points(name, stage, doc, status['points'])
    final = DEST / rgb.relative_to(stage)
    doc['image'] = str(final)
    reg['source_ply'] = str(final.with_suffix('.ply'))
    save(d / 'result.json', doc)
    for path in (output / 'audit.json', d / 'result.json'):
        require(str(work).encode() not in path.read_bytes(), (name, 'temporary path in export'))
    stats = dict(raw=len(trace), selected=len(rows), poses=len(poses), refs=len(refs),
                 points=status['points'])
    save(d / 'status.json', stats)
    stats['frames_with_pose'] = int(bool(poses))
    stats['frames_with_ref'] = int(bool(refs))
    stats['shared_bytes'] = sum(deduplicate(d/f, BASE/'frames'/name/f)
                                for f in (*ASSETS, 'rgb.jpg', 'thumb.jpg', 'trace.json'))
    return stats


def probe_frame(index):
    """Exercise preparation, geometry, replay, export and checks without publishing."""
    import detect37
    mf, sam = source_manifest()
    require(0 <= index < len(mf['items']), 'Frame index is out of range')
    e = mf['items'][index]
    with TemporaryDirectory(prefix='.probe_57-',dir=EXP) as tmp:
        work = Path(tmp)
        stage = work / DEST.name
        stage.mkdir()
        detect37.CACHE = stage/'masks'
        os.environ['WOODBOX37_CACHE'] = str(detect37.CACHE)
        save(stage/'manifest.json', mf)
        stats = process((work,index,e,mf['min_pair_fill'],sam[index]))
        print(index,e['cam'],e['key'],stats)
        d = stage/'frames'/e['cam']/e['key']
        for row in read(d/'result.json')['instances']:
            print(row['instance_id'],row['failure_reason'] or 'ok',row.get('model_width_length_mm'),
                  [p['camera_mm'] for p in row.get('grasp_references', [])])


def main(workers):
    import detect37

    require(not os.path.lexists(LOG), 'Refusing to replace an existing V57 run')
    mf, sam = source_manifest()
    items = mf['items']
    with TemporaryDirectory(prefix='.building_57-', dir=EXP) as tmp:
        work = Path(tmp) / LOG.name
        stage = work / DEST.name
        stage.mkdir(parents=True)
        detect37.CACHE = stage / 'masks'
        os.environ['WOODBOX37_CACHE'] = str(detect37.CACHE)
        save(stage / 'manifest.json', mf)
        jobs = [(work, i, e, mf['min_pair_fill'], sam[i]) for i, e in enumerate(items)]
        start = monotonic()
        total = Counter()
        with ProcessPoolExecutor(workers) as pool:
            for n, stats in enumerate(pool.map(process, jobs), 1):
                total.update(stats)
                if n == 1 or not n % 25 or n == len(items):
                    print(n, '/', len(items), round(monotonic()-start, 1), 's',
                          total['poses'], total['refs'], flush=True)
        save(stage / 'raw_masks/verified.json', sam)
        save(stage / 'verified.json', dict(
            pairs=len(items), reviews_copied=0, source_run=int(BASE.name[3:]), sha256_checked=True,
            replayed=len(items), verified_raw_masks=total['raw'], checked_poses=total['poses'],
            checked_plane_audits=total['poses'],
            checked_reference_pairs=total['refs'], nominal_wh_mm=[340, 390], variable_size=True))
        save(stage / 'done.json', dict(count=len(items)))
        save(work / 'stats.json', dict(frames=len(items), **total))
        work.rename(LOG)
        print(dict(total))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=9)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--frame',type=int,help='Run one zero-based frame index in temporary storage')
    mode.add_argument('--check-current',action='store_true',
                        help='Re-run from the published inputs in temporary storage, compare with the 417 current results')
    args=parser.parse_args()
    if args.frame is not None:
        probe_frame(args.frame)
    elif args.check_current:
        # The verified V57 archive is self-contained even after earlier runs retire.
        BASE = EXP / 'ui_21'
        with TemporaryDirectory(prefix='.verify_57-',dir=EXP) as tmp:
            LOG = Path(tmp)/'fresh'
            DEST = LOG/BASE.name
            main(args.workers)
            for e in read(BASE/'manifest.json')['items']:
                rel = Path('frames')/e['cam']/e['key']/'result.json'
                before,after = read(BASE/rel),read(DEST/rel)
                for r in (before,after):
                    r.pop('image')
                    r['registration'].pop('source_ply')
                require(before==after,(rel,'non-reproducible geometry'))
                audit_path=Path(e['cam'])/e['key']/'audit.json'
                published=read(EXP/'analysis_1'/BASE.name/audit_path)['boxes']
                fresh=read(LOG/'analysis'/audit_path)['boxes']
                for k,box in published.items():
                    for field in ('normal','offset','noise','plane_gate_mm','rounds',
                                  'edge_sample_count','edge_inlier_count','edge_samples'):
                        require(box.get(field)==fresh[k].get(field),
                                (rel,k,field,'non-reproducible plane diagnostics'))
            print('Verified all published instances, measurements and decisions')
    else:
        main(args.workers)
