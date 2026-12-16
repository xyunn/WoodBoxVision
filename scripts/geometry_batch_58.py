"""Replay the V57 input archive using RGB-first cross-sections and XYZ confirmation.

From the project root:
    ../woodbox_runtime_1/bin/python -B -u scripts/geometry_batch_58.py --frame 413
    ../woodbox_runtime_1/bin/python -B -u scripts/geometry_batch_58.py --workers 9

Use --check-current after publication to replay the archived masks and check every result.
The completed batch and its replay live under experiments/geometry_58_1.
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
from geometry_batch_57 import check_fitted_box, check_sampling
from visibility_batch import ASSETS, EXP, build, deduplicate, np, read, require, save

BASE = EXP / 'ui_21'
LOG = EXP / 'geometry_58_1'
DEST = LOG / 'ui_22'


def source_manifest():
    mf = read(BASE / 'manifest.json')
    items = mf['items']
    sam = read(BASE / 'raw_masks/verified.json')
    require((BASE.name, mf['version']) in (('ui_21',57),('ui_22',58)) and mf['folder_only'] and mf['min_pair_fill'] == .70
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
    mf.update(version=58, source_run=int(BASE.name[3:]), rgb_edges='joint_fit',
              title='V58 RGB 优先选边与点云复核')
    return mf, sam


def check_edges(ctx, row, box):
    fit = row['template_fit']
    require(fit.get('edge_policy') == 'rgb_first' and
            all(box['template_fit'].get(k)==v for k,v in fit.items()),
            (ctx, 'unexpected edge policy or replay mismatch'))
    for name,limit in (('rgb_candidates',65),('rgb_fit_stations',65),('native_rgb_stations',83)):
        counts = fit[name]
        require(len(counts)==4 and all(type(n) is int and 0 <= n <= limit for n in counts),
                (ctx,name,'invalid RGB station counts'))
    require(all(n<=c for n,c in zip(fit['rgb_fit_stations'],fit['rgb_candidates'])) and
            sum(fit['rgb_fit_stations'])==len(box['section_rgb_uv']),
            (ctx,'RGB evidence and overlay differ'))
    for field,stations in [('rgb_share','rgb_fit_stations'),('native_rgb_share','native_rgb_stations')]:
        share = fit[field]
        require(len(share)==4 and all(0. <= x <= 1. and (n or x==0.) for x,n in zip(share,fit[stations])),
                (ctx,field,'invalid RGB weight share'))


def process(job):
    from woodbox import rgb_first

    work, i, entry, fill, archived = job
    stage = work / DEST.name
    name, rgb, trace = prepare(stage, i, entry, fill, archived, source=BASE)
    d = stage / 'frames' / name
    status = rgb_first.run((entry['cam'], rgb, stage), save_views=True, min_pair_fill=fill)
    doc = read(d / 'result.json')
    reg = doc['registration']
    require((doc['version'], doc['min_pair_fill'], doc['grasp_ready'], doc['rgb_edges'])
            == (58, fill, False, 'joint_fit')
            and doc['frame'] == entry['key'] and reg['camera'] == entry['cam']
            and Path(doc['image']) == rgb and Path(reg['source_ply']) == rgb.with_suffix('.ply')
            and reg['status'] == 'sampled_alignment_passed' and reg['input_unit'] == 'm'
            and reg['algorithm_unit'] == 'mm' and doc['length_unit'] == 'mm',
            (name, 'registration or version'))

    output = work / 'analysis' / name
    audit = build(d, output)
    # check_new validates the SAM trace, pose, observed dimensions, projection,
    # depth checks and rejection records. V58 fits both dimensions independently.
    check_new(d, doc, audit['boxes'], trace, audit['projection']['ray_to_working_pixel'],
              rigid=False)
    rows = doc['instances']
    poses = [r for r in rows if r['valid_pose_6d']]
    refs = [r for r in poses if r['valid_grasp_reference']]
    for row in poses:
        check_fitted_box(name, row)
        box = audit['boxes'][row['instance_id']]
        check_sampling((name,row['instance_id']), box, reg['working_shape'])
        check_edges((name,row['instance_id']), row, box)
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
    with TemporaryDirectory(prefix='.probe_58-',dir=EXP) as tmp:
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

    require(not os.path.lexists(LOG), 'Refusing to replace an existing V58 run')
    mf, sam = source_manifest()
    items = mf['items']
    with TemporaryDirectory(prefix='.building_58-', dir=EXP) as tmp:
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
            checked_plane_audits=total['poses'], checked_edge_audits=total['poses'],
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
        # The verified V58 archive is self-contained even after earlier runs retire.
        BASE = EXP / 'ui_22'
        with TemporaryDirectory(prefix='.verify_58-',dir=EXP) as tmp:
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
                                  'edge_sample_count','edge_inlier_count','edge_samples',
                                  'section_depth_uv','section_rgb_uv','template_fit'):
                        require(box.get(field)==fresh[k].get(field),
                                (rel,k,field,'non-reproducible plane or RGB diagnostics'))
            print('Verified all published instances, measurements and decisions')
    else:
        main(args.workers)
