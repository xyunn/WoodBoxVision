"""Replay native RGB, paired PLY and raw SAM3 masks through template-first V50.

  ../woodbox_runtime_1/bin/python -B -u scripts/geometry_batch_50.py --workers 9
  ../woodbox_runtime_1/bin/python -B scripts/geometry_batch_50.py --publish

Run from the project root. Historical results are read for comparison only
after localization and independent replay of the new candidate set. CSV
deltas are by original SAM3 ID within a frame, not physical crate tracks.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from geometry_batch_44 import check_pose
from geometry_batch_45 import vacant
from visibility_batch import (ASSETS, EXP, OUT, build, cv2, deduplicate, digest,
                              link, np, read, require, save, write_csv)
from replay import read_ply
from metric37 import raw_map
from proposals import select
from woodbox.mask_archive import load_raw
from woodbox.mask_recovery import outline

BASES = {47: EXP/'ui_11', 49: EXP/'ui_12'}
SOURCE = BASES[47]
DEST = EXP/'ui_13'
ANALYSIS = OUT/DEST.name
LOG = EXP/'geometry_50'


def manifest():
    source = read(SOURCE/'manifest.json')
    items = source['items']
    require(len({(e['cam'], e['key']) for e in items}) == len(items), 'Duplicate pair')
    require(Counter(e['cam'] for e in items) == {'435le': 238, 'FemtoBolt': 179}, 'Unexpected cameras')
    for v,p in BASES.items():
        data = read(p/'manifest.json')
        require(data['version']==v and data['items']==items and data['folder_only']
                and data['min_pair_fill']==.70 and read(p/'done.json')['count']==len(items),p)
    return dict(source, version=50, source_run=11, source_data='rgb_ply_raw_sam3_only',
                title='板面模板先配准再修边 · V50')


def prepare(stage, i, entry, fill, archived, *, source=SOURCE):
    """Build the UI trace from complete raw SAM observations, before geometry."""
    cam,key = entry['cam'],entry['key']
    name = Path(cam)/key
    rgb = stage/'input'/name.with_suffix('.jpg')
    for ext in ('jpg','ply'):
        rel = Path('input')/name.with_suffix('.'+ext)
        require(digest(source/rel) == entry[ext], rel)
        link(source/rel,stage/rel)
    rel = Path('raw_masks')/name.with_suffix('.npz')
    link(source/rel,stage/rel)
    image = cv2.imread(str(rgb))
    with np.load(stage/rel) as src:
        h,w = map(int,src['shape'])
    if (h,w)!=image.shape[:2]:
        image = cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    raw = load_raw(stage/rel,gray.shape)
    decisions,checks = {},{}
    kept = select(raw,None,gray,None,None,trace=decisions,min_pair_fill=fill,pair_checks=checks)
    require((i,cam,key,len(raw),len(kept)) ==
            tuple(archived[k] for k in ('index','camera','frame','raw','kept')),
            (name,'raw archive mismatch'))
    require(len(kept)+len(decisions)==len(raw),(name,'incomplete disambiguation'))
    trace = [dict(instance_id=f'box_{j:02d}',confidence=s,bounds=box,paths=outline(m.view('u1')),
                  decision=decisions.get(j)) for j,(box,s,_,m,_) in enumerate(raw,1)]
    for j,check in checks.items():
        trace[j-1]['pair_check'] = check
    d = stage/'frames'/name
    d.mkdir(parents=True)
    save(d/'trace.json',trace)
    thumb = cv2.resize(image,(192,round(h*192/w)),interpolation=cv2.INTER_AREA)
    require(cv2.imwrite(str(d/'rgb.jpg'),image,[1,93]) and cv2.imwrite(str(d/'thumb.jpg'),thumb),(name,'images'))
    return name,rgb,trace


def check_new(d, result, audit, trace0, projection, *, rigid=True):
    trace = read(d/'trace.json')
    after = result['instances']
    ids = [b['instance_id'] for b in after]
    require(len(trace)==len(trace0) and [r['instance_id'] for r in trace if r['decision'] is None]==ids
            and list(audit)==ids,(d,'decision/pose mismatches'))
    for original,event in zip(trace0,trace):
        if 'previous_decision' in event:
            require(event['decision'] is None and event['previous_decision']==original['decision'],d)
        else:
            require(event==original,(d,'changed SAM3 trace'))
    for row in after:
        k = row['instance_id']
        ctx = (d,k)
        a = audit[k]
        require(row['failure_reason']==a['reason'] and row['confidence']==trace[int(k[4:])-1]['confidence'],
                (ctx,'inconsistent decision'))
        check_pose(row, projection)
        if row['valid_pose_6d']:
            require(a.get('template_fit') is not None,(ctx,'missing template diagnostics'))
            if rigid:
                require(np.allclose(row['model_width_length_mm'],[340.,390.],atol=1e-5,rtol=0),
                        (ctx,'expected rigid registration'))
            else:
                size = row['size_fit']
                model = np.asarray(row['model_width_length_mm'])
                residual = np.asarray(size['edge_offset_mm']).reshape(2,2).sum(1)
                require(np.allclose(model,size['model_mm']) and
                        np.allclose(model,row['boundary']['fitted_mm']) and
                        np.allclose(model+residual,row['measured_width_length_mm']),
                        (ctx,'inconsistent flexible fit'))
            dc = row['depth_check']
            require(dc==a['depth_check'] and not dc['reason']
                    and all(0 <= dc[k] < t for k,t in dc['limits'].items()),(ctx,'depth check'))
            require(row['points']>0,(ctx,'missing measured points'))
        else:
            require(not row.get('points') and not row.get('observed_width_edge_centers')
                    and row['failure_reason'],(ctx,'invalid rejection'))


def verify_points(name, stage, doc, points):
    pts = read_ply(stage/'frames'/name/'instances.ply')
    require(len(pts)==points==doc['cloud_points'] and np.isfinite(pts['xyz']).all() and
            (pts['xyz'][:,2]>0).all() and (pts['pixel'][1:]>pts['pixel'][:-1]).all(),
            (name,'invalid PLY points or duplicate pixels'))
    counts = np.bincount(pts['label'])
    require({i:int(counts[i]) for i in np.flatnonzero(counts)} ==
            {int(r['instance_id'][4:]):r['points'] for r in doc['instances'] if r['valid_pose_6d']},
            (name,'PLY labels'))
    raw = raw_map(stage/'input'/name.with_suffix('.ply'),doc['registration']['source_shape'])
    require((pts['pixel']<raw.size).all(),(name,'pixel range'))
    source = raw.reshape(-1)[pts['pixel']]
    require(np.array_equal(source['xyz']*np.float32(1000.),pts['xyz'])
            and np.array_equal(source['rgb'],pts['original']),(name,'unregistered export'))


def masks(run, name, records):
    with np.load(run/'masks'/name.with_suffix('.npz')) as f:
        ids = [f'box_{k:02d}' for k in f['ids']]
        require(ids==list(records) and np.array_equal(f['scores'],[r['confidence'] for r in records.values()]),
                (name,'inconsistent mask archive'))
        return {k:sha256(v).digest() for k,v in zip(ids,f['bits'],strict=True)}


def compare(i, name, stage, doc):
    """Compare the union of post-disambiguation IDs, explicitly flagging changed masks."""
    data = {v:read(p/'frames'/name/'result.json') for v,p in BASES.items()}
    data[50] = doc
    records, hashes = {},{}
    for v,info in data.items():
        require((info['version'],info['frame'],info['registration']['camera']) ==
                (v,name.name,name.parent.name), (name,'camera/frame/version'))
        records[v] = {b['instance_id']:b for b in info['instances']}
        hashes[v] = masks(BASES.get(v,stage),name,records[v])
    out = []
    for k in sorted(set.union(*(set(g) for g in records.values())),key=lambda t:int(t[4:])):
        r = dict(index=i, frame_number=i+1, camera=name.parent.name, frame=name.name, box=k)
        for v,lookup in records.items():
            b = lookup.get(k,{})
            w,l = b.get('measured_width_length_mm') or (None,None)
            fields = dict(selected=bool(b),pose=bool(b.get('valid_pose_6d')),ref=bool(b.get('valid_grasp_reference')),
                          reason=b.get('failure_reason','not_selected'),points=b.get('points',0),
                          width=w,length=l,recovery=(b.get('recovery') or {}).get('method'))
            r.update({key+str(v):value for key,value in fields.items()})
        for v in BASES:
            changed = hashes[v].get(k)!=hashes[50].get(k)
            r[f'mask_changed_vs{v}'] = changed
            center = axis = midpoint = None
            if not changed and r[f'pose{v}'] and r['pose50']:
                a,b = records[v][k],records[50][k]
                A,B = [np.array(row['transformation_matrix']) for row in (a,b)]
                center = float(np.linalg.norm(A[:3,3]-B[:3,3]))
                axis = float(np.degrees(np.arccos(np.clip(abs(A[:3,0] @ B[:3,0]),0,1))))
                # Opposite A/B naming under a half-turn must not inflate midpoint displacement.
                p,q = [np.asarray([u['camera_mm'] for u in row['observed_width_edge_centers']]) for row in (a,b)]
                midpoint = float(min(np.linalg.norm(p-t,axis=1).max() for t in (q,q[::-1])))
            r.update({f'center_delta_mm_vs{v}':center,f'axis_delta_deg_vs{v}':axis,
                      f'max_midpoint_delta_mm_vs{v}':midpoint})
        r['changed'] = any(r[f'mask_changed_vs{v}'] or r[f'pose{v}']!=r['pose50']
                           or r[f'ref{v}']!=r['ref50'] or r[f'reason{v}']!=r['reason50'] for v in BASES)
        out.append(r)
    return out


def process(job):
    from woodbox.template_first import run
    work,i,entry,fill,archived = job
    stage = work/DEST.name
    name,rgb,trace = prepare(stage,i,entry,fill,archived)
    d = stage/'frames'/name
    status = run((entry['cam'],rgb,stage),save_views=True,min_pair_fill=fill)
    result = read(d/'result.json')
    reg = result['registration']
    require((result['version'],result['min_pair_fill'],result['grasp_ready'])==(50,fill,False)
            and Path(result['image'])==rgb and Path(reg['source_ply'])==rgb.with_suffix('.ply')
            and reg['status']=='sampled_alignment_passed' and reg['input_unit']=='m'
            and reg['algorithm_unit']=='mm' and result['length_unit']=='mm',(name,'registration'))
    output = work/'analysis'/name
    replayed = build(d,output)
    check_new(d,result,replayed['boxes'],trace,replayed['projection']['ray_to_working_pixel'])
    selected = result['instances']
    require((sum(r['valid_pose_6d'] for r in selected),sum(r['valid_grasp_reference'] for r in selected),
             sum(r.get('points',0) for r in selected)) ==
            (status['poses'],status['pairs'],status['points']),(name,'counts'))
    verify_points(name,stage,result,status['points'])
    rows = compare(i,name,stage,result)
    final = DEST/rgb.relative_to(stage)
    result['image'] = str(final)
    reg['source_ply'] = str(final.with_suffix('.ply'))
    save(d/'result.json',result)
    for path in (output/'audit.json',d/'result.json'):
        require(str(work).encode() not in path.read_bytes(),(name,'private work path in result'))
    counts = dict(raw=len(trace),selected=len(selected),poses=status['poses'],
                  refs=status['pairs'],points=status['points'])
    save(d/'status.json',counts)
    shared = sum(deduplicate(d/f,SOURCE/'frames'/name/f)
                 for f in (*ASSETS,'rgb.jpg','thumb.jpg','trace.json'))
    return rows,shared


def summary(rows,frames):
    stats = dict(frames=frames,affected_frames=len({r['index'] for r in rows if r['changed']}))
    for v in (*BASES,50):
        stats[f'candidates{v}'] = sum(r[f'selected{v}'] for r in rows)
        stats[f'poses{v}'] = sum(r[f'pose{v}'] for r in rows)
        stats[f'refs{v}'] = sum(r[f'ref{v}'] for r in rows)
        stats[f'frames_with_poses{v}'] = len({r['index'] for r in rows if r[f'pose{v}']})
        stats[f'rejections{v}'] = dict(Counter(r[f'reason{v}'] for r in rows
                                              if r[f'selected{v}'] and not r[f'pose{v}']))
        stats[f'pose_only{v}'] = dict(Counter(r[f'reason{v}'] for r in rows
                                             if r[f'pose{v}'] and not r[f'ref{v}']))
    stats['candidates'] = stats['candidates50']
    for v in BASES:
        change = dict(masks_changed=sum(r[f'mask_changed_vs{v}'] for r in rows))
        for field in ('pose','ref'):
            old,new = field+str(v),field+'50'
            gained = [r for r in rows if r[new] and not r[old]]
            lost = [r for r in rows if not r[new] and r[old]]
            kept = sum(r[old] and r[new] for r in rows)
            require(kept+len(gained)==stats[field+'s50'] and kept+len(lost)==stats[field+'s'+str(v)],v)
            change.update({field+'_retained':kept,field+'_gained':len(gained),field+'_lost':len(lost),
                           field+'_gained_from':dict(Counter(r['reason'+str(v)] for r in gained)),
                           field+'_lost_to':dict(Counter(r['reason50'] for r in lost))})
        for key in ('center_delta_mm','axis_delta_deg','max_midpoint_delta_mm'):
            values = [r[f'{key}_vs{v}'] for r in rows if r[f'{key}_vs{v}'] is not None]
            if values:
                change[key] = dict(count=len(values),median=float(np.median(values)),
                                   p90=float(np.percentile(values,90)),maximum=float(max(values)))
        stats[f'vs{v}_by_id'] = change
    return stats


def generate(work,mf,workers):
    import detect37
    stage = work/DEST.name
    stage.mkdir(parents=True)
    detect37.CACHE = stage/'masks'
    os.environ['WOODBOX37_CACHE'] = str(detect37.CACHE)
    items = mf['items']
    sam = read(SOURCE/'raw_masks/verified.json')
    require(len(sam)==len(items),'Incomplete archived observations')
    save(stage/'manifest.json',mf)
    jobs = [(work,i,e,mf['min_pair_fill'],sam[i]) for i,e in enumerate(items)]
    start = monotonic()
    rows,saved = [],0
    with ProcessPoolExecutor(workers) as pool:
        for n,(batch,shared) in enumerate(pool.map(process,jobs),1):
            rows.extend(batch)
            saved += shared
            if n==1 or not n%25 or n==len(items):
                print(n,'/',len(items),'frames',round(monotonic()-start,1),'s',
                      'poses',sum(r['pose50'] for r in rows),'refs',sum(r['ref50'] for r in rows),flush=True)
    total = summary(rows,len(items))
    for v in BASES:
        require((total[f'poses{v}'],total[f'refs{v}'])==(1804,1467),f'V{v} baseline changed')
    report = dict(frames=len(items),raw=sum(e['raw'] for e in sam),shared_export_bytes=saved,total=total,
                  scope='Per frame and raw SAM3 ID. Mask changes include missing IDs. Geometry deltas '
                        'only use identical masks with poses in both versions. Not an accuracy estimate.')
    for cam,count in Counter(e['cam'] for e in items).items():
        report[cam] = summary([r for r in rows if r['camera']==cam],count)
    write_csv(work/'instances.csv',rows)
    with (work/'affected.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(r for r in rows if r['changed'])
    save(work/'stats.json',report)
    save(stage/'raw_masks/verified.json',sam)
    save(stage/'verified.json',dict(pairs=len(items),reviews_copied=0,source_run=11,sha256_checked=True,
            replayed=len(items),shared_export_bytes=saved,verified_raw_masks=report['raw'],
            checked_poses=total['poses50'],checked_reference_pairs=total['refs50'],
            memberships=sum(len(e['folder_scenes']) for e in items),model_wh_mm=[340,390]))
    save(stage/'done.json',dict(count=len(items)))
    print({k:total[k] for k in ('poses47','poses49','poses50','refs47','refs49','refs50')},flush=True)


def publish(mf):
    stage = LOG/DEST.name
    verified = read(stage/'verified.json')
    total = read(LOG/'stats.json')['total']
    require(read(stage/'manifest.json')==mf and verified['replayed']==len(mf['items'])
            ==read(stage/'done.json')['count'] and verified['checked_poses']==total['poses50']
            and verified['checked_reference_pairs']==total['refs50'],'Incomplete run')
    for e in mf['items']:
        name = Path(e['cam'])/e['key']
        for path in [*(LOG/'analysis'/name/f for f in ('cloud.jpg','depth.jpg','audit.json')),
                     stage/'masks'/name.with_suffix('.npz'),stage/'raw_masks'/name.with_suffix('.npz'),
                     *(stage/'frames'/name/f for f in (*ASSETS,'rgb.jpg','thumb.jpg','status.json',
                                                      'trace.json','result.json')),
                     *(stage/'input'/name.with_suffix(ext) for ext in ('.jpg','.ply'))]:
            require(path.is_file() and path.stat().st_size,path)
    vacant(ANALYSIS)
    vacant(DEST)
    (LOG/'analysis').rename(ANALYSIS)
    try:
        stage.rename(DEST)
    except OSError:
        ANALYSIS.rename(LOG/'analysis')
        raise
    print('Published',DEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=9)
    parser.add_argument('--publish',action='store_true',help='Publish verified stage without recomputing')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    mf = manifest()
    with (EXP/'.geometry_50.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        vacant(DEST)
        vacant(ANALYSIS)
        if args.publish:
            publish(mf)
        else:
            vacant(LOG)
            with TemporaryDirectory(prefix='.building_50-',dir=EXP) as tmp:
                work = Path(tmp)/LOG.name
                generate(work,mf,args.workers)
                vacant(LOG)
                work.rename(LOG)
                print('Staged at',LOG)


if __name__ == '__main__':
    main()

