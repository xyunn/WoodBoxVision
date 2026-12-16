"""Rebuild the 417 verified frames from RGB, PLY and raw SAM observations.

Example from project root, for an independent rebuild after publication:
  ../woodbox_runtime_1/bin/python -B scripts/build_visible_60.py --stage experiments/.rebuild60
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import os
from pathlib import Path
from time import monotonic

from visibility_batch import EXP, ASSETS, build, deduplicate, read, require, save, cv2
from geometry_batch_50 import prepare, check_new, verify_points
from geometry_batch_57 import check_fitted_box, check_sampling
from geometry_batch_58 import check_edges
from woodbox.visible_pipeline import run, VERSION, MIN_PAIR_FILL

DEST = EXP/'ui_24'


def work(index_item, *, source, stage):
    i,item,raw = index_item
    target=stage/DEST.name
    relative,jpg,trace=prepare(target,i,item,MIN_PAIR_FILL,raw,source=source)
    d=target/'frames'/relative
    stats=run((item['cam'],jpg,target),save_views=True,min_pair_fill=MIN_PAIR_FILL)
    doc=read(d/'result.json')
    reg=doc['registration']
    require(doc['version']==VERSION and doc['frame']==item['key'] and not doc['grasp_ready']
            and reg['status']=='sampled_alignment_passed' and reg['input_unit']=='m'
            and Path(reg['source_ply'])==jpg.with_suffix('.ply'),relative)
    report=build(d,stage/'analysis_1'/DEST.name/relative)
    check_new(d,doc,report['boxes'],trace,report['projection']['ray_to_working_pixel'],rigid=False)
    poses=[r for r in doc['instances'] if r['valid_pose_6d']]
    for row in poses:
        ctx=relative,row['instance_id']
        box=report['boxes'][row['instance_id']]
        check_sampling(ctx,box,reg['working_shape'])
        check_fitted_box(relative,row)
        check_edges(ctx,row,box)
    verify_points(relative,target,doc,stats['points'])
    rim=read(d/'rgb_rim.json')
    require(rim['source_version']==VERSION and
            set(rim['boxes'])=={r['instance_id'] for r in poses},relative)
    require(len(poses)==stats['poses'] and
            sum(r['valid_grasp_reference'] for r in poses)==stats['pairs'],relative)
    final=DEST/jpg.relative_to(target)
    reg['source_ply']=str(final.with_suffix('.ply'))
    doc['image']=str(final)
    save(d/'result.json',doc)
    counts=dict(raw=len(trace),selected=len(doc['instances']),poses=len(poses),
                refs=stats['pairs'],points=stats['points'],matched_edges=stats['matched_edges'],
                matched_ab=stats['matched_ab'],matched_four=stats['matched_four'])
    save(d/'status.json',counts)
    # Reuse only byte-identical immutable media, never paths into prior runs.
    for asset in (*ASSETS,'rgb.jpg','thumb.jpg'):
        prior=source/'frames'/relative/asset
        if prior.is_file():
            deduplicate(d/asset,prior)
    counts['ab_measured']=sum(b['ab_mm'] is not None for b in rim['boxes'].values())
    return counts


def main(args):
    import detect37
    source=EXP/('ui_'+str(args.source))
    stage=args.stage.resolve()
    require(not stage.exists(),'Choose a new staging directory')
    manifest=read(source/'manifest.json')
    items=manifest['items']
    old=read(source/'raw_masks/verified.json')
    require(manifest.get('folder_only') and manifest['dataset']=='woodbox_mac_1' and
            manifest['min_pair_fill']==MIN_PAIR_FILL and len(items)==len(old)==417 and
            Counter(x['cam'] for x in items)=={'435le':238,'FemtoBolt':179},'Invalid inputs')
    with (EXP.parent/'datasets'/manifest['dataset']/'pairs.csv').open(encoding='utf-8-sig') as f:
        expected={(r['camera'],r['frame']):(r['rgb_sha256'],r['ply_sha256']) for r in csv.DictReader(f)}
    require(len(expected)==417 and
            expected=={(x['cam'],x['key']):(x['jpg'],x['ply']) for x in items},'Wrong input fingerprints')
    manifest=dict(version=VERSION,folder_only=True,dataset=manifest['dataset'],
                  rgb_edges='joint_fit',min_pair_fill=MIN_PAIR_FILL,items=items,
                  title='V60 · RGB 实测边与三维定位')
    target=stage/DEST.name
    target.mkdir(parents=True)
    detect37.CACHE=target/'masks'
    os.environ['WOODBOX37_CACHE']=str(detect37.CACHE)
    cv2.setNumThreads(1)
    save(target/'manifest.json',manifest)
    tasks=[(i,items[i],old[i]) for i in (args.frames or range(len(items)))]
    start=monotonic()
    total=Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for n,counts in enumerate(pool.map(partial(work,stage=stage,source=source),tasks),1):
            total.update(counts)
            if n==1 or n%50==0 or n==len(tasks):
                print(n,len(tasks),round(monotonic()-start,1),dict(total),flush=True)
    if args.frames:
        return
    save(target/'raw_masks/verified.json',old)
    save(target/'verified.json',dict(version=VERSION,pairs=n,sha256_checked=True,
         replayed=n,verified_raw_masks=total['raw'],checked_poses=total['poses'],
         checked_plane_audits=total['poses'],checked_edge_audits=total['poses'],
         checked_reference_pairs=total['refs'],matched_edges=total['matched_edges'],
         nominal_wh_mm=[340,390],variable_size=True,reviews_copied=0))
    save(target/'stats.json',dict(version=VERSION,frames=n,**total))
    save(target/'done.json',dict(count=n))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',type=Path,required=True)
    ap.add_argument('--source',type=int,default=24)
    ap.add_argument('--frames',type=int,nargs='+')
    ap.add_argument('--workers',type=int,default=10)
    main(ap.parse_args())
