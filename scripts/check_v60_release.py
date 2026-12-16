"""Read-only, independent check of all V60 RGB/PLY inputs, instances and measured edges.

../woodbox_runtime_1/bin/python -B -u scripts/check_v60_release.py --workers 8
Use --root PATH when PATH contains a staged ui_24 and analysis_1/ui_24.
The absolute paths stored in each result must always be the final published ones.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]/'experiments'
RUN = 'ui_24'
CAMS = {'FemtoBolt':179,'435le':238}
# Canonical sorted (camera, frame, RGB SHA-256, PLY SHA-256) from woodbox_mac_1/pairs.csv.
# This pin allows offline verification without retaining another batch or dataset tree.
PAIR_DIGEST = '0c8df8d971ae2a0550fc949c86e62dfac89d9b840b92b0145246464b41e1a9bb'
sys.dont_write_bytecode = True
sys.path.insert(0,str(EXP/'size_geometry_37'))
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import cv2
import numpy as np
from metric37 import VERTEX, raw_map

cv2.setNumThreads(1)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked(path):
    # Allow hardlinks, never rely on a symlink into a folder that could be retired.
    require(path.is_file() and path.resolve(strict=True)==path, (path,'missing or redirected file'))
    return path


def invalid(value):
    raise ValueError('Nonfinite JSON scalar '+value)


def read(path):
    return json.loads(checked(path).read_bytes(),parse_constant=invalid)


def sha(path):
    h=sha256()
    with checked(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def inventory(root):
    run=root/RUN
    m=read(run/'manifest.json')
    verified=read(run/'verified.json')
    items=m['items']
    require(m['version']==verified['version']==60 and Counter(i['cam'] for i in items)==CAMS and
            len(items)==read(run/'done.json')['count']==verified['pairs']==417
            and verified['replayed']==417 and verified['sha256_checked'] is True,'incomplete or unverified V60 batch')
    pairs=sorted((i['cam'],i['key'],i['jpg'],i['ply']) for i in items)
    require(sha256(json.dumps(pairs,separators=(',',':')).encode()).hexdigest()==PAIR_DIGEST,
            'manifest differs from the 417 verified physical pairs')
    archive=read(run/'raw_masks/verified.json')
    require(len(archive)==len(items),'incomplete SAM inventory')
    for i,(item,entry) in enumerate(zip(items,archive)):
        require((entry['index'],entry['camera'],entry['frame'])==(i,item['cam'],item['key']),
                (i,'SAM inventory mismatch'))
    for cam in CAMS:
        ids={i['key'] for i in items if i['cam']==cam}
        for folder,ext in [('input','.jpg'),('input','.ply'),('raw_masks','.npz'),('masks','.npz')]:
            require({p.stem for p in (run/folder/cam).glob('*'+ext)}==ids,(cam,folder,ext))
        for folder in [run/'frames'/cam,root/'analysis_1'/RUN/cam]:
            require({p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith('.')}==ids,folder)
    return items,archive,verified


def image(path,shape=None):
    im=cv2.imread(str(checked(path)),cv2.IMREAD_GRAYSCALE)
    require(im is not None and im.size and (shape is None or list(im.shape)==shape),(path,'image dimensions'))


def unpack(path,shape,ids,scores):
    with np.load(checked(path),allow_pickle=False) as z:
        bits=z['bits']
        require(z['shape'].tolist()==shape and z['ids'].tolist()==ids and z['scores'].tolist()==scores
                and bits.dtype==np.uint8 and bits.shape==(len(ids),(int(np.prod(shape))+7)//8),
                (path,'mask arrays'))
        return bits


def verify_masks(base,rel,rows,shape,trace,record):
    ids=[int(r['instance_id'][4:]) for r in rows]
    require(len(trace)==record['raw'] and len(ids)==len(set(ids)) and
            [r['instance_id'] for r in trace if r['decision'] is None]==[r['instance_id'] for r in rows],
            (rel,'trace decisions'))
    raw=unpack(base/'raw_masks'/rel.with_suffix('.npz'),shape,list(range(1,len(trace)+1)),
               [e['confidence'] for e in trace])
    selected=unpack(base/'masks'/rel.with_suffix('.npz'),shape,ids,[r['confidence'] for r in rows])
    def decode(bits):
        return np.unpackbits(bits,count=shape[0]*shape[1]).reshape(shape)
    for n,(raw_bits,event) in enumerate(zip(raw,trace),1):
        mask=decode(raw_bits)
        x,y,w,h=cv2.boundingRect(mask)
        require(event['instance_id']==f'box_{n:02d}' and event['bounds']==[x,y,x+w,y+h],
                (rel,n,'raw mask or trace bounds'))
    for n,row,bits in zip(ids,rows,selected):
        require(1<=n<=len(trace) and row['confidence']==trace[n-1]['confidence'],(rel,n,'mask identity'))
        if row.get('recovery'):
            rec=row['recovery']
            require(cv2.countNonZero(decode(bits))==rec['after_pixels'],(rel,n,'recovered mask'))
        else:
            require(np.array_equal(bits,raw[n-1]),(rel,n,'selected mask changed'))


def verify_instances(path,raw,poses,count):
    with checked(path).open('rb') as stream:
        header=[]
        for _ in range(32):
            line=stream.readline(512).strip()
            header.append(line)
            if line==b'end_header':
                break
        require(header[:2]==[b'ply',b'format binary_little_endian 1.0'] and
                f'element vertex {count}'.encode() in header and header[-1]==b'end_header' and
                stream.tell()+count*VERTEX.itemsize==path.stat().st_size,(path,'invalid PLY header or length'))
        pts=np.fromfile(stream,dtype=VERTEX,count=count)
    pixel=pts['pixel']
    require((pixel[1:]>pixel[:-1]).all() and (pixel<raw.size).all(),(path,'duplicate or invalid pixel indices'))
    labels,counts=np.unique(pts['label'],return_counts=True)
    require(dict(zip(labels,counts))=={int(k[4:]):r['points'] for k,r in poses.items()},(path,'instance labels'))
    origin=raw.reshape(-1)[pixel]
    require(np.isfinite(pts['xyz']).all() and (pts['xyz'][:,2]>0).all() and
            np.array_equal(pts['xyz'],origin['xyz']*np.float32(1000)) and
            np.array_equal(pts['original'],origin['rgb']),(path,'instance export differs from original PLY'))


def verify_edge(e,raw,ctx):
    uv=e['uv']
    xyz=e['xyz']
    flags=e['inliers']
    n=len(uv)
    require(n==len(xyz)==len(flags) and all(type(x) is bool for x in flags),(ctx,'edge array lengths'))
    matched=e['status']=='matched'
    if not n:
        require(not matched and e['offset_mm'] is None and e['center_mm'] is None,(ctx,'empty match'))
        return Counter()
    indices=[i for i,p in enumerate(uv) if p is not None]
    actual=np.full((n,3),np.nan)
    if indices:
        xy=np.asarray([uv[i] for i in indices])
        require(xy.shape==(len(indices),2) and xy.dtype.kind in 'iu' and
                (xy>=0).all() and (xy<raw.shape[::-1]).all(),(ctx,'RGB pixel outside source'))
        actual[indices]=raw['xyz'][xy[:,1],xy[:,0]].astype(float)*1000.
    good=np.isfinite(actual).all(1)&(actual[:,2]>0)
    keep=np.asarray(flags)
    require(good.tolist()==[p is not None for p in xyz] and not (keep & ~good).any(),
            (ctx,'missing or fabricated PLY observation'))
    if good.any():
        measured=np.asarray([p for p in xyz if p is not None],float)
        require(np.array_equal(measured,actual[good].round(4)),(ctx,'edge XYZ differs from native pixel'))
    mid=n//2
    require(e['center_index']==mid and e['center_mm']==(xyz[mid] if flags[mid] else None) and
            matched==bool(keep.any()),(ctx,'inliers or centre point'))
    seen=np.zeros(n,bool)
    for a,b in e['segments']:
        require(0<=a<=b<n and not seen[a:b+1].any() and
                (np.linalg.norm(np.diff(actual[a:b+1],axis=0),axis=1)<=10.).all(),
                (ctx,'invalid connected segment'))
        seen[a:b+1]=True
    require(np.array_equal(seen,keep),(ctx,'segments differ from inlier mask'))
    return Counter(xyz_points=int(good.sum()),missing_xyz=int((~good).sum()),
                   inliers=int(keep.sum()),matched_edges=int(matched))


def verify_rim(payload,poses,raw,rel):
    require((payload['version'],payload['source_version'],payload['frame'],payload['camera'])==
            (60,60,rel.name,rel.parent.name) and payload['units']=='mm' and
            tuple(payload['source_shape'])==raw.shape and payload['boxes'].keys()==poses.keys(),
            (rel,'RGB rim batch or box IDs'))
    stats=Counter(edges=4*len(poses),matched_edges=0,matched_ab=0,matched_four=0,ab_measured=0)
    for key,box in payload['boxes'].items():
        edges=box['edges']
        require(not box['grasp_ready'] and [e['side'] for e in edges]==[0,1,2,3],(rel,key,'rim order'))
        for e in edges:
            stats.update(verify_edge(e,raw,(rel,key,e['side'])))
        stats['matched_ab']+=int(all(e['status']=='matched' for e in edges[::2]))
        stats['matched_four']+=int(all(e['status']=='matched' for e in edges))
        a,b=edges[0]['center_mm'],edges[2]['center_mm']
        span=None if a is None or b is None else round(float(np.linalg.norm(np.subtract(a,b))),2)
        require(span==box['ab_mm'],(rel,key,'AB differs from measured centre points'))
        stats['ab_measured']+=int(span is not None)
    return stats


def verify(job,root):
    item,record=job
    cam,key=item['cam'],item['key']
    base=root/RUN
    rel=Path(cam)/key
    folder=base/'frames'/rel
    audit_dir=root/'analysis_1'/RUN/rel
    result=read(folder/'result.json')
    reg=result['registration']
    require((result['version'],result['frame'],reg['camera'])==(60,key,cam)
            and reg['status']=='sampled_alignment_passed' and reg['input_unit']=='m'
            and result['length_unit']==reg['algorithm_unit']=='mm' and not result['grasp_ready'],
            (rel,'registration, units or version'))
    for ext,field in [('jpg',result['image']),('ply',reg['source_ply'])]:
        source=Path('input')/rel.with_suffix('.'+ext)
        require(field==str(EXP/RUN/source) and sha(base/source)==item[ext],(source,'path or SHA-256'))
    size=reg['working_shape']
    image(base/'input'/rel.with_suffix('.jpg'),reg['source_shape'])
    for name in ('rgb.jpg','ply_overlay.jpg','final_result.jpg'):
        image(folder/name,size)
    for name in ('comparison.jpg','thumb.jpg'):
        image(folder/name)
    for name in ('cloud.jpg','depth.jpg'):
        image(audit_dir/name,size)
    audit=read(audit_dir/'audit.json')
    trace=read(folder/'trace.json')
    rows=result['instances']
    verify_masks(base,rel,rows,size,trace,record)
    require(set(audit['boxes'])=={r['instance_id'] for r in rows} and audit['total']==size[0]*size[1]
            and audit['projection']['status']=='validated',(rel,'audit identities'))
    for row in rows:
        k=row['instance_id']
        a=audit['boxes'][k]
        require(not row['grasp_ready'] and row['failure_reason']==a['reason'] and
                (not row['valid_grasp_reference'] or row['valid_pose_6d']) and
                len(row.get('grasp_references',[]))==2*int(row['valid_grasp_reference']),
                (rel,k,'decision or stale grasp references'))
        if row['valid_pose_6d']:
            require(a.get('template_fit') is not None and a['depth_check']==row['depth_check']
                    and row['points']>0,(rel,k,'incomplete audit'))
    poses={r['instance_id']:r for r in rows if r['valid_pose_6d']}
    status=read(folder/'status.json')
    count=result['cloud_points']
    refs=sum(r['valid_grasp_reference'] for r in rows)
    require((status['poses'],status['refs'],status['points'],status['raw'],status['selected'])==
            (len(poses),refs,count,len(trace),len(rows)),(rel,'status counts'))
    raw=raw_map(base/'input'/rel.with_suffix('.ply'),reg['source_shape'])
    verify_instances(folder/'instances.ply',raw,poses,count)
    stats=verify_rim(read(folder/'rgb_rim.json'),poses,raw,rel)
    require(all(status[k]==stats[k] for k in ('matched_edges','matched_ab','matched_four')),
            (rel,'edge counts differ'))
    stats.update(frames=1,poses=len(poses),refs=refs,points=count,raw=len(trace),selected=len(rows))
    return cam,stats


def main(root,workers,frames=None):
    items,sam,checked_run=inventory(root)
    ids=frames or list(range(len(items)))
    require(workers>0 and len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<len(items),'bad arguments')
    groups={name:Counter() for name in ('total',*CAMS)}
    jobs=[(items[i],sam[i]) for i in ids]
    with ProcessPoolExecutor(min(len(jobs),workers)) as pool:
        for i,(cam,stats) in enumerate(pool.map(partial(verify,root=root),jobs),1):
            groups[cam].update(stats)
            groups['total'].update(stats)
            if i%50==0:
                print(i,'/',len(ids),flush=True)
    if len(ids)==len(items):
        summary=read(root/RUN/'stats.json')
        require(summary['version']==60 and all(summary[k]==groups['total'][k] for k in
                ('frames','poses','refs','points','raw','selected','matched_edges','matched_ab','matched_four','ab_measured')),
                'mismatched stats.json totals')
        for name,count in (('checked_poses','poses'),('checked_reference_pairs','refs'),
                           ('verified_raw_masks','raw'),('matched_edges','matched_edges')):
            require(checked_run[name]==groups['total'][count],('verified totals differ',name))
    print(json.dumps(dict(batch=RUN,full=len(ids)==len(items),**groups),allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=EXP)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--frames',type=int,nargs='+',help='Optional zero-based frame indices')
    opt=parser.parse_args()
    main(opt.root.resolve(strict=True),opt.workers,opt.frames)

