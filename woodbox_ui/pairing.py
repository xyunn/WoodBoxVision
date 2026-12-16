"""Match identities before validating raster geometry. Never pair by file order."""
from pathlib import Path
import re,hashlib
from collections import defaultdict, Counter

def stem(name):
    return re.sub(r'[_ -](rgb|color|ply|cloud|xyz)$','',Path(name).stem.casefold())

def match(files,db):
    photos=[f for f in files if not f['name'].lower().endswith('.ply')]
    clouds=[f for f in files if f not in photos]
    byname=defaultdict(list)
    bysha=defaultdict(list)
    for p in clouds:
        byname[stem(p['name'])].append(p)
        bysha[p['sha']].append(p)
    counts=Counter(stem(f['name']) for f in photos)
    used=set()
    seen=set()
    pairs=[];errors=[]
    # Reserve exact index matches first, including arbitrary renamed pairs.
    for f in sorted(photos,key=lambda f:f['sha'] not in db):
        def skip(msg): errors.append(dict(name=f['name'],message=msg))
        if f['sha'] in seen:
            skip('重复图片，已跳过'); continue
        seen.add(f['sha'])
        candidates=db.get(f['sha'],[])
        same=byname[stem(f['name'])]
        if len(candidates)>1:
            skip('指纹对应多条记录，无法确定'); continue
        row=candidates[0] if candidates else None
        if row:
            if row['camera'] not in ('435le','FemtoBolt'):
                skip('该相机没有可验证的 RGB / PLY 配准');continue
            exact=bysha[row['ply_sha256']]
            if same and any(v['sha']!=row['ply_sha256'] for v in same):
                skip('同名点云与原始指纹冲突');continue
            p=exact[0] if exact else None
            digest=row['ply_sha256']
        else:
            if not same:
                skip('缺少同名 PLY，且索引中未找到图片');continue
            if len(same)!=1 or counts[stem(f['name'])]!=1:
                skip('同名候选不唯一');continue
            p=same[0];digest=p['sha']
        if digest in used:
            skip('此点云已分配给其他图片');continue
        used.add(digest)
        pairs.append((f,p,row))
    for p in clouds:
        if p['sha'] not in used or p is not bysha[p['sha']][0]:
            errors.append(dict(name=p['name'],message='未匹配或重复的点云'))
    return pairs,errors

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(2**20):h.update(chunk)
    return h.hexdigest()
