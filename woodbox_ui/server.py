"""Local-only WoodBoxVision browser and serial batch controller."""
from pathlib import Path
import os,re,json,sys,secrets,subprocess,threading,shutil,csv,io,time,traceback
from collections import defaultdict
from urllib.parse import urlsplit
from flask import Flask,request,abort,send_file,jsonify,Response,redirect,url_for
from werkzeug.exceptions import HTTPException
from PIL import Image
from pairing import match,digest
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EXP=ROOT/'experiments'
sys.path[:0] = [str(EXP/'size_geometry_37'), str(ROOT)]
from scenes import SCENES, SCENE_FOLDERS, tags
from review import register
from step_cloud import register as register_step_cloud
from decision_data import load_trace
from paired_input import load_frame
from replay import ensure
from fullcloud import register_fullcloud
from woodbox.visible_pipeline import VERSION, MIN_PAIR_FILL
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=180*1024**2
STAGE=EXP/'.ui_imports'
STAGE.mkdir(exist_ok=True,mode=0o700)
lock=threading.RLock()
db=defaultdict(list); library={}
# Import by verified RGB fingerprint from the same set as the live gallery.
base=ROOT/'datasets'/'woodbox_mac_1'
if (base/'pairs.csv').is_file():
    for r in csv.DictReader((base/'pairs.csv').open()):
        jpg=base/r['rgb_path'];ply=base/r['ply_path']
        if not (jpg.is_file() and ply.is_file()):continue
        h=r['rgb_sha256']
        if any(x['camera']==r['camera'] and x['frame']==r['frame'] for x in db[h]):continue
        r.update(jpg=jpg,ply=ply)
        db[h].append(r)
        library[h]=jpg
        if r.get('ply_sha256'):library[r['ply_sha256']]=ply

# V37 manifests predate digest fields. Only reuse labels when the input
# is the same file as the indexed image. Names alone are insufficient.
archived_images = {}
for sha, matches in db.items():
    for match_row in matches:
        stat = match_row['jpg'].stat()
        archived_images[(stat.st_dev, stat.st_ino)] = sha


def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    t=p.with_suffix('.part');t.write_text(json.dumps(obj,ensure_ascii=False));t.replace(p)
def require(ok,msg):
    if not ok:abort(400,description=msg)
@app.before_request
def secure():
    if request.host.split(':')[0] not in ['localhost','127.0.0.1']:abort(403)
    if request.headers.get('Sec-Fetch-Site')=='cross-site' and request.headers.get('Sec-Fetch-Mode')!='navigate':abort(403)
    if request.method!='GET' and request.method!='HEAD':
        if request.headers.get('X-Woodbox')!='1':abort(403)
        if request.origin and urlsplit(request.origin).netloc!=request.host:abort(403)
@app.after_request
def headers(r):
    r.headers['X-Content-Type-Options']='nosniff'
    r.headers['X-Frame-Options']='DENY'
    r.headers['Cache-Control']='private, max-age=3600' if request.path.startswith('/api/file/') and not request.path.endswith('.json') else 'no-store'
    return r
@app.errorhandler(HTTPException)
def http_error(err):return jsonify(error=err.description),err.code
@app.get('/')
def index():
    # A bookmarked frame is transferred only by a verified identity map.
    source=request.args.get('run',type=int)
    target=EXP/'ui_24'
    if source in range(7,24) and (target/'manifest.json').is_file():
        snapshot=read(target/'manifest.json')
        if snapshot.get('version')==VERSION and snapshot.get('folder_only'):
            args={'run':24}
            if 'frame' in request.args:
                i=request.args.get('frame',type=int)
                keyfile=target/'bookmarks.json'
                old=read(keyfile).get(str(source)) if keyfile.is_file() else None
                if source==7:
                    mapped=next((j for j,r in enumerate(snapshot['items'])
                                 if i is not None and r.get('source_index')==i),None)
                elif old is not None:
                    mapped=old[i] if i is not None and 0<=i<len(old) else None
                else:
                    mapped=i if source<=16 else None
                if mapped is None or not 0<=mapped<len(snapshot['items']):
                    return Response('该帧未收录。<a href="/?run=24">打开 V60</a>',
                                    status=410,mimetype='text/html')
                args['frame']=mapped
                if source in (22,23):
                    for k in ('box','raw','stage','rim','side','cloud','review'):
                        if k in request.args:
                            args[k]=request.args[k]
            return redirect(url_for('index',**args))
    return app.send_static_file('index.html')
@app.get('/health')
def health():return 'woodbox-37-ui'

def folder(n):
    d=EXP/f'ui_{n}'
    p=d/'manifest.json'
    if not p.is_file() or read(p).get('version')!=VERSION:abort(404)
    return d
def describe(d):
    mf=read(d/'manifest.json')
    return dict(id=int(d.name[3:]),version=mf['version'],title=mf['title'],total=len(mf['items']),
                preview=False,done=(d/'done.json').exists(),error=(d/'failed.txt').exists())
@app.get('/api/runs')
def runs():
    visible=[describe(p.parent) for p in EXP.glob('ui_*/manifest.json')
             if p.parent.name[3:].isdigit() and read(p).get('version')==VERSION]
    return sorted(visible,key=lambda x:-x['id'])
def frame_dir(d,r):return d/'frames'/r['cam']/r['key']
def rows(d):
    manifest=read(d/'manifest.json')
    for i,r in enumerate(manifest['items']):
        status=frame_dir(d,r)/'status.json'
        sha = r.get('jpg')
        if not sha:
            path = d / 'input' / r['cam'] / (r['key'] + '.jpg')
            if path.is_file():
                stat = path.stat()
                sha = archived_images.get((stat.st_dev, stat.st_ino))
        item = dict(r, i=i)
        # A folder snapshot has frozen memberships; never re-add spreadsheet
        # labels or the shared condition when exporting CSV or listing frames.
        if not manifest.get('folder_only'):
            item.update(tags(r['cam'], sha))
        if status.exists():
            item.update(read(status))
        yield item
@app.get('/api/run/<int:n>')
def run_info(n):
    d=folder(n)
    folders=read(d/'manifest.json').get('folder_only',False)
    return dict(**describe(d),scenes=SCENE_FOLDERS if folders else SCENES,
                folder_only=folders,items=list(rows(d)),
                scene_folders=[dict(id=k,name=v) for k,v in SCENE_FOLDERS.items()],
                has_report=(d/'field_report.html').is_file())


@app.get('/api/field-report/<int:n>')
def field_report(n):
    report = folder(n) / 'field_report.html'
    if not report.is_file():
        abort(404)
    return send_file(report, mimetype='text/html')

@app.get('/api/field-report/<int:n>/risks')
def risk_report(n):
    report = folder(n) / 'risk_report.html'
    if not report.is_file():
        abort(404)
    return send_file(report, mimetype='text/html')


def get_frame(n,i):
    d=folder(n);entries=read(d/'manifest.json')['items']
    if i>=len(entries):abort(404)
    r=entries[i]; dest=frame_dir(d,r)
    if not (dest/'status.json').exists() or 'error' in read(dest/'status.json'):abort(404)
    return dest
register(app, get_frame, folder)
register_fullcloud(app, get_frame)
register_step_cloud(app, get_frame)
from rim_api import register as register_rims
register_rims(app, get_frame)

@app.get('/api/detail/<int:n>/<int:i>')
def detail(n,i):
    d=get_frame(n,i)
    try:
        evidence=read(ensure(d)/'audit.json')
    except Exception:
        app.logger.exception('Replay failed: %s',d)
        abort(409,description='重放未通过核验。原始结果仍在批次目录中，请检查输入文件和服务日志。')
    return dict(result=read(d/'result.json'),trace=load_trace(d),audit=evidence)
@app.get('/api/file/<int:n>/<int:i>/<name>')
def file(n,i,name):
    if name == 'registered.jpg':
        d=get_frame(n,i)
        path=folder(n)/'input'/d.parent.name/(d.name+'.jpg')
        if not path.is_file():abort(404)
        return send_file(path,mimetype='image/jpeg')
    if name == 'trace.json':
        d = get_frame(n, i)
        response = jsonify(load_trace(d))
        response.headers['Content-Disposition'] = f'attachment; filename="{d.name}_trace.json"'
        response.headers['Cache-Control'] = 'no-store'
        return response
    if name in ('cloud.jpg','depth.jpg','audit.json'):
        d=get_frame(n,i)
        return send_file(ensure(d)/name,as_attachment=name.endswith('json'),download_name=d.name+'_'+name)
    if name not in ('rgb.jpg','thumb.jpg','final_result.jpg','ply_overlay.jpg','comparison.jpg','instances.ply','result.json','trace.json'):abort(404)
    p=get_frame(n,i)/name
    return send_file(p,as_attachment=name.endswith(('.json','.ply')),download_name=p.parent.name+'_'+name)
@app.get('/api/poses/<int:n>')
def poses(n):
    d=folder(n);out=io.StringIO();w=csv.writer(out)
    w.writerow(['camera','frame','instance_id','status','reason','confidence','x_mm','y_mm','z_mm','rx_deg','ry_deg','rz_deg','a_x_mm','a_y_mm','a_z_mm','b_x_mm','b_y_mm','b_z_mm','grasp_ready','frame_scene_ids','scene_source','geometry_source','initial_reason'])
    for row in rows(d):
        if 'poses' not in row:continue
        dest=frame_dir(d,row)
        byid={r['instance_id']:r for r in read(dest/'result.json')['instances']}
        for candidate in read(dest/'trace.json'):
            ident=candidate['instance_id'];r=byid.get(ident,{})
            reason=r.get('failure_reason') or (candidate['decision'] or {}).get('reason')
            state='reference' if r.get('valid_grasp_reference') else 'pose_only' if r.get('valid_pose_6d') else 'rejected'
            pos=[r.get('pose_6d',{}).get(k,'') for k in ('x','y','z','rx','ry','rz')]
            refs=[v for q in r.get('grasp_references',[]) for v in q['camera_mm']] or ['']*6
            w.writerow([row['cam'],row['key'],ident,state,reason,candidate['confidence'],*pos,*refs,False,
                        '|'.join(map(str,row['scenes'])),row['scene_source'],
                        r.get('geometry_source',''),r.get('initial_reason','')])
    return Response(out.getvalue().encode('utf-8-sig'),mimetype='text/csv',headers={'Content-Disposition':f'attachment; filename=woodbox_{n}.csv'})

def stage(token):
    if not re.fullmatch('[a-f0-9]{32}',token) or not (STAGE/token/'plan.json').is_file():abort(404)
    return STAGE/token

@app.post('/api/prepare')
def prepare():
    data=request.get_json()
    files=data.get('files',[])
    require(0<len(files)<=3000,'请选择 1 至 3000 个文件')
    cam=data.get('camera','auto')
    require(cam in ('auto','435le','FemtoBolt'),'不支持此相机')
    for f in files:
        require(isinstance(f,dict) and isinstance(f.get('name'),str) and len(f['name'])<=255 and
                Path(f['name']).suffix.lower() in ('.jpg','.jpeg','.png','.ply') and
                re.fullmatch('[0-9a-f]{64}',str(f.get('sha',''))) and 0<int(f.get('size',0))<=170*1024**2,'文件信息无效或超过 170 MB')
    for f in files:
        for row in db.get(f["sha"],[]):
            if not row.get("ply_sha256") and row["camera"] in ("435le","FemtoBolt"):
                h=digest(row["ply"]);library[h]=row["ply"];row["ply_sha256"]=h
    pairs,errors=match(files,db)
    plan=[];need={}
    for f,p,row in pairs:
        c=row['camera'] if row else cam
        if cam!='auto' and c!=cam:
            errors.append(dict(name=f['name'],message='相机与指纹记录不一致'));continue
        if not row and (c=='auto' or data.get('meters') is not True):
            errors.append(dict(name=f['name'],message='新数据请指定相机，并确认 XYZ 单位为米'));continue
        key=row['frame'] if row else f"frame_{len(plan)+1:05d}"
        rgb=f['sha']
        cloud=row.get('ply_sha256') if row else p['sha']
        if row and not cloud:
            cloud=digest(row['ply']);row['ply_sha256']=cloud;library[cloud]=row['ply']
            if p and p['sha']!=cloud:
                errors.append(dict(name=f['name'],message='原始 PLY 校验不符'));continue
        for x in [f,p]:
            if x and x['sha'] not in library:need[x['sha']]=x['size']
        plan.append(dict(cam=c,key=key,name=f['name'],source='index' if row else 'verified',jpg=rgb,ply=cloud))
    require(sum(map(int,need.values()))+len(plan)*12_000_000+2*1024**3 < shutil.disk_usage(EXP).free,'空间不足，请缩小批次')
    token=secrets.token_hex(16);s=STAGE/token;s.mkdir()
    write(s/'plan.json',dict(items=plan,errors=errors,need=need))
    return dict(token=token,need=list(need),errors=errors,count=len(plan))
@app.put('/api/upload/<token>/<sha>')
def upload(token,sha):
    s=stage(token);need=read(s/'plan.json')['need']
    require(sha in need and request.content_length==int(need[sha]),'文件长度不匹配')
    require(shutil.disk_usage(EXP).free>request.content_length+2*1024**3,'可用磁盘不足')
    tmp=s/(sha+'.part')
    try:
        with tmp.open('wb') as f:shutil.copyfileobj(request.stream,f,1024*1024)
        require(digest(tmp)==sha,'传输校验失败')
        tmp.replace(s/sha)
    finally:tmp.unlink(missing_ok=True)
    return dict(ok=True)

@app.post('/api/verify/<token>')
def verify(token):
    s=stage(token);plan=read(s/'plan.json')
    items=[];errors=plan['errors']
    for row in plan['items']:
        a=s/'input'/row['cam'];a.mkdir(parents=True,exist_ok=True)
        p=a/(row['key']+'.jpg')
        try:
            for ext in ('jpg','ply'):
                h=row[ext];src=library.get(h,s/h)
                if ext=='jpg':
                    with Image.open(src) as im:
                        if im.format not in ('JPEG','PNG') or im.width*im.height>16_000_000 or im.getexif().get(274,1)!=1:raise ValueError('图片格式、尺寸或旋转标记不支持')
                target=p.with_suffix('.'+ext)
                if not target.exists():os.link(src,target)
                if not target.samefile(src):raise ValueError('重复的目标标识')
            if row['source']!='index':
                import numpy as np
                im,xyz,v,_,reg=load_frame(p,row['cam'])
                if not 100<np.median(xyz[...,2][v])<10000:raise ValueError('深度量级不符，请核实米制 XYZ')
                if reg['status']!='sampled_alignment_passed':raise ValueError('RGB 与点云的像素对应未通过')
            items.append(row)
        except Exception as e:
            errors.append(dict(name=row['name'],message='配对校验失败 · '+str(e).split(':')[0][:100]))
            for q in [p,p.with_suffix('.ply')]:q.unlink(missing_ok=True)
    write(s/'ready.json',dict(items=items))
    return dict(items=items,errors=errors)
@app.delete('/api/import/<token>')
def cancel(token):
    with lock:shutil.rmtree(stage(token))
    return dict(ok=True)
def launch(d):
    with lock:
        logfile=d/'run.log'
        try:
            with logfile.open('ab') as out:
                child=subprocess.Popen([sys.executable,'-u',str(HERE/'worker.py'),str(d)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                (d/'pid').write_text(str(child.pid))
                if child.wait()!=0:raise RuntimeError('worker exited')
        except Exception:
            (d/'failed.txt').write_text(traceback.format_exc())
@app.post('/api/start/<token>')
def start(token):
    options=request.get_json()
    require(isinstance(options,dict),'请提供批次参数')
    version=options.get('version',VERSION)
    require(type(version) is int and version==VERSION,'当前网站只支持 V60')
    s=stage(token)
    require((s/'ready.json').is_file(),'请先验证配对')
    data=read(s/'ready.json')
    require(data['items'],'没有可运行的配对')
    if not lock.acquire(False):abort(409,description='已有批次正在运行，请稍后重试')
    try:
        for p in EXP.glob('ui_*/pid'):
            if not (p.parent/'done.json').exists() and not (p.parent/'failed.txt').exists():
                if Path('/proc/'+p.read_text().strip()).exists():abort(409,description='已有推理任务正在运行')
        n=1+max([int(p.name[3:]) for p in EXP.glob('ui_*') if p.name[3:].isdigit()] or [0])
        d=EXP/f'ui_{n}';d.mkdir()
        (s/'input').rename(d/'input')
        data['version']=version
        data['rgb_edges']='joint_fit'
        data['min_pair_fill']=MIN_PAIR_FILL
        data['title']=str(options.get('title') or f'导入批次 {n}')[:60]
        write(d/'manifest.json',data)
        shutil.rmtree(s)
        threading.Thread(target=launch,args=(d,),daemon=True).start()
        return dict(id=n)
    finally:lock.release()
if __name__=='__main__':
    app.run(host='127.0.0.1',port=8737,threaded=True,debug=False,use_reloader=False)
