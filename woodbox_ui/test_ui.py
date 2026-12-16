import cv2, numpy as np
from proposals import select

def test_decisions_do_not_change_selection():
    def rect(x,y,w,h):
        m=np.zeros((240,360),bool);m[y:y+h,x:x+w]=1
        return m
    a=rect(20,20,110,145);b=rect(130,20,110,145)
    raw=[]
    for m,s in [(a|b,.99),(a,.74),(b,.7),(a,.6),(rect(0,0,2,2),.55)]:
        x,y,w,h=cv2.boundingRect(m.view('u1'))
        raw.append(([x,y,x+w,y+h],s,'wooden crate',m,None))
    args=raw,None,np.zeros(a.shape,'u1'),None,None
    old=select(*args);trace={}
    new=select(*args,trace=trace)
    assert [r['instance_id'] for r in new]==[r['instance_id'] for r in old]==['box_02','box_03']
    assert trace[1]['reason']=='merged' and trace[4]['reason']=='overlap'
    assert trace[4]['winner']==2 and trace[5]['reason']=='small_bounds'

def test_pairing_identity_and_collisions():
    from pairing import match
    src={'camera':'435le','frame':'abc','rgb_sha256':'r','ply_sha256':'p'}
    db={'r':[src]}
    def f(n,d):return dict(name=n,sha=d)
    renamed=f('renamed.jpg','r')
    ply=f('original.ply','p')
    assert match([renamed],db)[0][0][1] is None
    assert match([renamed,ply],db)[0][0][1] is ply
    assert not match([renamed,f('renamed.ply','other')],db)[0]
    assert not match([renamed,f('new.jpg','r')],db)[0][1:]
    assert not match([f('missing.jpg','x')],db)[0]
    assert not match([f('abc.jpg','x'),f('abc.ply','p'),f('abc_PLY.ply','z')],db)[0]
    assert len(match([f('a_RGB.jpg','x'),f('a_PLY.ply','z')],db)[0])==1
    assert not match([renamed],{'r':[src,src]})[0]
    assert not match([renamed],{'r':[dict(src,camera='M4_pro')]})[0]

def test_api_safety_and_manifest():
    from server import app
    c=app.test_client()
    assert c.get('/api/runs').status_code==200
    assert c.post('/api/prepare',json={}).status_code==403
    assert c.get('/api/runs',headers={'Host':'malicious.example'}).status_code==403
    assert c.get('/api/file/8/0/manifest.json').status_code==404
    assert c.post('/api/prepare',headers={'X-Woodbox':'1'},json={'files':[]}).status_code==400

def test_new_upload_geometry_and_mismatch(tmp_path,monkeypatch):
    import server,csv
    from pairing import digest
    client=server.app.test_client()
    monkeypatch.setattr(server,'STAGE',tmp_path)
    monkeypatch.setattr(server,'db',{})
    monkeypatch.setattr(server,'library',{})
    base=server.ROOT/'datasets/woodbox_mac_1'
    if not (base/'pairs.csv').is_file():
        import pytest
        pytest.skip('Requires optional original field data')
    frames=[r for r in csv.DictReader((base/'pairs.csv').open()) if r['camera']=='435le']
    headers={'X-Woodbox':'1'}
    for cloud,expected in [(frames[0],1),(frames[-1],0)]:
        paths=[base/frames[0]['rgb_path'],base/cloud['ply_path']]
        files=[dict(name=name,sha=digest(p),size=p.stat().st_size) for p,name in zip(paths,['new_RGB.jpg','new_PLY.ply'])]
        prep=client.post('/api/prepare',json=dict(camera='435le',meters=True,files=files),headers=headers).get_json()
        token=prep['token']
        assert len(prep['need'])==2
        for p,f in zip(paths,files):
            with p.open('rb') as stream:
                assert client.put('/api/upload/'+token+'/'+f['sha'],data=stream,headers=headers).status_code==200
        report=client.post('/api/verify/'+token,headers=headers).get_json()
        assert len(report['items'])==expected and len(report['errors'])==1-expected,report
        assert client.delete('/api/import/'+token,headers=headers).status_code==200


def test_retired_frame_links_only_redirect_to_existing_field_batch(tmp_path,monkeypatch):
    from urllib.parse import parse_qs,urlparse
    import server
    monkeypatch.setattr(server,'EXP',tmp_path)
    client=server.app.test_client()
    link='/?run=16&frame=1&box=08&raw=05&stage=6'
    assert client.get(link).status_code==200
    dest=tmp_path/'ui_24'
    dest.mkdir()
    manifest=dict(version=60,title='V60',folder_only=True,items=[{'source_index':22},{'source_index':71}])
    server.write(dest/'manifest.json',manifest)
    server.write(dest/'bookmarks.json',{'19':[1,0],'22':[0,1],'23':[0,1]})
    for run in range(7,17):
        idx=71 if run==7 else 1
        reply=client.get(f'/?run={run}&frame={idx}&box=08&raw=05&stage=6')
        assert reply.status_code==302
        dest_url=urlparse(reply.location)
        assert dest_url.path=='/'
        assert parse_qs(dest_url.query)=={'run':['24'],'frame':['1']}
    for invalid in ['7&frame=1','22&frame=-1','23&frame=2','19&frame=bad']:
        assert client.get('/?run='+invalid).status_code==410
    assert client.get('/?run=24&frame=1').status_code==200
    assert parse_qs(urlparse(client.get('/?run=19&frame=0').location).query)=={'run':['24'],'frame':['1']}
    redirect=client.get('/?run=22&frame=1&box=01&rim=1&side=A')
    assert parse_qs(urlparse(redirect.location).query)==dict(run=['24'],frame=['1'],box=['01'],rim=['1'],side=['A'])
    for run,version in [(17,55),(22,58),(23,59)]:
        old=tmp_path/f'ui_{run}'
        old.mkdir()
        server.write(old/'manifest.json',dict(version=version))
        assert client.get('/api/run/'+str(run)).status_code==404
        assert client.get('/api/rgb-rim/'+str(run)+'/1').status_code==404
    assert [x['version'] for x in client.get('/api/runs').get_json()]==[60]


def test_v60_default_and_only_import(tmp_path,monkeypatch):
    import server
    from woodbox.visible_pipeline import MIN_PAIR_FILL,VERSION
    assert VERSION==60
    monkeypatch.setattr(server,'EXP',tmp_path)
    monkeypatch.setattr(server,'STAGE',tmp_path/'imports')
    monkeypatch.setattr(server.threading.Thread,'start',lambda self:None)
    client=server.app.test_client()
    for k,options in enumerate(({},dict(version=60)),1):
        token=str(k)*32
        stage=server.STAGE/token
        (stage/'input').mkdir(parents=True)
        server.write(stage/'plan.json',{})
        server.write(stage/'ready.json',dict(items=[dict(cam='435le',key='frame')]))
        start='/api/start/'+token
        headers={'X-Woodbox':'1'}
        for old in (53,54,55,56,57,58,59,61,'57','58','59','60',57.0,58.0,59.0,60.0,True):
            assert client.post(start,headers=headers,json=dict(version=old)).status_code==400
        reply=client.post(start,headers=headers,json=options)
        assert reply.status_code==200 and reply.get_json()=={'id':k}
        manifest=server.read(tmp_path/f'ui_{k}/manifest.json')
        assert manifest['version']==options.get('version',60)
        assert manifest['rgb_edges']=='joint_fit'
        assert manifest['min_pair_fill']==MIN_PAIR_FILL
