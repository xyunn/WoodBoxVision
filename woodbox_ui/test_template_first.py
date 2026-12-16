"""Template-first recovery. Observations are metric, rotated and translated."""
from pathlib import Path
import json
import numpy as np
import pytest
from woodbox import template_first as module


def surface(angle=0, width=340, length=390, shift=(24,-16), missing=False):
    y,x=np.mgrid[-350:350,-350:350].astype(float)
    a=np.deg2rad(angle)
    X,Y=x-shift[0],y-shift[1]
    u,v=X*np.cos(a)+Y*np.sin(a),-X*np.sin(a)+Y*np.cos(a)
    body=(abs(u)<=width/2)&(abs(v)<=length/2)
    z=np.where(body,1000.,1080.)
    if missing:z[body&(u>130)&(v>85)]=np.nan
    xyz=np.stack([x*z/1000,y*z/1000,z],-1).astype('f')
    obs=dict(instance_id='box_01',confidence=.93,mask=body.astype('u1'))
    K=np.array([[1000.,0.],[0.,1000.],[350.,350.]])
    return obs,np.where(body,200,27).astype('u1'),xyz,np.isfinite(z),K


@pytest.mark.parametrize('angle',[0,19,45,77,101,165])
def test_direct_rigid_registration(angle):
    audit={}
    r=module.candidate(*surface(angle),audit=audit)
    assert r['valid_pose_6d'],(r,audit.get('template_fit'))
    assert audit['template_fit']['holdout_count']>0
    assert not r['grasp_ready']
    R=np.asarray(r['rotation_matrix'])
    assert abs(R[:,0]@[np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle)),0])>.999
    np.testing.assert_allclose(np.mean(r['body_corners_3d_mm'],0),[24,-16,1000],atol=2.)
    assert r['model_width_length_mm']==[340.,390.]
    assert abs(np.linalg.det(R)-1)<1e-6


def test_wrong_span_or_unknown_points_do_not_become_nominal():
    for span in [225,620]:
        r=module.candidate(*surface(35,width=span))
        assert not r['valid_pose_6d'] and not r['valid_grasp_reference']
    o,g,x,v,K=surface()
    r=module.candidate(o,g,x,np.zeros_like(v),K)
    assert not r['valid_pose_6d']


def test_separate_measured_and_model_spans():
    r=module.candidate(*surface(24,width=347,length=398))
    assert r['model_width_length_mm']==[340.,390.]
    assert np.linalg.norm(np.array(r['measured_width_length_mm'])-[347,398])<3.


def test_no_prior_geometry_dependency(monkeypatch):
    from woodbox import boundary_fit,geometry_guard,contour_fit,field_geometry,mask_recovery
    import probe,fit37
    def forbidden(*a,**kw):
        raise AssertionError('used an earlier pose')
    for m,name in [(boundary_fit,'candidate'),(mask_recovery,'localize'),(contour_fit,'improve'),
                   (geometry_guard,'guarded_candidate'),(field_geometry,'fit_candidate'),
                   (probe,'estimate'),(fit37,'fit_seed')]:
        monkeypatch.setattr(m,name,forbidden)
    o,g,x,v,K=surface(13)
    rows=module.localize([o],g,x,v,K)
    assert rows[0]['valid_pose_6d']

def test_template_rejects_tied_orientation_and_does_not_fit_to_a_void():
    for o,g,x,v,K in (surface(17,360,360),surface(45,310,310)):
        r=module.candidate(o,g,x,v,K)
        assert not r['valid_pose_6d']
    o,g,x,v,K=surface(37)
    x[...,2]=1000.
    g[:]=100
    r=module.candidate(o,g,x,v,K)
    assert not r['valid_pose_6d']


def test_depth_completeness_still_applies_per_instance():
    from woodbox.depth_completeness import screen
    a=surface(0,missing=True)
    b=surface(0)
    row=module.candidate(*b)
    assert row['valid_pose_6d']
    bad=screen([row],a[2]/1000.,np.ones(2))[0]
    assert not bad['valid_pose_6d'] and bad['failure_reason']=='incomplete_depth_coverage'
    assert screen([row],b[2]/1000.,np.ones(2))[0]['valid_pose_6d']


def test_new_batch_uses_only_fixed_poses_and_has_auditable_cloud_seeds():
    root=Path(__file__).resolve().parents[1]/'experiments'
    batch=root/'ui_13'
    trace=root/'analysis_1/ui_13'
    if not (batch/'done.json').exists():
        batch=root/'geometry_50/ui_13'
        trace=root/'geometry_50/analysis'
    if not (batch/'done.json').exists():
        pytest.skip('requires achieved V50 batch')
    read=lambda p:json.loads(p.read_bytes())
    items=read(batch/'manifest.json')['items']
    assert len(items)==417
    count=0
    for it in items:
        key=Path(it['cam'])/it['key']
        r=read(batch/'frames'/key/'result.json')
        a=read(trace/key/'audit.json')['boxes']
        assert r['version']==50 and not r['grasp_ready']
        for b in r['instances']:
            assert not b['grasp_ready']
            if not b['valid_pose_6d']:
                assert b['failure_reason'] and not b.get('grasp_references')
                continue
            count+=1
            assert 'registration_fit' not in b
            assert b['model_width_length_mm']==[340.,390.]
            v=a[b['instance_id']]['template_fit']
            assert v['fit_count']>=32 and v['holdout_count']>=16
            assert v['seed_quad'] and v['cloud_quad'] and v['jitter_mm']<=2.
            assert b['depth_check']['reason'] is None
            assert b['measured_width_length_mm']==v['observed_mm']
            assert len(b['grasp_references'])==2*int(b['valid_grasp_reference'])
    assert count==read(root/'geometry_50/stats.json')['total']['poses50']

def test_reference_drop_is_not_unknown():
    o,g,x,v,K=surface(0)
    row=module.candidate(o,g,x,v,K)
    a=np.asarray(row['observed_width_edge_centers'][0]['pixel'])
    b=np.asarray(row['observed_width_edge_centers'][1]['pixel'])
    j,i=np.rint(a+(b-a)*8/390.).astype(int)
    block=np.s_[i-1:i+2,j-23:j+23]
    raw=x/1000.
    raw[block]=np.nan
    r=module.reference_depth(row,raw,np.ones(2))
    assert r['unknown_counts'][0]>0 and r['low_run']==[0.,0.]
    raw[block]=[0.,0.,1.08]
    r=module.reference_depth(row,raw,np.ones(2))
    assert r['low_run'][0]>r['limit'] and r['low_run'][1]==0.


def test_opposing_offsets_have_a_stable_center():
    from woodbox.board_template import register
    from woodbox.contour_registration import OUT,TANGENT,HALF
    # A systematic inwards bias on both opposite sides should not allow
    # different starting centres to slide freely on a plateau.
    pts=np.concatenate([n*(abs(n)@HALF-8.)+t*np.arange(-142.,142.,8.)[:,None]
                        for n,t in zip(OUT,TANGENT)])+[5.,3.]
    for seed in [(0,0,0),(-5,5,-2),(5,-5,2)]:
        T,d,_=register(pts,np.ones(len(pts)),seed)
        np.testing.assert_allclose(d,[5.,3.],atol=.15)
        assert np.linalg.det(T)>.999
