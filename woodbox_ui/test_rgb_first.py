"""Synthetic checks for RGB-first edge selection and its independent control."""
import numpy as np
import pytest
from test_template_first import surface
from woodbox import rgb_first as alg, section_rim as geom, dense_plane


def profile(contrast_at=2, *, hole=None, shadow=False, flat=False, contrast=150.):
    t=geom.rim.STEPS
    shape=(4,geom.N,len(t))
    valid=np.ones(shape,bool)
    if hole is not None:
        valid[...,t==hole]=False
    own=np.broadcast_to(t<1,shape)
    z=np.zeros(shape)
    if not flat:
        z[...,t>=1]=-72.
    z[~valid]=np.nan
    g=np.zeros_like(z)+190
    if shadow:
        g[...,t<-13]=12
    g[...,t>=contrast_at]-=contrast
    train=np.ones(shape[:2],bool)
    train[:,1::3]=False
    data=(np.zeros_like(train,float),g,z,valid,own,np.ones_like(valid))
    return data,np.zeros_like(train,float),train,1.


def test_bright_edge_with_verified_exit():
    p=profile(3,shadow=True)
    (obs,w),info=alg.crossings(*p)
    assert info['edge_policy']=='rgb_first'
    assert len(info['rgb_candidates'])==4
    assert np.allclose(obs[2][w[2]>0],2.5,atol=.2)
    assert (w[2][p[2]]>w[0][p[2]]).all()
    assert not w[:,:,1::3].any()
    # A changed image cannot move the independent physical control.
    (x,m),_=geom.crossings(*p)
    np.testing.assert_array_equal(obs[:2],x[:2])
    np.testing.assert_array_equal(w[:2],m[:2])


@pytest.mark.parametrize('params',[dict(flat=True),dict(contrast_at=15),
    dict(contrast=5),dict(contrast_at=4,hole=2),dict(contrast_at=-4,hole=-2)])
def test_inadmissible_optical_peak(params):
    (_,weight),info=alg.crossings(*profile(**params))
    assert not weight[2].any() and not any(info['rgb_fit_stations'])


def test_one_scratch_cannot_steer_an_edge():
    data,r,train,sigma=profile(contrast=0.)
    data[1][:,9:14,36:]=0.
    (_,weight),info=alg.crossings(data,r,train,sigma)
    assert any(info['rgb_candidates']) and not weight[2].any()


@pytest.mark.parametrize('angle',[0,17,45,129])
def test_geometry_and_rays_preserved(angle):
    o,g,x,v,K=surface(angle,width=344,length=388)
    image=np.repeat(g[...,None],3,axis=2)
    flag={}
    row=alg.candidate(o,g,x,v,K,flag,native=(x/1000.,K,image))
    assert row['valid_grasp_reference'] and not row['grasp_ready']
    np.testing.assert_allclose(row['model_width_length_mm'],[344,388],atol=1.8)
    info=row['template_fit']
    for name in ('rgb_share','native_rgb_share'):
        a=np.array(info[name])
        assert (a>.50).all() and (a<=.70000001).all()
    assert np.max(abs(np.array(info['rgb_edge_delta_mm'])))<=6.
    assert all(a<=b for a,b in zip(info['rgb_fit_stations'],info['rgb_candidates']))
    assert sum(info['rgb_fit_stations'])==len(flag['section_rgb_uv'])


def test_blind_or_missing_rgb_is_geometric_only():
    o,g,x,v,K=surface(20)
    g.fill(130)
    inputs=(o,g,x,v,K)
    native=(x/1000.,K,np.repeat(g[...,None],3,axis=2))
    base=dense_plane.candidate(*inputs,native=native)
    r=alg.candidate(*inputs,native=native)
    assert base['valid_pose_6d'] and r['valid_pose_6d']
    np.testing.assert_allclose(base['body_corners_3d_mm'],r['body_corners_3d_mm'])
    assert not any(r['template_fit']['native_rgb_share'])
    assert not any(r['template_fit']['rgb_share'])
    assert not alg.candidate(o,g,x,np.zeros_like(v),K)['valid_pose_6d']


def test_disconnected_native_depth_disallows_optical_vote():
    t=np.arange(-20.,21.)
    x=np.broadcast_to(np.arange(len(t)),(4,83,len(t)))
    y=np.zeros_like(x)
    z=np.broadcast_to(np.where(t<=0,0.,-30.),x.shape)
    g=np.repeat(np.where(t<5,184,30)[None,:,None],3,axis=2).astype('u1')
    t0=np.zeros(x.shape[:2])
    keep=np.ones_like(t0)
    ok=np.ones_like(x,bool)
    ok[...,21]=False
    p,w=alg.native_peaks(g,(x,y,z,ok,t),t0,keep)
    assert not w.any()
