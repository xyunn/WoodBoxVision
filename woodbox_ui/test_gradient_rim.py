"""Native RGB maxima and actual per-pixel PLY support, V59."""
import numpy as np
import pytest
from test_template_first import surface
from woodbox import gradient_rim as alg


def strip(outside=0., *, missing=False, reverse=False, far=False, tilt=0., layer=0.):
    # 2 pixels/mm, optical centre (64,12). Negative Y is outward for side A.
    w=129
    t=(np.arange(w)-64)/2
    lum=np.where(t>=2.,55,180)
    if far:
        lum=np.where(t>=12.,240,lum)
    if reverse:
        lum=255-lum
    img=np.tile(lum.astype('u1'),(32,1))
    cam=np.array([[2000.,0.],[0.,2000.],[64.-tilt*2,12.]])
    y,x=np.indices(img.shape)
    z=np.where(t>=1.,1000.+outside,1000.)+y*0.+layer
    xyz=np.stack([(x-cam[2,0])*z/2000.,(y-12)*z/2000.,z],axis=-1)/1000.
    if missing:
        xyz[:,67:69]=np.nan
    base=np.array([[[tilt,0.,1000.]]])
    return alg.match((xyz,cam,img),base,np.array([[1.,0.,0.]]),np.array([0.,0.,-1.]),
                     np.zeros((1,1)),np.ones((1,1),bool),6.)


@pytest.mark.parametrize('rev',[False,True])
def test_peak_is_actual_xyz_not_plane_intersection(rev):
    a=strip(8.,reverse=rev,tilt=200.)
    assert a['use'].item()
    assert a['ray'].item()==pytest.approx(1.75)
    assert a['height'].item()==pytest.approx(-8.)
    assert a['point'].item()==pytest.approx(3.616)
    assert a['pixel'].reshape(-1).tolist()==[68,12]


def test_far_side_of_gap_is_not_the_local_peak():
    a=strip(8.,far=True)
    assert a['ray'].item()==pytest.approx(1.75)
    assert a['use'].item()


@pytest.mark.parametrize('opts',[dict(outside=48.),dict(outside=8.,missing=True),dict(outside=0.),dict(layer=8.),dict(layer=8.,outside=2.)])
def test_low_missing_or_paint_cannot_move_rim(opts):
    assert not strip(**opts)['use'].any()


@pytest.mark.parametrize('angle',[0,17,45,129])
def test_complete_face(angle):
    o,g,x,v,K=surface(angle,width=344,length=388)
    flag={}
    row=alg.candidate(o,g,x,v,K,flag,native=(x/1000.,K,g))
    assert row['valid_pose_6d'] and not row['grasp_ready']
    np.testing.assert_allclose(row['model_width_length_mm'],[344,388],atol=2.)
    info=row['template_fit']
    assert info['edge_policy']=='gradient_xyz'
    for src in ('rgb_share','native_rgb_share'):
        assert max(info[src])<=.70000001
    if angle in (17,45,129):
        assert sum(info['native_rgb_stations'])>0
    assert sum(info['rgb_fit_stations'])==len(flag['section_rgb_uv'])
    assert all(a<=b for a,b in zip(info['native_rgb_stations'],info['native_rgb_candidates']))


def test_uniform_gray_gives_identical_xyz_control():
    from woodbox import dense_plane
    o,g,x,v,K=surface(17)
    g.fill(128)
    r=alg.candidate(o,g,x,v,K,native=(x/1000.,K,g))
    raw=(x/1000.,K,np.repeat(g[...,None],3,axis=2))
    old=dense_plane.candidate(o,g,x,v,K,native=raw)
    assert r['valid_pose_6d'] and not any(r['template_fit']['native_rgb_stations'])
    np.testing.assert_allclose(r['body_corners_3d_mm'],old['body_corners_3d_mm'])


def test_full_band_reports_low_xyz_and_never_fills_missing_points():
    from gradient_view import wide_peaks
    # Along a vertical side. A bright-dark seam lies six pixels to its left.
    x,y=np.meshgrid(np.arange(121),np.arange(321))
    K=np.array([[1000.,0.],[0.,1000.],[60.,160.]])
    q=np.array([[0.,-140.,1000.],[0.,140.,1000.],[160.,140.,1000.],[160.,-140.,1000.]])
    n=np.array([0.,0.,-1.])
    gray=np.where(x<55,30,190).astype('u1')
    data=np.stack([x-60.,y-160.,x*0.+1048.],axis=-1)/1000.
    a=wide_peaks((data,K,gray),q,n,0)
    assert a['known']==121 and a['height']==-48.
    assert 5.0<=a['offset']<=6.0
    data[:]=np.nan
    b=wide_peaks((data,K,gray),q,n,0)
    assert b['known']==0 and b['height'] is None and len(b['samples'])==121
    assert all(p['xyz'] is None and p['h'] is None for p in b['samples'])
