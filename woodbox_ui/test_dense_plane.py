"""Metric plane sampling with independent validation of raw material support."""
import cv2
import numpy as np
import pytest
from test_template_first import surface
from woodbox import dense_plane as d, board_template as original
from woodbox import direct_rim, template_first


@pytest.mark.parametrize('angle,width,length',[(0,340,390),(18,348,381),(45,329,394),(90,342,387),(162,334,385)])
def test_denser_perimeter_is_observed_not_synthesized(monkeypatch,angle,width,length):
    o,g,xyz,v,K=surface(angle,width=width,length=length)
    prior={}
    original.fit_plane(o['mask'],xyz,v,prior)
    def forbidden(*a,**kw):
        raise AssertionError('V57 used a preliminary rectangle or V56 plane fit')
    for m,key in ((original,'fit_plane'),(direct_rim,'footprint'),(direct_rim,'rim_lines'),
                  (original,'register'),(template_first,'match')):
        monkeypatch.setattr(m,key,forbidden)
    info={}
    r=d.candidate(o,g,xyz,v,K,info,native=(xyz/1000,K))
    assert r['valid_grasp_reference'] and not r['grasp_ready']
    np.testing.assert_allclose(r['model_width_length_mm'],[width,length],atol=1.6)
    assert info['sample_points']>prior['sample_points']
    assert info['plane_sample']>prior['plane_sample']
    assert 0<info['edge_inlier_count']<=info['edge_sample_count']
    assert info['plane_gate_mm']==info['rounds'][-1][0]
    assert info['core_sample_count']+info['edge_sample_count']==info['sample_points']
    assert info['edge_sample_count']<=d.BAND_FRACTION*info['core_sample_count']
    assert 'initial' not in info and 'initial_mm' not in info['template_fit']
    t=np.array(info['edge_samples'])
    assert len(t)>0
    D=cv2.distanceTransform(o['mask'],cv2.DIST_C,3)[t[:,1],t[:,0]]
    assert np.all((D>info['edge_guard_px'])&(D<=info['edge_band_px']))
    assert v[t[:,1],t[:,0]].all()


def test_defective_boundary_and_protrusion_are_not_plane_support():
    o,g,x,valid,K=surface()
    mask=o['mask']
    dist=cv2.distanceTransform(mask,cv2.DIST_C,3)
    belt=(dist>0)&(dist<=12)
    x[belt,2]+=45.
    x[275:305,:,2]-=16.
    x[395:425,:,2]-=16.
    valid[:,:220]=False
    x[~valid]=np.nan
    audit={}
    result=d.fit_plane(mask,x,valid,audit)
    assert result is not None
    c,n,noise,_=result
    assert abs(c[2]-1000.)<.1 and noise<.1
    assert 0<audit['edge_sample_count'] and not audit['edge_inlier_count']
    assert all(valid[y,x] for x,y in audit['edge_samples'])
    assert d.fit_plane(mask,x,np.zeros_like(valid),{}) is None


def test_plane_is_reproducible_and_rim_cannot_exceed_budget():
    o,g,x,valid,K=surface(31)
    x[...,2]+=np.random.default_rng(871).normal(0,1.5,valid.shape)
    a,b={},{}
    for dest in (a,b):
        assert d.fit_plane(o['mask'],x,valid,dest)
    assert a==b
    assert 4<=a['plane_gate_mm']<=5
    assert a['plane_sample']==d.VOTE_LIMIT
    assert a['hypothesis_count']==d.HYPOTHESES


def test_reference_does_not_bridge_depth_hole():
    o,g,x,v,K=surface(9)
    r=d.candidate(o,g,x,v,K)
    p,q=[np.array(a['pixel']) for a in r['grasp_references']]
    i,j=np.rint(p+8*(q-p)/np.linalg.norm(q-p)).astype(int)
    raw=x/1000.
    raw[j-9:j+10,i-30:i+31]=np.nan
    z=template_first.reference_depth(r,raw,np.ones(2))
    assert z['bad_run'][0]>z['limit'] and z['bad_run'][1]==0
