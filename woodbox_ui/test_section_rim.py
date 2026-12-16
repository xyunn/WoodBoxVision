"""Section geometry tests in camera millimetres, independent of field frames."""
import numpy as np
import pytest
from test_template_first import surface
from woodbox import section_rim as sections, direct_rim, board_template, template_first


@pytest.mark.parametrize('angle,w,l',[(0,340,390),(17,346,382),(46,330,384),
                                      (94,345,399),(155,334,381)])
def test_no_preliminary_box_or_registration(monkeypatch,angle,w,l):
    def forbidden(*args,**kwargs):
        raise AssertionError('called rectangle initialization')
    for module,names in ((direct_rim,['axes','footprint','rim_lines','optimize']),
                        (board_template,['principal_axes','register','observed_rim']),
                        (template_first,['match','optimize'])):
        for name in names:
            monkeypatch.setattr(module,name,forbidden)
    target,gray,xyz,v,K=surface(angle,width=w,length=l)
    audit={}
    why,scan=sections.sections(target['mask'],xyz,v,K,audit)
    assert not why and scan is not None
    assert not {'initial','seed_size','quad'} & set(audit)
    assert not {'initial_mm','cloud_quad','seed_quad'} & set(audit['template_fit'])
    assert len(audit['section_lines'])==len(audit['contour_points'])+len(audit['contour_holdout'])
    assert np.all(scan[-1][:,1::3]==False)
    audit={}
    r=sections.candidate(target,gray,xyz,v,K,audit,native=(xyz/1000,K))
    assert r['valid_grasp_reference'] and not r['grasp_ready']
    np.testing.assert_allclose(r['model_width_length_mm'],[w,l],atol=1.6)
    assert r['template_fit']['method']=='section_rim'
    assert not r['boundary'].get('coarse_quad')
    points=np.asarray([p['camera_mm'] for p in r['grasp_references']])
    q=np.asarray(r['body_corners_3d_mm'])
    np.testing.assert_allclose(points,(q[::2]+q[1::2])/2)
    assert len(audit['section_depth_uv'])<=len(audit['contour_points'])


def test_stronger_isolated_image_edge_loses_to_continuous_edge():
    # Local contour endpoints wander. Candidates in common plane coordinates
    # have a coherent boundary, plus a stronger but isolated shadow.
    u=np.linspace(-2.,2.,9)[None,:]
    loc=np.zeros((1,9,2))
    loc[0,:,0]=3.-u
    loc[0,4,1]=11.
    score=np.full_like(loc,.7)
    score[0,4,1]=1.
    pos,w,count=sections.choose(loc,score,u,loc!=0,min_votes=2)
    assert count==1 and w.min()>0
    np.testing.assert_allclose(pos+u,3.)


def test_missing_depth_is_never_a_crossing():
    N=sections.N
    t=np.arange(-35,36)
    shape=(4,N,len(t))
    valid=np.broadcast_to(t<0,shape)
    data=(np.zeros((4,N)),(valid*240.).astype('f'),np.where(valid,0.,np.nan),
          valid,valid,np.ones_like(valid))
    (_,weight),_=sections.crossings(data,np.zeros((4,N)),np.ones((4,N),bool),1.)
    assert not weight[0].any() and not weight[2].any()
    o,g,x,v,K=surface(25)
    assert not sections.candidate(o,g,x,np.zeros_like(v),K)['valid_pose_6d']


def test_unconfirmed_surface_does_not_issue_ab():
    o,g,x,v,K=surface(22)
    x/=x[:,:,2,None]/1000.
    r=sections.candidate(o,np.full_like(g,115),x,v,K)
    assert not r['valid_pose_6d'] and not r.get('grasp_references')
    row=sections.candidate(*surface(16,width=360))
    assert not row['valid_grasp_reference'] and not row.get('grasp_references')


def test_contact_strip_inside_face_keeps_missing_depth_guard():
    o,g,x,v,K=surface(0)
    r=sections.candidate(o,g,x,v,K)
    assert r['valid_grasp_reference']
    p,q=[np.array(a['pixel']) for a in r['grasp_references']]
    u,v=np.rint(p+(q-p)*8/np.linalg.norm(q-p)).astype(int)
    raw=x/1000.
    raw[v-2:v+3,u-28:u+29]=np.nan
    check=template_first.reference_depth(r,raw,np.ones(2))
    assert check['bad_run'][0]>check['limit'] and check['bad_run'][1]==0
