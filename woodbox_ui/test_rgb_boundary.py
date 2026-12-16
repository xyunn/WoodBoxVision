import json
import numpy as np
from woodbox import rgb_boundary as b


def scene(*,gap=False,flat=False,tilt=False):
    # 2 pixels/mm. A thin stripe at +2 mm, a stronger contour at +12.5 mm.
    K=np.array([[2000.,0.],[0.,2000.],[200.,400.]])
    y,x=np.indices((801,400))
    gray=np.where(x<176,25,np.where(x<197,150,190)).astype('u1')
    if flat: gray[:]=150
    z=np.full(gray.shape,1048.)
    if tilt: z=z+(y-400)*.01
    cloud=np.stack([(x-200)*z/2000.,(y-400)*z/2000.,z],-1)/1000.
    if gap: cloud[379:422]=np.nan
    corners=np.array([[0.,-170.,1000.],[0.,170.,1000.],[390.,170.,1000.],[390.,-170.,1000.]])
    return (cloud,K,gray),corners,np.array([0.,0.,-1.])


def test_distant_lower_seam_is_the_edge():
    native,q,n=scene()
    edge=b.measure_edge(native,q,n,0)
    assert edge['status']=='matched'
    assert abs(edge['offset_mm']-12.5)<=.5 and edge['height_mm']==-48.
    assert edge['center_mm'][2]==1048.
    assert edge['line_mm'][0][2]==1048.
    for uv,p in zip(edge['uv'],edge['xyz']):
        if p is not None:
            np.testing.assert_allclose(p,native[0][uv[1],uv[0]]*1000.,atol=.001)


def test_gaps_split_the_3d_edge_and_do_not_create_a_center():
    native,q,n=scene(gap=True,tilt=True)
    e=b.measure_edge(native,q,n,0)
    assert e['center_mm'] is None
    assert e['status']=='matched' and len(e['segments'])>=2
    for first,last in e['segments']:
        assert all(e['inliers'][first:last+1])
        assert not first<=len(e['xyz'])//2<=last
    json.dumps(e,allow_nan=False)


def test_rgb_detection_does_not_depend_on_depth_and_does_not_fall_back():
    native,q,n=scene()
    native[0][:]=0.
    e=b.measure_edge(native,q,n,0)
    assert e['status']=='no_depth' and e['offset_mm']>10 and not any(e['inliers'])
    no,q,n=scene(flat=True)
    e=b.measure_edge(no,q,n,0)
    assert e['status']=='no_contrast' and e['offset_mm'] is None and e['line_mm'] is None


def test_distributed_consensus_rejects_an_isolated_bright_patch():
    native,q,n=scene(flat=True)
    native[2][358:420,:175]=0
    assert b.measure_edge(native,q,n,0)['status']=='no_contrast'
