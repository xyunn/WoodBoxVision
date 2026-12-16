import numpy as np,cv2
def test_plane_and_first_exit():
    import fit37
    shape=(120,160)
    rec={}
    r=fit37.fit(dict(mask=np.ones(shape,'u1'),confidence=.8,instance_id='box_05'),
        np.zeros(shape,'u1'),np.zeros((*shape,3)),np.zeros(shape,bool),np.eye(3),audit=rec)
    assert r['failure_reason']=='insufficient_plane'
    assert rec['sample_points']==0 and 'scan' not in rec
def test_label_anchor_on_material():
    from replay import anchor
    y,x=np.nonzero(np.eye(12,dtype=bool))
    assert anchor(x,y) in [[i,i] for i in range(12)]
    assert anchor([],[]) is None
def test_reference_replay(tmp_path):
    from replay import build
    import json,pytest
    from test_archive_inputs import BATCH as root
    if not (root/'done.json').exists():pytest.skip('requires an archived field batch')
    frames=sorted((root/'frames/FemtoBolt').iterdir())
    d=next(f for f in frames if json.loads((f/'status.json').read_bytes())['poses']>0)
    a=build(d,tmp_path);result=json.loads((d/'result.json').read_text())
    assert set(a['boxes'])=={r['instance_id'] for r in result['instances']}
    assert all(t['rgb'] and (t['cloud'] is not None or not t['known']) for t in a['boxes'].values())
    for r in result['instances']:
        t=a['boxes'][r['instance_id']]
        if r['valid_pose_6d']:
            if result['version'] in (55,60):
                fit=t['template_fit']
                assert fit['method']==('section_rim' if result['version']==60 else 'direct_rim')
                if result['version']==60:
                    assert fit['edge_policy']=='rgb_first'
                    assert t['section_lines']
                    assert (d/'rgb_rim.json').exists()
                np.testing.assert_allclose(fit['fitted_mm'],r['model_width_length_mm'],atol=1e-5)
                np.testing.assert_allclose(fit['observed_mm'],r['measured_width_length_mm'],atol=1e-5)
                q=np.asarray(r['body_corners_3d_mm'])
                lengths=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
                np.testing.assert_allclose(lengths,np.tile(fit['fitted_mm'],2),atol=.01)
                assert not r['grasp_ready']
                if r['valid_grasp_reference']:
                    refs=[p['camera_mm'] for p in r['grasp_references']]
                    np.testing.assert_allclose(refs,(q[::2]+q[1::2])*.5,atol=.01)
            else:
                assert len(t['scan'])==4 and all(len(e['samples'])==49 for e in t['scan'])
                assert np.isclose(t['joint_score'],r['score'])
        assert t['reason']==r['failure_reason']
