from detect37 import *
from fit37 import fit,resolve,WIDTH,LENGTH,HEIGHT
from probe import fit_projection
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
def run(job, *, localize=None, version=37, prepared=None, min_pair_fill=None):
    cam,p,dst=job
    start=time.time()
    im,xyz,v,_,reg=prepared if prepared is not None else load_frame(p,cam)
    K,_=fit_projection(xyz,v)
    assert K is not None
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    obs=read(cam,p)
    if localize is None:
        rows=resolve([fit(o,gray,xyz,v,K) for o in obs])
        from screen37 import blocked
        from fit37 import fail
        for i,r in enumerate(rows):
            if r['valid_pose_6d'] and blocked(r,xyz,v):rows[i]=fail(r,'foreground_occlusion')
    else:
        rows=localize(obs,gray,xyz,v,K)
    return write_results(job, rows, reg, version, min_pair_fill, start)


def write_results(job, rows, reg, version, min_pair_fill, start):
    """Shared output schema for cached and dynamically resolved observations."""
    cam,p,dst=job
    data=dict(version=version,frame=p.stem,image=str(p),registration=reg,coordinate_frame='PLY camera',length_unit='mm',
        angle_unit='deg',rotation_convention='Rz Ry Rx, X width, Y length, Z towards camera. Origin: observed face center.',
        nominal_lwh_mm=[LENGTH,WIDTH,HEIGHT],height_measured=False,grasp_ready=False,instances=rows)
    if version in (41,42,43,44,45,47,49,50,52,53,54):
        data.update(model_width_length_mm=[WIDTH,LENGTH],
                    fit_convention='Fixed board in measured plane. Observed spans are from paired edge responses. Height is nominal only.',
                    reference_convention='A/B refer to model width-edge midpoints. Backing is measured on the original cloud.')
    if version in (44,45,47,49):
        data['fit_convention'] = (
            'Frame model_width_length_mm is the nominal prior. Each instance stores its fitted '
            'rectangle dimensions in model_width_length_mm and independent observed edge spans '
            'in measured_width_length_mm. Height is nominal only.')
    if version==50:
        data['fit_convention'] = (
            'Rigid 340 x 390 mm template fitted directly to surface XYZ in the measured plane. '
            'RGB and XYZ transects refine SE(2) only. Observed spans come from unconstrained rim measurements.')
    if version in (55,56,57,58,59,60):
        data.update(rgb_edges='joint_fit', nominal_width_length_mm=[WIDTH,LENGTH],
            fit_convention='Direct in-plane rim lines from measured surface XYZ. RGB and native XYZ refine variable dimensions. No nominal-size registration.',
            reference_convention='A/B are opposite fitted width-edge midpoints. Their separation is the fitted length.')
    if version in (56,57,58,59,60):
        data['fit_convention']=(
            'Cross-sections of the candidate contour in the measured plane. '
            'Joint RGB and XYZ four-edge fit with variable dimensions and no preliminary rectangle. '
            'Nominal dimensions are for verification only.')
    if version in (57,58,59,60):
        data['fit_convention']='Dense plane estimation with perimeter samples. '+data['fit_convention']
    if version==59:
        data['fit_convention']=(
            'Maximum absolute JPEG luminance contrast per transect, measured native XYZ at the '
            'same pixel, depth-only fallback for unverified peaks. '+data['fit_convention'])
    if version==60:
        data['visible_edges'] = {'file':'rgb_rim.json','method':'rgb_contrast_consensus_xyz',
                                 'length_unit':'mm','grasp_ready':False}
        data['fit_convention'] = (
            'Supported panel pose with independent RGB boundary measurements stored in rgb_rim.json. '
            'Visible edge samples and grasp references have different roles. '+data['fit_convention'])
    if version==58:
        data['fit_convention']=(
            'RGB contrast peaks propose edge locations. Measured XYZ confirms material support. '
            +data['fit_convention'])
    if version==54:
        data['rgb_edges']='joint_fit'
        data['nominal_width_length_mm']=data.pop('model_width_length_mm')
        data['fit_convention']=(
            '340 x 390 mm initializes registration. Per-instance model_width_length_mm is the '
            'RGB + XYZ fit, measured_width_length_mm the unregularized XYZ cross-check.')
        data['reference_convention']='A/B are opposite fitted width-edge midpoints. Their separation is the fitted length.'
    if version==53:
        data['rgb_edges']='weak_support_only'
        data['fit_convention']=(
            'Fixed 340 x 390 mm rectangle registered and refined from XYZ. Optical votes '
            'may confirm weak sides but never move the rectangle. Independent rim spans in mm.')
    if version==52:
        data['rgb_edges']=False
        data['fit_convention']=(
            'Rigid 340 x 390 mm plate registered to XYZ. SAM3 membership and depth scans only, '
            'without optical rim votes. See template_fit.prior_fallback for weak measurements.')
    if version==49:
        data['fit_convention'] = (
            'Applied fits use a rigid nominal template. Measured spans come from unrestrained '
            'plane transitions. Retained fits keep the V47 geometry and observed rim distances.')
    if min_pair_fill is not None:data.update(min_pair_fill=min_pair_fill)
    out=dst/'frames'/cam/p.stem
    out.mkdir(parents=True,exist_ok=True)
    (out/'result.json').write_text(json.dumps(data,allow_nan=False))
    ok=[r for r in rows if r['valid_pose_6d']]
    return dict(camera=cam,frame=p.stem,poses=len(ok),pairs=sum(r['valid_grasp_reference'] for r in ok),
           sizes=[r['measured_width_length_mm'] for r in ok],reasons=[r['failure_reason'] for r in rows],seconds=time.time()-start)
if __name__=='__main__':
    cv2.setNumThreads(1)
    dst=HERE/sys.argv[1]
    jobs=list(items())
    if 'sample' in sys.argv:jobs=jobs[::15]
    else:assert all(cache(*j).exists() for j in jobs)
    with ProcessPoolExecutor(7) as pool:
        results=[]
        for i,r in enumerate(pool.map(run,[(c,p,dst) for c,p in jobs]),1):
            results.append(r)
            if i%50==0:print(i,sum(a['poses'] for a in results),flush=True)
    for c in ['FemtoBolt','435le']:
        a=[t for t in results if t['camera']==c]
        print(c,len(a),sum(r['poses'] for r in a),sum(r['pairs'] for r in a),Counter(z for r in a for z in r['reasons']))
        sizes=[s for r in a for s in r['sizes']]
        if sizes:print(np.percentile(sizes,[5,50,95],axis=0))
    (dst/'report.json').write_text(json.dumps(results))
