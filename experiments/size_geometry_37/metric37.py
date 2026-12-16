"""Geometry, projection and binary I/O primitives shared with earlier offline versions."""
import numpy as np

# experiments/multistate_33/runtime/woodbox/pose.py
def _euler(rotation):
    """Decompose Rz @ Ry @ Rx; choose rz=0 at either gimbal lock."""
    horizontal = np.hypot(rotation[0, 0], rotation[1, 0])
    ry = np.arctan2(-rotation[2, 0], horizontal)
    if horizontal < 1e-9:
        rx = np.arctan2(-rotation[1, 2], rotation[1, 1])
        rz = 0.
    else:
        rx = np.arctan2(rotation[2, 1], rotation[2, 2])
        rz = np.arctan2(rotation[1, 0], rotation[0, 0])
    return np.rad2deg([rx, ry, rz]).tolist()

# experiments/multistate_33/runtime/woodbox/pose.py
def _angles(direction):
    x,y,z = direction
    return dict(azimuth_deg=float(np.degrees(np.arctan2(y, x))) if np.hypot(x,y)>1e-9 else None,
                elevation_deg=float(np.degrees(np.arctan2(z, np.hypot(x,y)))))

# experiments/multistate_33/runtime/woodbox/censored_face.py
def plane_points(uv, model, normal, offset):
    uv = np.asarray(uv)
    x = (uv - model[2]) @ np.linalg.inv(model[:2])
    ray = np.concatenate((x, np.ones(x.shape[:-1] + (1,))), axis=-1)
    return ray * (-offset / (ray @ normal))[..., None]

# experiments/multistate_33/profile_edges.py
def project(p, K):
    return p[..., :2]/p[..., 2:3] @ K[:2]+K[2]

# experiments/multistate_33/runtime/woodbox/pose_view.py
def _fit_projection(xyz, valid):
    """Fit pixel <- [X/Z,Y/Z,1] on spatial samples and validate on held-out rays."""
    bad = dict(status="insufficient_registered_rays")
    if xyz is None or valid is None or xyz.shape[:2] != valid.shape:
        return None, bad
    h,w = valid.shape
    step = max(1, min(h,w)//36)
    y,x = np.nonzero(valid[::step,::step])
    x,y = x*step,y*step
    p = xyz[y,x].astype(float)
    keep = np.isfinite(p).all(axis=1) & (p[:,2]>0)
    x,y,p = x[keep],y[keep],p[keep]
    if len(p)<60 or min(np.ptp(x)/w, np.ptp(y)/h)<.35:
        return None, bad
    rays = np.c_[p[:,:2]/p[:,2,None], np.ones(len(p))]
    pixels = np.c_[x,y]
    model,_,rank,_ = np.linalg.lstsq(rays[::2], pixels[::2], rcond=None)
    errors = np.linalg.norm(rays[1::2]@model-pixels[1::2],axis=1)
    median,p95 = np.percentile(errors,[50,95])
    good = bool(rank==3 and np.all(model.diagonal()[:2]>0) and
                np.linalg.cond(model[:2])<10 and median<=3 and p95<=8)
    metrics = dict(status="validated" if good else "projection_fit_rejected",
                   median_px=float(median), p95_px=float(p95), validation_samples=len(errors),
                   pixel_frame="working RGB", method="registered PLY ray fit, held-out pixels")
    if good:
        metrics["ray_to_working_pixel"] = model.tolist()
    return model if good else None, metrics

# experiments/rgb_edge_pose_35/metric_pose.py
def _plane(points, audit=None):
    # Fixed-seed hypotheses on equal-area face stations. Use all available
    # samples for two subsequent trimmed least-squares refinements.
    rng = np.random.default_rng(35)
    sample = points[rng.choice(len(points), min(650, len(points)), replace=False)]
    triples = sample[rng.integers(len(sample), size=(64, 3))]
    normals = np.cross(triples[:,1]-triples[:,0], triples[:,2]-triples[:,0])
    norms = np.linalg.norm(normals,axis=1)
    keep = norms > 1.
    if audit is not None:
        audit.update(hypotheses=int(keep.sum()),plane_sample=len(sample),rounds=[])
    if not keep.any():
        return None
    normals = normals[keep] / norms[keep,None]
    offsets = -np.einsum('ij,ij->i', triples[keep,0], normals)
    differences = np.abs(np.einsum('ik,jk->ij',sample,normals) + offsets)
    best = (differences <= 3.).sum(axis=0).argmax()
    normal, offset = normals[best], offsets[best]
    if audit is not None:
        audit['votes']=int((differences[:,best]<=3).sum())
    for threshold in (4., 3.5):
        inliers = points[abs(points @ normal + offset) <= threshold]
        if audit is not None:
            audit['rounds'].append([threshold,len(inliers)])
        if len(inliers) < max(60, .48*len(points)):
            return None
        center = inliers.mean(axis=0)
        centered = inliers-center
        values, axes = np.linalg.eigh(centered.T @ centered)
        if values[1] <= 1.:
            return None
        normal = axes[:,0]
        if normal @ center > 0:
            normal = -normal
        offset = -center @ normal
    noise = float(1.4826*np.median(abs(inliers @ normal + offset)))
    if audit is not None:
        audit.update(normal=normal.tolist(),offset=float(offset),noise=noise)
    return normal, float(offset), noise

SOURCE=np.dtype([('xyz','<f4',3),('rgb','u1',3)])
VERTEX=np.dtype([('xyz','<f4',3),('rgb','u1',3),('label','<u2'),('original','u1',3),('pixel','<u4')])
PALETTE=np.array([[45,201,190],[255,177,52],[103,155,255],[228,116,182],[173,215,85],
                  [175,139,248],[255,123,83],[74,199,237],[239,207,105],[71,198,129],
                  [226,119,127],[180,191,240],[211,154,88],[203,229,154],[255,156,201],[148,171,183]],np.uint8)

# experiments/fast_geometry_36/cloud36.py
def identify(row):
    n=int(row['instance_id'].split('_')[-1])
    if not 0<n<=65535: raise ValueError('invalid box number')
    return n

# experiments/fast_geometry_36/cloud36.py
def raw_map(p,shape):
    h,w=shape
    with open(p,'rb') as f:
        expected=['ply','format binary_little_endian 1.0',f'element vertex {h*w}',
                  'property float x','property float y','property float z',
                  'property uchar red','property uchar green','property uchar blue','end_header']
        if any(f.readline(512).strip()!=s.encode() for s in expected): raise ValueError(p)
        start=f.tell()
    if p.stat().st_size!=start+w*h*SOURCE.itemsize: raise ValueError('payload size')
    return np.memmap(p,dtype=SOURCE,mode='r',shape=(h,w),offset=start)

# experiments/fast_geometry_36/cloud36.py
def save_cloud(path,cloud):
    with path.open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\ncomment PLY camera XYZ in mm; label is box ID; source_index is zero-based row-major\n'
            f'element vertex {len(cloud)}\nproperty float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nproperty ushort instance_id\n'
            'property uchar original_red\nproperty uchar original_green\nproperty uchar original_blue\nproperty uint source_index\nend_header\n').encode())
        cloud.tofile(f)
