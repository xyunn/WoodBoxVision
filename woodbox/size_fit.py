"""Known-size board localization in camera millimetres (V41).

The measured plane determines height and tilt. Each candidate rotation
and its in-plane translations define a rigid 340 x 390 mm rectangle.
Opposite edges share translation, so a single strong peak cannot stretch
the board. Only measured lines contribute to the size and support gates.
"""
from functools import partial

import numpy as np
from fit37 import ANGLES, WIDTH, LENGTH, fit_seed
from woodbox.field_geometry import fit_candidate
from woodbox.edge_occlusion import localize as resolve_frame

SIZE = np.array([WIDTH, LENGTH])
# Penalties are in edge-score units per mm^2. These are engineering weights.
DISTANCE_COST = .0035
CENTER_COST = .08/28


def _axis(left, right, span, cosine):
    """Eliminate the common centre coordinate for each pair of observed lines.

    With distances u,v along the rotated normal, the centre inferred from the
    negative side is D/2-u, and from the positive side v-D/2. The weighted
    least-squares minimizer below is exact at each angle for each pair.
    """
    a, ca, da = left
    b, cb, db = right
    u = cosine[:,None,None] * da[None,:,None]
    v = cosine[:,None,None] * db[None,None,:]
    wa = .65 + .35*ca[:,:,None]
    wb = .65 + .35*cb[:,None,:]
    tx = (wa*(.5*span-u) + wb*(v-.5*span))/(wa+wb)
    residual_cost = wa*wb/(wa+wb)*(u+v-span)**2
    score = (a[:,:,None] + b[:,None,:] - DISTANCE_COST*residual_cost
             - CENTER_COST*np.abs(tx))
    # Keep the original admissibility envelope, including the independent
    # size limits on observed spans. More stringent checks follow the solve.
    width = da[:,None] + db[None,:]
    invalid = ((width < span*(.90 if span == WIDTH else .915)) |
               (width > span*1.07) | (np.abs(db[None,:]-da[:,None])>78.))
    score[:,invalid]=-25.
    k=np.arange(len(score))
    i,j=np.unravel_index(score.reshape(len(score),-1).argmax(1),width.shape)
    return score[k,i,j], (i,j), tx[k,i,j]


def solve(profiles):
    """Joint metric pose search over four measured response fields."""
    cosine=np.cos(np.deg2rad(ANGLES))
    x,ix,tx=_axis(*profiles[:2],WIDTH,cosine)
    y,iy,ty=_axis(*profiles[2:],LENGTH,cosine)
    return x+y-.005*np.abs(ANGLES), ix+iy, np.column_stack((tx,ty))


def model_fit(profiles, prior_score, prior_indices):
    scores,indices,offsets=solve(profiles)
    k=int(scores.argmax())
    angle=np.deg2rad(ANGLES[k])
    chosen=[int(ids[k]) for ids in indices]
    distances=np.array([p[2][i] for p,i in zip(profiles,chosen)]).reshape(2,2)*np.cos(angle)
    offset=offsets[k]
    errors=distances-SIZE[:,None]*.5-offset[:,None]*np.array([-1.,1.])
    meta=dict(model_mm=SIZE.tolist(),observed_mm=distances.sum(1).tolist(),
              edge_offset_mm=errors.ravel().tolist(),
              rms_mm=float(np.sqrt(np.mean(errors**2))),
              center_shift_mm=None,angle_shift_deg=None)
    # Diagnostic only. The unconstrained winner never seeds the rigid search.
    if prior_score.max()>=1.05:
        old=int(prior_score.argmax())
        da=np.deg2rad(ANGLES[old])-angle
        obs=np.array([p[2][i] for p,i in zip(profiles,prior_indices)]).reshape(2,2)
        t=(obs[:,1]-obs[:,0])*.5*np.cos(np.deg2rad(ANGLES[old]))
        original=np.array([[np.cos(da),-np.sin(da)],[np.sin(da),np.cos(da)]])@t
        meta.update(center_shift_mm=float(np.linalg.norm(offset-original)),
                    angle_shift_deg=float(ANGLES[k]-ANGLES[old]))
    return scores, chosen, offset, SIZE, meta


def localize(obs,gray,xyz,valid,K,audits=None,*,postcheck=None):
    metric_seed=partial(fit_seed,model_fit=model_fit)
    return resolve_frame(obs,gray,xyz,valid,K,audits,
                         candidate=partial(fit_candidate,fitter=metric_seed),postcheck=postcheck)


def run(job, *, save_views=False, min_pair_fill=.79):
    from paired_input import load_frame
    from run37 import run as run_frame
    cam,path,dst=job
    prepared=load_frame(path,cam)
    status=run_frame(job,localize=localize,version=41,prepared=prepared,
                     min_pair_fill=min_pair_fill)
    if save_views:
        from export37 import export
        status['points']=export(dst/'frames'/cam/path.stem,prepared=prepared)
    return status

