"""V43. Verify fixed-size face hypotheses against measured exterior material.

The full RGB silhouette may include external structures. A second seed built
from near-plane XYZ must satisfy the tighter limits for the board itself.
This check runs before occlusion resolution, so a rejected candidate cannot
suppress another face or act as a trusted foreground neighbour.
"""
import numpy as np

from fit37 import WIDTH, LENGTH, fail, fit_seed
from probe import project
from woodbox.edge_occlusion import localize as resolve_frame
from woodbox.field_geometry import fit_candidate
from woodbox.size_fit import model_fit
from woodbox.visibility import review_projections

VERSION = 43
MIN_PAIR_FILL = .70
# The raw contour can include the external handles. Check both measured
# spans before accepting a wide silhouette; keep a tighter bound on re-scan.
def _limits(lower, width_upper, length_upper):
    return tuple((round(size*lower, 3),round(size*hi, 3))
                 for size,hi in ((WIDTH,width_upper),(LENGTH,length_upper)))


SEED_LIMITS = _limits(.85, 1.28, 1.44)
BOARD_LIMITS = _limits(.85, 1.15, 1.15)
MATERIAL_LIMITS = _limits(.80, 1.15, 1.15)
MIN_SPREAD = MATERIAL_LIMITS[0][0]
SAMPLES = 49
EXTERIOR = (8., 16., 24.)
PLANE_TOL = 10.
OUTSIDE_MIN = 35  # at least 70% of 49 transects must show continuous material
AXIS_LIMIT = 45.  # which of two perpendicular axes is closer, modulo 180°


def guard_reason(axis_conflict, counts):
    if axis_conflict:
        return 'truncated_axis_conflict'
    if max(counts) >= OUTSIDE_MIN:
        return 'board_continues_outside'
    return None


def check_board(row, mask, xyz, valid, K, first_axis, first_pose):
    """Count transects crossing a purported boundary on one observed surface."""
    corners = np.asarray(row['body_corners_3d_mm'])
    R = np.asarray(row['rotation_matrix'])
    h, w = mask.shape
    border = any(side.any() for side in (mask[0],mask[-1],mask[:,0],mask[:,-1]))
    cosine = np.clip(abs(first_axis @ R[:,0]), 0., 1.)
    change = float(np.degrees(np.arccos(cosine)))
    retry = row.get('geometry_source') == 'material_rescan'
    conflict = border and retry and not first_pose and change >= AXIS_LIMIT

    # Follow real camera rays in a centred strip on each of the four sides.
    # A missing depth, another instance or a height step breaks continuity.
    center = corners.mean(0)
    mid = .5*(corners+np.roll(corners,-1,axis=0))
    normals = mid-center
    normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    tangents = np.roll(corners,-1,axis=0)-corners
    tangents /= np.linalg.norm(tangents,axis=1,keepdims=True)
    stations = np.linspace(-120.,120.,SAMPLES)
    along = mid[:,None,:]+stations[None,:,None]*tangents[:,None,:]
    offsets = np.array([-8., 0., *EXTERIOR])
    probes = along[:,:,None,:]+normals[:,None,None,:]*offsets[None,None,:,None]
    uv = project(probes,K)
    live = (probes[...,2]>0) & np.isfinite(uv).all(axis=-1)
    x,y = np.rint(np.where(live[...,None],uv,0)).astype(int).transpose(3,0,1,2)
    live &= (x>=0)&(x<w)&(y>=0)&(y<h)
    x,y = x.clip(0,w-1), y.clip(0,h-1)
    plane = np.abs((xyz[y,x]-center)@R[:,2]) <= PLANE_TOL
    same = live & valid[y,x] & (mask[y,x]>0) & plane
    counts = same.all(axis=2).sum(axis=1).tolist()
    return dict(touches_border=border, rescan=retry, first_pose=first_pose,
                axis_change_deg=change, axis_limit_deg=AXIS_LIMIT,
                axis_conflict=conflict, exterior_mm=list(EXTERIOR), residual_mm=PLANE_TOL,
                samples=SAMPLES, outside_counts=counts, outside_min=OUTSIDE_MIN,
                reason=guard_reason(conflict,counts))


def guarded_candidate(o,gray,xyz,valid,K,audit=None,*,screen=None):
    # Capture the original projected width even on an unsuccessful first fit.
    # The V41 consistency check compares two completed fits only.
    first_axis = None
    first_pose = False
    def fitter(obs,gray,xyz,valid,K,seed,evidence,adjust=None):
        nonlocal first_axis, first_pose
        result = fit_seed(obs,gray,xyz,valid,K,seed,evidence,adjust,
                          model_fit=model_fit, min_spread=MIN_SPREAD, span_limits=MATERIAL_LIMITS,
                          seed_limits=SEED_LIMITS if adjust is None else BOARD_LIMITS)
        if adjust is None:
            first_axis = seed[1][:,0]
            first_pose = result['valid_pose_6d']
        return result

    row = fit_candidate(o,gray,xyz,valid,K,audit,screen=screen,fitter=fitter)
    if not row['valid_pose_6d']:
        return row
    guard = check_board(row,o['mask'],xyz,valid,K,first_axis,first_pose)
    if audit is not None:
        audit['board_guard'] = guard
    if guard['reason']:
        return dict(fail(o,guard['reason']),board_guard=guard)
    return row


def localize(obs,gray,xyz,valid,K,audits=None):
    return resolve_frame(obs,gray,xyz,valid,K,audits,candidate=guarded_candidate,
                         postcheck=review_projections)


def run(job, *, save_views=False, min_pair_fill=MIN_PAIR_FILL):
    from paired_input import load_frame
    from run37 import run as run_frame
    cam,path,dst=job
    prepared=load_frame(path,cam)
    status=run_frame(job,localize=localize,version=VERSION,prepared=prepared,
                     min_pair_fill=min_pair_fill)
    if save_views:
        from export37 import export
        status['points']=export(dst/'frames'/cam/path.stem,prepared=prepared)
    return status
