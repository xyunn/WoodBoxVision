"""V49 fixed-metric contour refinement after the complete V47 decision.

A raw observation that failed localization is never offered to ICP. A proposal
is provisional until the new geometry passes independent reserve sections and
the board, reference, foreground, overlap and native depth checks again.
"""
from pathlib import Path

import cv2
import numpy as np
from woodbox.native_rim import NativeRim

from fit37 import evaluate_face
from metric37 import raw_map
from screen37 import blocked
from woodbox import boundary_fit as rim
from woodbox import depth_completeness as depth
from woodbox.contour_registration import HALF, OUT, TANGENT, local_cloud, optical, oriented_edges, propose
from woodbox.edge_occlusion import compare_overlap, frame
from woodbox.geometry_guard import check_board, MIN_PAIR_FILL
from woodbox.mask_recovery import run_with_checks

VERSION = 49


def optical_scores(c,R,h,K,raster,profiles):
    """Count aligned Canny edges at the rim or on its continuous outside step.

    A visible background edge can be displaced from the physical rim. Allow
    that correspondence only across a measured, one-sided transition. Do not
    count unknown depth, an interior seam, or a return to the original plane.
    """
    n = rim.STATIONS
    keys = np.repeat(np.arange(4),n)
    arc = np.linspace(-.88,.88,n)
    sides = OUT[:,None,:]*h + (arc[None,:,None]*TANGENT[:,None,:]*h)
    off = optical(sides.reshape(-1,2),keys,c,R,K,raster,16).reshape(4,n)
    z,valid = profiles[2:4]
    zj = z[...,rim.BAND-8]
    inner = valid[...,rim.BAND-8] & (abs(zj)<10)
    delta = np.rint(np.nan_to_num(off)).astype(int)
    idx = (delta[...,None]*np.array([.5,.75,1.])).round().astype(int)+rim.BAND
    along = np.take_along_axis(z,idx,2)
    known = np.take_along_axis(valid,idx,2).all(2)
    high = (along>4.).all(2) & (along[:,:,2]>10.)
    low = (along< -4.).all(2) & (along[:,:,2]< -10.)
    transition = inner & known & (off>5.) & (off<=16.) & (high|low)
    return (abs(off)<=5.) | transition

def contour_backing(local,side,active):
    """Independent arc support from a measured transition with a nearby RGB edge."""
    points = np.zeros((4,rim.STATIONS),bool)
    for j,t in enumerate(TANGENT):
        a = np.linspace(-.88,.88,rim.STATIONS)*(abs(t)@HALF)
        u = local[(side==j)&active]@t
        points[j] = (abs(a[:,None]-u)<=4.).any(1)
    return points


def candidate(old,o,raw,scale,gray,xyz,valid,K,raster,info,audit,native):
    c,R,h = frame(old)
    # A box whose original observation requires an occlusion exception or
    # competes with another edge cannot be re-authorized by a better fit.
    if old.get('occlusion_review') or old.get('failure_reason') in (
            'rim_occlusion','rim_reference_unconfirmed','projection_reference_withheld'):
        return 'occlusion' if old.get('failure_reason')!='rim_reference_unconfirmed' else 'reference_guard',None
    pts = local_cloud(raw,scale,K,c,R,h)
    why,proposal = propose(pts,h,c,R,K,raster,info,2,audit,native)
    if why:
        return why,None
    T,d,dims,offset,p,side,active = proposal
    if not native.lateral(c,R,h,T,d,HALF,info):
        return 'side_conflict',None
    C = c+R[:,:2]@d
    A = R.copy()
    A[:,:2] = R[:,:2]@T.T
    args = gray,xyz,valid,K,o['mask']
    initial = rim.profiles(c,R,h,*args)
    data = rim.profiles(C,A,HALF,*args)
    aligned = optical_scores(C,A,HALF,K,raster,data)
    before = optical_scores(c,R,h,K,raster,initial).mean(1)
    after = aligned.mean(1)
    info.update(rgb_before=float(before.mean()),rgb_after=float(after.mean()),
                rgb_sides_before=before.tolist(),rgb_sides_after=after.tolist())
    # Reject substantial disagreement with real image edges, in particular on
    # the two reference sides. No optical signal is not evidence against depth.
    if (before.mean()-after.mean()>.18 or
            np.max((before-after)[[0,2]])>.32):
        return 'edge_conflict',None
    arc = contour_backing((p-d)@T.T,side,active) & aligned
    edges = rim.rim_evidence(data,extra=arc)
    shifts = OUT@(d@T.T)+HALF[[1,0,1,0]]-T[0,0]*h[[1,0,1,0]]
    rim.competing_edges(initial,edges,shifts)
    supports = np.array([e['support'] for e in edges])
    info['supports'] = supports.tolist()
    if min(supports)<rim.MIN_SUPPORT or max(e['drop'] for e in edges)>rim.MAX_DROP:
        return 'edge_conflict',None
    if max(e['occlusion'] for e in edges)>rim.MAX_OCCLUSION or any(e['competing'] for e in edges):
        return 'occlusion',None
    size = dict(model_mm=(2*HALF).tolist(),nominal_mm=(2*HALF).tolist(),
                observed_mm=dims.tolist(),edge_offset_mm=offset[rim.ORDER].tolist(),
                rms_mm=float(np.sqrt(np.mean(offset**2))),
                center_shift_mm=info['shift_mm'],angle_shift_deg=info['angle_deg'])
    row = evaluate_face(o,xyz,valid,K,C,A,2*HALF,dims,supports[rim.ORDER],
                        old['score'],size,audit)
    if not row['valid_pose_6d']:
        return 'board_guard',None
    for k in ('geometry_source','initial_reason','recovery'):
        if k in old:
            row[k] = old[k]
    gu = check_board(row,o['mask'],xyz,valid,K,R[:,0],True)
    if gu['reason']:
        return 'board_guard',None
    if blocked(row,xyz,valid,audit):
        return 'occlusion',None
    check = depth.measure(row,raw,scale,audit)
    if check['reason']:
        return 'depth_guard',None
    row['depth_check'] = check
    if min(supports)<rim.REF_MIN_SUPPORT or max(e['drop'] for e in edges)>rim.REF_MAX_DROP:
        row.update(valid_grasp_reference=False,grasp_references=[],grasp_reference_edge_indices=[],
                   failure_reason='rim_reference_unconfirmed')
    if old['valid_grasp_reference'] and not row['valid_grasp_reference']:
        return 'reference_guard',None
    # Releasing a formerly withheld pair needs well-supported A/B profiles,
    # measured free spans and small independent errors on BOTH sides.
    if not old['valid_grasp_reference'] and row['valid_grasp_reference']:
        if (old['failure_reason'] not in ('width_unconfirmed','length_unconfirmed','edge_backing_unconfirmed')
                or info['after_p90_mm']>5 or max(info['holdout_sides_mm'])>3
                or min(supports[[0,2]])<.75 or min(supports)<.6
                or min(t['backing'] for t in row['grasp_references'])<.75):
            return 'reference_guard',None
    bounds = dict(old['boundary'],coarse_quad=old['body_corners'],fitted_mm=size['model_mm'],
                  center_shift_mm=info['shift_mm'],angle_shift_deg=info['angle_deg'],edges=edges)
    row['boundary'] = bounds
    if audit is not None:
        audit.update(boundary=bounds,size_fit=size,board_guard=gu)
    return None,row


def improve(rows,reg,masks,gray,xyz,valid,K,audits=None):
    """Input is the V47 outcome including depth rejections. Never mutate it."""
    if not any(r['valid_pose_6d'] for r in rows):
        return rows
    raw = raw_map(Path(reg['source_ply']),reg['source_shape'])['xyz']
    scale = np.array(reg['source_to_working_scale'])
    raster = oriented_edges(gray)
    source = Path(reg['source_ply']).with_suffix('.jpg')
    native = NativeRim(raw,lambda:cv2.imread(str(source),cv2.IMREAD_GRAYSCALE))
    obs = {o['instance_id']:o for o in masks}
    peers = {r['instance_id']:r for r in rows if r['valid_pose_6d']}
    protected = {part.get('neighbor') for r in peers.values()
                 for part in (r.get('occlusion_review') or {}).get('regions',[])}
    for old in sorted(peers.values(),key=lambda row: (-row['score'],row['instance_id'])):
        key = old['instance_id']
        report = dict(before_quad=old['body_corners'],before_wh_mm=old['model_width_length_mm'],
                      before_observed_mm=old['measured_width_length_mm'])
        alt = {} if audits is not None else None
        if key in protected:
            reason,new = 'occlusion',None
        else:
            reason,new = candidate(old,obs[key],raw,scale,gray,xyz,valid,K,raster,report,alt,native)
        if new is not None:
            # Check against previously accepted updates AND all unchanged peers.
            overlap = compare_overlap(new,[r for k,r in peers.items() if k!=key])
            if overlap[0]>.025:
                reason,new = 'neighbor_conflict',None
            elif alt is not None:
                alt['overlap'] = overlap
        report.update(decision='retained' if new is None else 'applied',
                      reason=reason or 'accepted')
        if audits is not None:
            target = audits[key]
            if new is not None:
                target.update(alt)
            elif alt:
                target.update({k:alt[k] for k in ('contour_points','contour_holdout') if k in alt})
            target['registration_fit'] = report
        peers[key] = dict(old if new is None else new,registration_fit=report)
    return [peers.get(row['instance_id'],row) for row in rows]


def check_results(rows,reg,masks,gray,xyz,valid,K,audits=None):
    original = depth.check_results(rows,reg,audits)
    return improve(original,reg,masks,gray,xyz,valid,K,audits)


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=None,refine=check_results)
