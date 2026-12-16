"""V47: reject incomplete board observations before publishing any instance.

Use the whole fitted face on the verified native PLY grid. Never derive the
denominator from SAM pixels, the surviving point set, or the rendered preview.
"""
from pathlib import Path

import cv2
import numpy as np

from fit37 import fail
from metric37 import raw_map
from woodbox.mask_recovery import MIN_PAIR_FILL, run_with_checks

VERSION = 47
# Initial engineering limits for a *single* face. Fractions are dimensionless.
LIMITS = dict(largest_hole_fraction=.02, missing_fraction=.05, max_edge_run_fraction=.20)
STATIONS = 65
INSETS_MM = (6., 10., 14.)


def _edge_loss(row, invalid, origin, scale):
    """Sample uniform physical distances in the board plane in perimeter order."""
    w, l = row['model_width_length_mm']
    corners = np.float32([[0,0],[w,0],[w,l],[0,l]])
    to_working = cv2.getPerspectiveTransform(corners, np.float32(row['body_corners']))
    delta = np.roll(corners,-1,axis=0) - corners
    inward = np.roll(delta,-1,axis=0)
    inward /= np.linalg.norm(inward,axis=1,keepdims=True)
    t = (np.arange(STATIONS)+.5)/STATIONS
    sides = corners[:,None,:] + t[None,:,None]*delta[:,None,:]
    probes = sides[:,:,None,:] + inward[:,None,None,:]*np.array(INSETS_MM)[None,None,:,None]
    xy = cv2.perspectiveTransform(probes.reshape(-1,1,2),to_working).reshape(probes.shape)
    px = np.rint((xy+.5)/scale-.5).astype(int)-origin
    u,v = np.moveaxis(px,-1,0)
    obs = invalid[v,u].sum(-1) >= 2
    runs, starts = [], []
    for line in obs:
        transitions = np.flatnonzero(np.diff(np.r_[False,line,False]))
        if not transitions.size:
            runs.append(0)
            starts.append(0)
            continue
        lengths = transitions[1::2]-transitions[::2]
        k = int(np.argmax(lengths))
        runs.append(int(lengths[k]))
        starts.append(int(transitions[2*k]))
    i = int(np.argmax(runs))
    start = starts[i]
    segment = None
    if runs[i]:
        ts = np.array([start, start+runs[i]],float)/STATIONS
        pts = corners[i]+ts[:,None]*delta[i]
        segment = cv2.perspectiveTransform(pts[None],to_working)[0].tolist()
    return dict(edge_stations=STATIONS, edge_runs=runs, max_edge_index=i,
                max_run_start=start, max_edge_run_fraction=runs[i]/STATIONS), segment


def measure(row, xyz, scale, audit=None):
    """XYZ must be the unfilled organized cloud. Out-of-frame area is unknown."""
    scale = np.asarray(scale,float)
    quad = np.asarray(row['body_corners'],float)
    native = np.rint((quad+.5)/scale-.5).astype(np.int32)
    x,y,w,h = cv2.boundingRect(native)
    H,W = xyz.shape[:2]
    if not cv2.isContourConvex(native) or w>2*W or h>2*H:
        raise ValueError('Invalid board projection')
    face = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(face,native-(x,y),1)
    invalid = np.ones((h,w),bool)
    x0,y0,x1,y1 = max(x,0),max(y,0),min(x+w,W),min(y+h,H)
    if x0<x1 and y0<y1:
        points = xyz[y0:y1,x0:x1]
        invalid[y0-y:y1-y,x0-x:x1-x] = ~np.isfinite(points).all(2) | (points[...,2]<=0)
    missing = face & invalid
    total = cv2.countNonZero(face)
    count = cv2.countNonZero(missing)
    largest = 0
    if count:
        stats = cv2.connectedComponentsWithStats(missing,connectivity=8)[2]
        largest = int(stats[1:,cv2.CC_STAT_AREA].max())
    edges, segment = _edge_loss(row,invalid,(x,y),scale)
    data = dict(face_pixels=total, missing_pixels=count, largest_hole_pixels=largest,
                missing_fraction=count/total, largest_hole_fraction=largest/total,
                limits=LIMITS.copy(), **edges)
    data['reason'] = next((k for k,limit in LIMITS.items() if data[k]>=limit),None)
    if audit is not None:
        audit.update(depth_quad=quad.tolist(), depth_run=segment, depth_check=data)
    return data


def screen(rows, xyz, scale, audits=None):
    """Only withhold existing outputs. Never promote an earlier rejection."""
    output = []
    for row in rows:
        if not row['valid_pose_6d']:
            output.append(row)
            continue
        audit = None if audits is None else audits.setdefault(row['instance_id'],{})
        evidence = measure(row,xyz,scale,audit)
        if evidence['reason']:
            # Start with a clean failure so CSV, cloud exports and the UI cannot
            # reuse any previously computed pose, references or instance colour.
            row = fail(row,'incomplete_depth_coverage')
        output.append(dict(row,depth_check=evidence))
    return output


def check_results(rows, registration, audits=None):
    if (registration.get('status')!='sampled_alignment_passed' or
            registration.get('input_unit')!='m' or registration.get('algorithm_unit')!='mm'):
        raise ValueError('Depth completeness needs verified registered XYZ')
    scale = registration['source_to_working_scale']
    shape = registration['source_shape']
    if not np.allclose(scale,np.divide(registration['working_shape'],shape)[::-1]):
        raise ValueError('Unexpected working grid')
    xyz = raw_map(Path(registration['source_ply']),shape)['xyz']
    return screen(rows,xyz,scale,audits)


def run(job, *, save_views=False, min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job, save_views=save_views, min_pair_fill=min_pair_fill,
                           version=VERSION, check=check_results)
