"""V38: measured board edges in packed scenes. Scene labels never enter the fitter."""
import numpy as np
import cv2

from fit37 import WIDTH, LENGTH, fit_seed, fail, resolve
from probe import estimate, project
from screen37 import blocked


def material_edges(peak, support, material, valid, height, exit_mask, inside, optical):
    """Sample in millimetres on both sides. Invalid depths never imply a step."""
    def shift(a, i):
        return np.roll(a, -i, axis=1)

    def fraction(a, offsets):
        return np.mean([shift(a, i) for i in offsets], axis=0)

    inner = fraction(material, (-2, -4, -6, -8, -10))
    exterior = (2, 4, 6, 8)
    nearer = fraction(valid & (height > 11), exterior)
    farther = fraction(valid & (height < -11), exterior)
    step = np.maximum(nearer, farther)
    # A raised strip inside the mask cannot establish an adjacent panel.
    neighboring = ((nearer >= .75) & (exit_mask > 0) & (inside >= .6)
                   & (inner >= .6) & shift(material, -3) & shift(valid, 3)
                   & (shift(height, 3) - shift(height, -3) > 9))
    contrast = (exit_mask > 0) | (optical > .19)
    transition = (inner >= .6) & (step >= .75) & contrast
    # Prefer an observed end of the continuous board to a strong line beyond it.
    score = peak * (.45 + .55 * inner) + .16 * transition + .12 * neighboring
    # The last eight columns lack a complete 16 mm outer band.
    score[:, -8:] = 0
    return score, support | neighboring


def board_seed(mask, xyz, valid, seed):
    """Trim isolated projections in the fitted plane, including neighboring walls."""
    center, basis, _, noise, _ = seed
    x, y, w, h = cv2.boundingRect(mask)
    stride = max(1, min(w, h) // 90)
    roi = np.s_[y:y+h:stride, x:x+w:stride]
    points = xyz[roi][valid[roi] & (mask[roi] > 0)]
    local = (points - center) @ basis
    xy = local[np.abs(local[:, 2]) < 10, :2]
    if len(xy) < 120:
        return None
    # Minimise the area of the central 99% footprint. The sampled 90° range
    # covers all unordered orthogonal axis pairs; the next pass refines by 0.5°.
    angles = np.deg2rad(np.arange(-45, 45, 3))
    u = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    frames = np.stack((u, np.stack((-u[:, 1], u[:, 0]), axis=1)), axis=2)
    uv = xy[::max(1, len(xy)//1600)] @ frames
    lo, hi = np.quantile(uv, [.005, .995], axis=1)
    spans = hi - lo
    best = np.argmin(spans.prod(axis=1))
    span = spans[best]
    # Material coverage must independently constrain both axes.
    if np.any(np.sort(span) < .81 * np.array([WIDTH, LENGTH])):
        return None
    rotation = frames[best]
    center = center + basis[:, :2] @ rotation @ ((hi[best] + lo[best]) / 2)
    width = basis[:, :2] @ rotation[:, span.argmin()]
    if width[np.argmax(abs(width))] < 0:
        width = -width
    normal = basis[:, 2]
    refined = np.stack((width, np.cross(normal, width), normal), axis=1)
    return center, refined, np.sort(span), noise, np.sort(span)


def eligible(row):
    if row['valid_grasp_reference']:
        return False
    return row['failure_reason'] in {
        'insufficient_four_edges', 'mask_size_or_truncation', 'width_or_orientation_uncertain',
        'width_unconfirmed', 'length_unconfirmed', 'edge_backing_unconfirmed',
    }


def consistent(old, new, measurements, checks=None):
    def reject(name, value, op, threshold, unit):
        if checks is not None:
            checks.append(dict(name=name, value=float(value), op=op, threshold=threshold, unit=unit))
        return False

    if not new['valid_pose_6d']:
        return False
    support = np.asarray(new['edge_support'])
    strong = np.count_nonzero(support >= .60)
    if strong < 3:
        return reject('支撑率达到 60% 的边', strong, '≥', 3, '条')
    if support.mean() < .72:
        return reject('四边平均支撑率', support.mean(), '≥', .72, '%')
    if not new['size_consistent']:
        if support.min() < .5:
            return reject('尺寸待复核时最弱边支撑率', support.min(), '≥', .5, '%')
        if measurements['mixed'] > .02:
            return reject('尺寸待复核时异常深度占比', measurements['mixed'], '≤', .02, '%')
    if measurements['owned'] < .90:
        return reject('复查掩膜归属率', measurements['owned'], '≥', .90, '%')
    if measurements['material'] < .75:
        return reject('复查板面覆盖率', measurements['material'], '≥', .75, '%')
    if not old['valid_pose_6d']:
        return True
    # A re-fit can confirm a reference, never flip a previously measured axis.
    if not new['valid_grasp_reference']:
        return False
    a, b = (np.asarray(row['body_corners_3d_mm']) for row in (old, new))
    parallel = abs(np.dot(np.array(old['rotation_matrix'])[:, 0],
                          np.array(new['rotation_matrix'])[:, 0]))
    if parallel <= np.cos(np.deg2rad(8)):
        return reject('两次拟合方向差', np.rad2deg(np.arccos(parallel)), '<', 8, '°')
    distance = np.linalg.norm(a.mean(0)-b.mean(0))
    if distance > 20:
        return reject('两次拟合中心位移', distance, '≤', 20, 'mm')
    return True


def decision_snapshot(row, evidence):
    # Retain scalar measurements for the discarded fit, not a second image or grid.
    keys = ('seed_size', 'seed_limits_mm', 'span_limits_mm', 'min_spread_mm', 'spread', 'noise', 'facing', 'dims', 'quad', 'joint_score',
            'owned', 'on', 'material', 'sections', 'mixed', 'occlusion')
    values = {k: evidence[k] for k in keys if k in evidence}
    if 'scan' in evidence:
        values['scan'] = [{k: edge[k] for k in ('support','sectors','admissible')}
                          for edge in evidence['scan']]
    refs = {k: row[k] for k in ('edge_support', 'measured_width_length_mm') if k in row}
    for k in ('observed_width_edge_centers','nominal_end_probes'):
        if k in row:
            refs[k] = [dict(backing=p['backing']) for p in row[k]]
    return dict(reason=row['failure_reason'], measurements=values, geometry=refs)


def fit_candidate(o, gray, xyz, valid, K, audit=None, *, screen=None, fitter=fit_seed):
    mask = o['mask']
    plane = estimate(mask, xyz, valid, K, audit)
    if plane is None:
        return fail(o, 'insufficient_plane')
    first = fitter(o, gray, xyz, valid, K, plane, audit)
    if not eligible(first):
        return first
    seed = board_seed(mask, xyz, valid, plane)
    if seed is None:
        return first
    evidence = {}
    other = fitter(o, gray, xyz, valid, K, seed, evidence, adjust=material_edges)
    checks = [] if audit is not None else None
    if first.get('size_fit') and other.get('size_fit'):
        # A near-square outline can let both starting frames pass with
        # opposite interpretations of the width. Avoid silently choosing one.
        a, b = (np.asarray(x['rotation_matrix'])[:, 0] for x in (first, other))
        angle = float(np.rad2deg(np.arccos(np.clip(abs(a @ b), 0., 1.))))
        x, y = (np.mean(x['body_corners_3d_mm'], axis=0) for x in (first, other))
        distance = float(np.linalg.norm(x-y))
        if angle >= 8. or distance > 20.:
            detail = dict(axis_deg=angle, center_mm=distance)
            if audit is not None:
                audit['fit_disagreement'] = dict(detail, alternate_quad=other['body_corners'])
            return dict(fail(o, 'inconsistent_board_fits'), fit_disagreement=detail)
    use = consistent(first, other, evidence, checks)
    if use and (screen or blocked)(other, xyz, valid, evidence):
        use = False
        if checks is not None:
            checks.append(dict(name='复查最大遮挡占比', value=evidence['occlusion'],
                               op='≤', threshold=.012, unit='%'))
    if use and not first['valid_pose_6d']:
        # A protrusion can touch the image border even with the full board visible.
        # Require the recovered face itself plus a measurable rim inside the image.
        q = np.asarray(other['body_corners'])
        h, w = mask.shape
        use = bool(np.all(q >= 3) and np.all(q < [w-3, h-3]))
        if not use and checks is not None:
            checks.append(dict(name='在图像内留足 3 px 的角点',
                               value=int(np.all((q >= 3) & (q < [w-3,h-3]), axis=1).sum()),
                               op='≥', threshold=4, unit='个'))
        if use and min(other['edge_support']) < .5:
            # A weak edge near the frame boundary needs its entire exterior
            # sampling band in view. A cropped edge cannot supply that evidence.
            corners = np.array(other['body_corners_3d_mm'])
            directions = np.array(other['rotation_matrix'])[:, :2]
            for i, support in enumerate(other['edge_support']):
                if support < .5:
                    outward = directions[:, (i + 1) % 2] * (-1 if i in (0, 3) else 1)
                    rim = project(corners[[i, (i+1) % 4]] + 16 * outward, K)
                    if np.any(rim < 1) or np.any(rim >= [w-1, h-1]):
                        use = False
                        if checks is not None:
                            checks.append(dict(name=f'第 {i+1} 边外侧 16 mm 采样带可见端点',
                                               value=int(np.all((rim>=1)&(rim<[w-1,h-1]),axis=1).sum()),
                                               op='≥', threshold=2, unit='个'))
    if audit is not None:
        discarded = decision_snapshot(first, audit) if use else decision_snapshot(other, evidence)
        if use:
            audit.update(evidence)
        audit['rescan'] = dict(accepted=bool(use), initial_reason=first['failure_reason'],
                               alternate_reason=other['failure_reason'], checks=checks, discarded=discarded)
    if use:
        other['geometry_source'] = 'material_rescan'
        other['initial_reason'] = first['failure_reason']
        return other
    return first


def finish(rows, xyz, valid, audits=None):
    # A foreground obstruction must not suppress a neighboring valid face.
    for i, row in enumerate(rows):
        evidence = audits[row['instance_id']] if audits is not None else None
        if row['valid_pose_6d'] and blocked(row, xyz, valid, evidence):
            rows[i] = fail(row, 'foreground_occlusion')
    return resolve(rows, audits=audits)


def localize(obs, gray, xyz, valid, K):
    rows = [fit_candidate(o, gray, xyz, valid, K) for o in obs]
    return finish(rows, xyz, valid)


def run(job, *, save_views=False):
    from run37 import run as run_frame
    from paired_input import load_frame
    cam, path, dst = job
    prepared = load_frame(path, cam)
    status = run_frame(job, localize=localize, version=38, prepared=prepared)
    if save_views:
        from export37 import export
        status['points'] = export(dst / 'frames' / cam / path.stem, prepared=prepared)
    return status
