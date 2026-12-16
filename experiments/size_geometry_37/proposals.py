"""Fast per-frame SAM crate selection. Metric checks belong to the face fitter."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _Body:
    rank: int
    bounds: tuple
    mask: np.ndarray
    confidence: float
    area: int
    quality: float


def _bodies(raw, pixels, trace=None, *, min_pair_fill=.79, pair_checks=None):
    # Keep small, distant boxes and partial outlines when SAM is confident.
    # Lower-scoring masks must have a plausible contiguous panel of their own.
    minimum = max(160, .004 * pixels)
    for rank, (bounds, score, _, mask, _) in enumerate(raw, 1):
        def reject(reason, **values):
            if trace is not None:
                trace[rank] = dict(reason=reason, **values)
        x, y, r, b = bounds
        if (r-x)*(b-y) < minimum:
            reject('small_bounds', area=int((r-x)*(b-y)), minimum=minimum)
            continue
        local = mask[y:b, x:r].view(np.uint8)
        area = cv2.countNonZero(local)
        if area < minimum or area > .8*pixels:
            reject('mask_area', fraction=area/pixels, area=area, minimum=minimum, maximum=.8*pixels)
            continue
        contours = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        contour = max(contours, key=cv2.contourArea)
        outer = cv2.contourArea(contour)
        if outer < .68*area:
            # A packing strap can leave two disjoint halves. Assess their joint
            # rectangle, while preserving the measured gap for the face fitter.
            if score < .65 or len(contours) < 2:
                reject('fragmented', largest=float(outer/area), components=len(contours))
                continue
            largest = outer / area
            pair = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
            outer = sum(map(cv2.contourArea, pair))
            if outer < .93*area:
                reject('scattered', largest=largest, largest_two=float(outer/area))
                continue
            contour = cv2.convexHull(np.vstack(pair))
            rect = cv2.minAreaRect(contour)
            short, long = sorted(rect[1])
            if pair_checks is not None:
                pair_checks[rank] = dict(largest=largest, largest_two=outer/area,
                    area=area, rect_area=short*long, fill=area/(short*long),
                    threshold=min_pair_fill, rect=(cv2.boxPoints(rect) + [x, y]).tolist())
            if area < min_pair_fill*short*long:
                reject('loose_parts', largest=largest, largest_two=outer/area,
                       area=area, rect_area=short*long, fill=area/(short*long),
                       rect=(cv2.boxPoints(rect) + [x, y]).tolist())
                continue
        else:
            short, long = sorted(cv2.minAreaRect(contour)[1])
        if short < 8 or short < .34*long:
            reject('elongated', short=float(short), long=float(long))
            continue
        fill = outer / (short*long)
        if fill < .45:
            reject('low_fill', fill=fill)
            continue
        if score < .65 and (area < .017*pixels or fill < .66):
            reject('weak_mask', fill=fill, fraction=area/pixels)
            continue
        if score < .75 and fill < .60:
            reject('weak_fill', fill=fill)
            continue
        quality = .55*score + .35*fill + .10*min(1., short/long/.7)
        yield _Body(rank, bounds, mask, float(score), area, quality)


def _overlaps(bodies):
    """Sweep x extents and count only intersecting crops, including containment."""
    neighbors = [{} for _ in bodies]
    active = []
    for i in sorted(range(len(bodies)), key=lambda k: bodies[k].bounds[0]):
        a = bodies[i]
        x, y, r, b = a.bounds
        active = [j for j in active if bodies[j].bounds[2] > x]
        for j in active:
            other = bodies[j]
            _, top, right, bottom = other.bounds
            lo, hi, end = max(y, top), min(b, bottom), min(r, right)
            if lo >= hi:
                continue
            n = np.count_nonzero(a.mask[lo:hi, x:end] & other.mask[lo:hi, x:end])
            if n:
                neighbors[i][j] = neighbors[j][i] = n
        active.append(i)
    return neighbors


def _unions(bodies, neighbors, trace=None):
    merged = set()
    for i in sorted(range(len(bodies)), key=lambda k: bodies[k].area):
        parent = bodies[i]
        children = [j for j, n in neighbors[i].items()
                    if j not in merged and bodies[j].area <= .80*parent.area
                    and bodies[j].confidence >= .50*parent.confidence
                    and n >= .88*bodies[j].area]
        if len(children) < 2:
            continue
        # Larger children first. Count shared pixels conservatively so that
        # duplicate hypotheses for one child cannot manufacture a split.
        chosen = []
        covered = 0
        for j in sorted(children, key=lambda k: -bodies[k].area):
            shared = sum(neighbors[j].get(k, 0) for k in chosen)
            if shared <= .15*bodies[j].area:
                covered += neighbors[i][j] - shared
                chosen.append(j)
        if len(chosen) >= 2 and covered >= .65*parent.area:
            merged.add(i)
            if trace is not None:
                trace[parent.rank] = dict(reason='merged', children=[bodies[k].rank for k in chosen],
                                          coverage=float(covered/parent.area))
    return merged


def select(raw, rails, gray, xyz, valid, trace=None, *, min_pair_fill=.79, pair_checks=None):
    """Return independent 0/1 masks in detector order, preserving original IDs.

    Rail and depth evidence are reserved for downstream geometry. Missing or
    sparse measurements must not suppress an observable RGB instance.
    """
    if not 0 <= min_pair_fill <= 1:
        raise ValueError("min_pair_fill must be in [0, 1]")
    bodies = list(_bodies(raw, gray.size, trace, min_pair_fill=min_pair_fill, pair_checks=pair_checks))
    neighbors = _overlaps(bodies)
    merged = _unions(bodies, neighbors, trace)
    # Prefer the complete silhouette over similarly supported nested fragments.
    def priority(i):
        a = bodies[i]
        return a.quality * a.area**.18

    selected = set()
    for i in sorted(range(len(bodies)), key=priority, reverse=True):
        if i in merged:
            continue
        conflict = next((j for j, n in neighbors[i].items()
                         if j in selected and n > .30*min(bodies[i].area, bodies[j].area)), None)
        if conflict is not None:
            if trace is not None:
                trace[bodies[i].rank] = dict(reason='overlap', winner=bodies[conflict].rank,
                    overlap=float(neighbors[i][conflict]/min(bodies[i].area, bodies[conflict].area)),
                    priority=priority(i), winner_priority=priority(conflict))
            continue
        selected.add(i)
    return [dict(instance_id=f'box_{a.rank:02d}', mask=a.mask.view(np.uint8),
                 confidence=a.confidence)
            for i, a in enumerate(bodies) if i in selected]
