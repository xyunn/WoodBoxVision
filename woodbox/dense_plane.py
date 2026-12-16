"""V57: estimate the board plane with spatially distributed rim and interior evidence.

This module changes the plane estimator only. Sections, the joint XYZ/RGB solve,
and the checks on actual material, missing data and reference support use V56.
"""
from functools import partial
import cv2
import numpy as np

from woodbox import section_rim as section
from woodbox.mask_recovery import MIN_PAIR_FILL, run_with_checks

VERSION = 57
HYPOTHESES = 96
VOTE_LIMIT = 2048
VOTE_MM = 3.0
CORE_DIVISIONS = 108
BAND_FRACTION = .22
EDGE_WEIGHT = .5
REFINE_MM = (4.,5.)


def subset(n, limit):
    """Even indices in raster order, including both ends when possible."""
    if n <= limit:
        return np.arange(n)
    return np.linspace(0, n-1, limit, dtype=int)


def sample(mask, xyz, valid, audit):
    x,y,w,h = cv2.boundingRect(mask)
    audit['bbox'] = [x,y,w,h]
    if min(w,h)<42:
        return None
    roi = np.s_[y:y+h,x:x+w]
    # Reproduce the physical region formerly omitted by the two coarse
    # erosion strides. Keep the immediate silhouette out of the plane fit.
    band = 2*max(1,round(min(w,h)/65))
    guard = max(1,round(band/5))
    step = max(1,round(min(w,h)/CORE_DIVISIONS))
    pitch = max(1,step//2)
    m = (mask[roi]>0).astype('uint8')
    v = valid[roi] & np.isfinite(xyz[roi]).all(2) & (xyz[roi][...,2]>0)
    def inset(n):
        return cv2.erode(m,np.ones((2*n+1,2*n+1),'u1'),
                         borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    inner = inset(band)
    belt = inset(guard)&~inner
    def positions(region,spacing):
        ys,xs = np.nonzero((region&v)[::spacing,::spacing])
        return np.stack((xs*spacing+x,ys*spacing+y),axis=1)
    core = positions(inner,step)
    boundary = positions(belt,pitch)
    limit = int(len(core)*BAND_FRACTION)
    boundary = boundary[subset(len(boundary),limit)]
    uv = np.concatenate((core,boundary))
    audit.update(stride=step,interior=int(inner[::step,::step].sum()+len(boundary)),
                 sample_points=len(uv),samples=core[subset(len(core),300)].tolist(),
                 edge_samples=boundary[subset(len(boundary),140)].tolist(),
                 edge_sample_count=len(boundary),edge_inlier_count=0,edge_stride=pitch,
                 core_sample_count=len(core),edge_band_px=band,edge_guard_px=guard)
    if len(uv)<120:
        return None
    return xyz[uv[:,1],uv[:,0]].astype(float),len(core)


def estimate(points,n_core,audit):
    """Vote with a stratified subset, then refine on the full measured lattice."""
    rng = np.random.default_rng(35)
    # Hypothesis triples come from the interior only. Rim points can validate
    # a plane but a narrow strip cannot generate it on its own.
    triples = points[rng.integers(n_core,size=(HYPOTHESES,3))]
    normals = np.cross(triples[:,1]-triples[:,0],triples[:,2]-triples[:,0])
    lengths = np.linalg.norm(normals,axis=1)
    good = lengths>1.
    n_vote = min(len(points),VOTE_LIMIT)
    # Allocate votes proportional to each stratum, avoiding regular aliasing.
    groups = np.linspace(0,len(points),n_vote+1,dtype=int)
    voters = points[rng.integers(groups[:-1],groups[1:])]
    audit.update(rounds=[],hypotheses=int(good.sum()),hypothesis_count=HYPOTHESES,
                 plane_sample=n_vote,plane_votes_mm=VOTE_MM,edge_weight=EDGE_WEIGHT)
    if not good.any():
        return None
    normals = normals[good]/lengths[good,None]
    offsets = -np.einsum('ij,ij->i',triples[good,0],normals)
    votes = np.count_nonzero(abs(voters@normals.T+offsets)<=VOTE_MM,axis=0)
    best = votes.argmax()
    n,d = normals[best],offsets[best]
    audit['votes'] = int(votes[best])
    # The second pass admits a wider shoulder of the plate. Edge samples
    # have half weight in both passes because depth is less stable there.
    for iteration,gate in enumerate(REFINE_MM):
        residual = abs(points@n+d)
        if iteration:
            near = residual[:n_core]
            clean = near[near<=REFINE_MM[0]]
            if len(clean):
                audit['core_noise_mm'] = float(1.4826*np.median(clean))
            audit['plane_gate_mm'] = gate
        take = residual<=gate
        count = int(take.sum())
        audit['rounds'].append([gate,count])
        audit['edge_inlier_count'] = int(take[n_core:].sum())
        if count<max(60,.48*len(points)):
            return None
        inliers = points[take]
        wt = np.where(np.flatnonzero(take)<n_core,1.,EDGE_WEIGHT)
        center = wt@inliers/wt.sum()
        centered = inliers-center
        values,axes = np.linalg.eigh((centered.T*wt)@centered)
        if values[1]<=1.:
            return None
        n = axes[:,0]
        if n@center>0:
            n = -n
        d = -float(n@center)
    noise = float(1.4826*np.median(abs(inliers@n+d)))
    audit.update(normal=n.tolist(),offset=d,noise=noise)
    return n,d,noise


def fit_plane(mask,xyz,valid,audit):
    result = sample(mask,xyz,valid,audit)
    if result is None:
        return None
    pts,n_core = result
    fit = estimate(pts,n_core,audit)
    if fit is None:
        return None
    n,d,noise = fit
    # Keep the original V56 envelope for the material cross-sections. No
    # interpolation, synthetic corners or forced dimensions are introduced.
    x,y,w,h = audit['bbox']
    stride = max(1,min(w,h)//280)
    roi = np.s_[y:y+h:stride,x:x+w:stride]
    raw = xyz[roi][valid[roi] & (mask[roi]>0)].astype(float)
    cutoff = max(7.,3.*noise)
    live = raw[(raw[:,2]>0)&(abs(raw@n+d)<=cutoff)]
    audit.update(plane_material_count=len(live),material_gate_mm=cutoff)
    if len(live)<120:
        return None
    c = live.mean(0)
    c -= n*(c@n+d)
    return c,n,noise,live


def candidate(o,gray,xyz,valid,K,audit=None,*,screen=None,native=None,plane_fit=fit_plane):
    matcher = partial(section.sections,plane_fit=plane_fit)
    return section.candidate(o,gray,xyz,valid,K,audit,screen=screen,native=native,matcher=matcher)


def localize(obs,gray,xyz,valid,K,audits=None,*,native=None,plane_fit=fit_plane):
    return section.faces.resolve(obs,gray,xyz,valid,K,audits,
             candidate=partial(candidate,native=native,plane_fit=plane_fit),
             postcheck=section.faces.review_projections)


def frame_locator(reg):
    return partial(localize,native=section.native_rim.native_input(reg))


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=section.faces.check_results,
                           locator_factory=frame_locator)
