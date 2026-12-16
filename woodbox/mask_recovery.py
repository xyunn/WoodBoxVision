"""V45. Revisit containment decisions that disagree with measured board geometry.

Never cut a localized face or use subtraction to bypass a foreground rejection.
A contour on the difference mask does not count as independent edge evidence.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np

from paired_input import load_frame
from probe import fit_projection
from proposals import select
from woodbox.boundary_fit import localize, profiles, BAND, MIN_PAIR_FILL
from woodbox.edge_occlusion import frame, compare_overlap
from woodbox.geometry_guard import MATERIAL_LIMITS, SEED_LIMITS
from woodbox.mask_archive import load_raw, save_raw, write_pack

VERSION=45
CONTAINMENT=.88
MIN_FRACTION=.12
MAX_FRACTION=.75
MIN_MATERIAL=.85
MIN_OWNED=.90
MIN_INDEPENDENT=.45
MAX_OVERLAP=.025
SIZE_FAILURE='mask_size_or_truncation'


def ident(rank):
    return f'box_{rank:02d}'


def outline(mask):
    contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    return [cv2.approxPolyDP(c,1.15,True).reshape(-1,2).tolist()
            for c in contours if cv2.contourArea(c)>=3]


def oversized(audit):
    return any(s>=hi for s,(_,hi) in zip(audit.get('seed_size',[]),SEED_LIMITS)) or any(
        s>=hi for s,(_,hi) in zip(sorted(audit.get('spread',[])),MATERIAL_LIMITS))


def difference(parent,child):
    """Morphological opening at the observed scale, with no fill or extension."""
    x,y,w,h=cv2.boundingRect(parent)
    radius=int(np.clip(round(.005*min(w,h)),1,4))
    k=radius*2+1
    patch=np.s_[y:y+h,x:x+w]
    residual=parent[patch]&~child[patch]
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    opened=cv2.morphologyEx(residual,cv2.MORPH_OPEN,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    count,labels,stats,_=cv2.connectedComponentsWithStats(opened)
    if count<=1:
        return None
    idx=1+stats[1:,cv2.CC_STAT_AREA].argmax()
    area=int(stats[idx,cv2.CC_STAT_AREA])
    if area<.60*cv2.countNonZero(residual) or area<max(160,.004*parent.size):
        return None
    out=np.zeros_like(parent)
    out[patch]=(labels==idx)
    return out


def nested(parent,raw,decisions):
    """Use only suppressed observations as cutters. No filename or score ordering prior."""
    x,y,w,h=cv2.boundingRect(parent)
    area=cv2.countNonZero(parent)
    for rank in sorted(decisions):
        bounds,_,_,mask,_=raw[rank-1]
        a,b,c,d=bounds
        xs,ys=max(a,x),max(b,y)
        xe,ye=min(c,x+w),min(d,y+h)
        if (xe<=xs or ye<=ys or (xe-xs)*(ye-ys)<area*MIN_FRACTION):
            continue
        q=mask.view('u1')
        crop=np.s_[ys:ye,xs:xe]
        shared=cv2.countNonZero(q[crop]&parent[crop])
        if not MIN_FRACTION*area<=shared<=MAX_FRACTION*area:
            continue
        if shared>=CONTAINMENT*cv2.countNonZero(q[b:d,a:c]):
            yield rank,q


def independent_support(row,mask,gray,xyz,valid,K):
    """Measure transitions again, with no vote for leaving the new mask."""
    _,g,z,known,_,live=profiles(*frame(row),gray,xyz,valid,K,mask)
    # A bright/dark transition or a measured height step can confirm a cut.
    cols=BAND+np.arange(-3,4)
    rgb=(live[...,cols-2]&live[...,cols+2]&
         (np.abs(g[...,cols-2]-g[...,cols+2])>=14))
    near=known[...,cols-5]&(z[...,cols-5]>=-12)&(z[...,cols-5]<=38)
    far=known[...,cols+5]&(np.abs(z[...,cols+5])>10)
    step=near&far&(np.abs(z[...,cols-5]-z[...,cols+5])>=9)
    return (near&(rgb|step)).any(axis=2).mean(axis=1)


@dataclass
class Hypothesis:
    parent: int
    children: list
    method: str
    mask: np.ndarray
    source: int
    row: dict
    audit: dict
    evidence: np.ndarray
    log: dict

    @property
    def rank(self):
        return (min(self.row['edge_support']),min(self.evidence),
                self.audit['material'],self.row['score'])


def infer(raw,gray,xyz,valid,K,audits=None,*,min_pair_fill=MIN_PAIR_FILL,log=None,locator=None,rgb_edges=True):
    decisions={}
    obs=select(raw,None,gray,None,None,trace=decisions,min_pair_fill=min_pair_fill)
    baseline={o['instance_id']:{} for o in obs}
    # Mask selection still requires the image grid. Disable optical evidence
    # for both normal localization and every split/ownership retry.
    args=(gray if rgb_edges else None),xyz,valid,K
    locate=localize if locator is None else locator
    rows=locate(obs,*args,audits=baseline)
    records={int(r['instance_id'][4:]):r for r in rows}
    masks={int(o['instance_id'][4:]):o for o in obs}
    locked=[r for r in rows if r['valid_pose_6d']]
    attempts=[] if log is None else log
    proposals=[]
    eligible={}
    # A candidate must independently pass all of V44 including its reference
    # checks. It cannot validate itself by acting as its own trusted neighbor.
    def test(parent,children,method,mask,source):
        trial=dict(parent=ident(parent),children=list(map(ident,children)),method=method)
        attempts.append(trial)
        if mask is None:
            trial['reason']='no_dominant_remainder'
            return
        o=dict(instance_id=ident(source),confidence=raw[source-1][1],mask=mask)
        a={}
        row,=locate([o],*args,audits={o['instance_id']:a})
        if not row['valid_grasp_reference']:
            trial['reason']=row['failure_reason']
            return
        if a['owned']<MIN_OWNED or a['material']<MIN_MATERIAL:
            trial['reason']='insufficient_recovered_material'
            return
        evidence=independent_support(row,mask,*args)
        trial['independent_support']=evidence.tolist()
        if evidence.min()<MIN_INDEPENDENT:
            trial['reason']='unverified_cut'
            return
        proposals.append(Hypothesis(parent,children,method,mask,source,row,a,evidence,trial))

    for key,r in records.items():
        if r['failure_reason']!=SIZE_FAILURE or not oversized(baseline[ident(key)]):
            continue
        parent=masks[key]['mask']
        parts=list(nested(parent,raw,decisions))
        eligible[key]=parts
        for rank,part in parts:
            test(key,[rank],'difference',difference(parent,part),key)
            if decisions[rank]['reason']=='overlap' and decisions[rank]['winner']==key:
                test(key,[rank],'child_recheck',part,rank)
    # The inverse failure: two non-box fragments were used to delete their
    # parent. Reconsider only if every such child independently failed size.
    for key,d in decisions.items():
        if d['reason']=='merged' and all(records.get(j,{}).get('failure_reason')==SIZE_FAILURE
                                          for j in d['children']):
            test(key,d['children'],'parent_recheck',raw[key-1][3].view('u1'),key)

    used=set()
    for hyp in sorted(proposals,key=lambda p:p.rank,reverse=True):
        ratio,peer=compare_overlap(hyp.row,locked)
        if ratio>MAX_OVERLAP:
            hyp.log.update(reason='overlapping_faces',overlap=float(ratio),peer=peer)
            continue
        key=hyp.source
        if key in used and hyp.method=='difference':
            # Multiple disjoint faces of a single parent may have survived.
            # The second needs its own independently observed SAM identity.
            matches=[]
            for j,part in eligible[key]:
                if j in used or j in hyp.children:
                    continue
                n=cv2.countNonZero(hyp.mask&part)
                if n>=CONTAINMENT*cv2.countNonZero(part) and n>=.40*cv2.countNonZero(hyp.mask):
                    matches.append((n,j))
            if matches:key=max(matches)[1]
        if key in used:
            hyp.log['reason']='no_distinct_sam_id'
            continue
        parent=hyp.parent
        reason=(records[parent]['failure_reason'] if parent in records and parent not in used
                else SIZE_FAILURE if parent in eligible else decisions[parent]['reason'])
        x,y,w,h=cv2.boundingRect(hyp.mask)
        rec=dict(accepted=True,original_reason=reason,method=hyp.method,
                 parent=ident(parent),children=list(map(ident,hyp.children)),
                 before_pixels=cv2.countNonZero(raw[parent-1][3].view('u1')),
                 after_pixels=cv2.countNonZero(hyp.mask),paths=outline(hyp.mask),
                 bounds=[x,y,x+w,y+h],independent_support=hyp.evidence.tolist(),
                 overlap=float(ratio),reason=None)
        hyp.row.update(instance_id=ident(key),confidence=raw[key-1][1],
                       recovery=rec,geometry_source='mask_recovery',initial_reason=reason)
        hyp.audit['overlap']=(float(ratio),peer)
        hyp.log.update(reason=None,output=ident(key))
        records[key]=hyp.row
        masks[key]=dict(mask=hyp.mask,confidence=raw[key-1][1],instance_id=ident(key))
        baseline[ident(key)]=hyp.audit
        locked.append(hyp.row)
        used.add(key)

    if audits is not None:
        for k,a in baseline.items():
            audits.setdefault(k,{}).update(a)
    keys=sorted(records)
    return [masks[i] for i in keys],[records[i] for i in keys]


def replay(run,cam,key,rows,gray,xyz,valid,K,audits,*,locator=None):
    raw=load_raw(run/'raw_masks'/cam/(key+'.npz'),gray.shape)
    manifest=json.loads((run/'manifest.json').read_bytes()) if (run/'manifest.json').is_file() else {}
    masks,result=infer(raw,gray,xyz,valid,K,audits,locator=locator,
                       rgb_edges=manifest.get('version')!=52,
                       min_pair_fill=manifest.get('min_pair_fill',MIN_PAIR_FILL))
    if (len(masks)!=len(rows) or any(a['instance_id']!=b['instance_id'] or
            a['confidence']!=b['confidence'] or not np.array_equal(a['mask'],b['mask'])
            for a,b in zip(rows,masks))):
        raise ValueError('V45 mask replay mismatch')
    return result


def run(job,*,save_views=False,min_pair_fill=MIN_PAIR_FILL):
    return run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=None)


def run_with_checks(job,*,save_views,min_pair_fill,version,check,refine=None,locator=None,locator_factory=None):
    from run37 import write_results
    from export37 import export
    cam,path,dst=job
    start=time.time()
    prepared=load_frame(path,cam)
    im,xyz,valid,_,reg=prepared
    if locator_factory is not None:
        locator=locator_factory(reg)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    K,_=fit_projection(xyz,valid)
    if K is None:raise ValueError('Point projection failed validation')
    raw=load_raw(dst/'raw_masks'/cam/(path.stem+'.npz'),gray.shape)
    log=[]
    masks,rows=infer(raw,gray,xyz,valid,K,min_pair_fill=min_pair_fill,log=log,locator=locator,
                     rgb_edges=version!=52)
    ids=[int(o['instance_id'][4:]) for o in masks]
    write_pack(dst/'masks'/cam/(path.stem+'.npz'),gray.shape,ids,
               [o['confidence'] for o in masks],[o['mask'] for o in masks])
    d=dst/'frames'/cam/path.stem
    trace_file=d/'trace.json'
    trace=json.loads(trace_file.read_bytes())
    changed=False
    for i in ids:
        t=trace[i-1]
        if t['instance_id']!=ident(i):raise ValueError('SAM trace order mismatch')
        if t['decision']:
            t.update(previous_decision=t['decision'],decision=None)
            changed=True
    if changed:
        tmp=trace_file.with_suffix('.part')
        tmp.write_text(json.dumps(trace,ensure_ascii=False,allow_nan=False))
        tmp.replace(trace_file)
    if check is not None:
        rows=check(rows,reg)
    if refine is not None:
        rows=refine(rows,reg,masks,gray,xyz,valid,K)
    status=write_results(job,rows,reg,version,min_pair_fill,start)
    if log:
        result=d/'result.json'
        payload=json.loads(result.read_bytes())
        payload['recovery_trials']=log
        result.write_text(json.dumps(payload,allow_nan=False))
    if save_views:
        status['points']=export(d,prepared=prepared,observations=masks)
    return status
