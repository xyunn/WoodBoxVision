"""Recover missing rejection measurements without replacing historical inference."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'experiments' / 'decision_evidence_1'


def evidence_path(payload):
    return EVIDENCE / (hashlib.sha256(payload).hexdigest() + '.json')


def load_trace(frame):
    payload = (frame / 'trace.json').read_bytes()
    trace = json.loads(payload)
    path = evidence_path(payload)
    if path.is_file():
        additions = json.loads(path.read_bytes())
        for row in trace:
            extra = additions.get(row['instance_id'])
            if extra and row['decision'] and row['decision']['reason'] == extra['reason']:
                row['decision'] = {**extra, **row['decision']}
                row['decision_source'] = 'verified_replay'
    return trace


def recover(frame, model):
    import cv2
    from paired_input import load_frame
    from proposals import select

    payload = (frame / 'trace.json').read_bytes()
    path = evidence_path(payload)
    if path.is_file():
        return
    archived = json.loads(payload)
    camera = frame.parent.name
    image = frame.parents[2] / 'input' / camera / (frame.name + '.jpg')
    rgb, *_ = load_frame(image, camera)
    raw = model.predict(rgb, 'wooden crate')
    decisions = {}
    manifest = json.loads((frame.parents[2] / 'manifest.json').read_bytes())
    select(raw, None, cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), None, None, decisions,
           min_pair_fill=manifest.get('min_pair_fill', .79))
    if len(raw) != len(archived):
        raise ValueError('different number of masks')
    additions = {}
    for rank, (old, record) in enumerate(zip(archived, raw), 1):
        bounds, confidence, _, mask, _ = record
        contours = cv2.findContours(mask.view('u1'), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        paths = [cv2.approxPolyDP(c, 1.15, True).reshape(-1, 2).tolist()
                 for c in contours if cv2.contourArea(c) >= 3]
        if (old['instance_id'] != f'box_{rank:02d}' or old['bounds'] != bounds
                or old['confidence'] != confidence or old['paths'] != paths):
            raise ValueError(f'mask mismatch at {rank}')
        original = old['decision']
        new = decisions.get(rank)
        if bool(original) != bool(new) or (original and any(new.get(k) != v for k, v in original.items())):
            raise ValueError(f'decision mismatch at {rank}')
        if original and new.keys() - original.keys():
            additions[old['instance_id']] = new
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(additions, allow_nan=False))
    tmp.replace(path)


if __name__ == '__main__':
    import argparse
    import sys
    import cv2
    sys.path.insert(0, str(ROOT / 'experiments/size_geometry_37'))
    from sam37 import SAM3TextAdapter
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=int)
    parser.add_argument('--first', help='process this frame first')
    args = parser.parse_args()
    EVIDENCE.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    model = SAM3TextAdapter(ROOT / 'models/sam3.pt', 'cuda:0', 1008, .25)
    frames = sorted(p.parent for p in (ROOT / 'experiments' / f'ui_{args.run}/frames').glob('*/*/trace.json'))
    frames.sort(key=lambda d: d.name != args.first)
    failed = 0
    for i, frame in enumerate(frames, 1):
        try:
            recover(frame, model)
        except ValueError as exc:
            print(frame.name, exc, flush=True)
            failed += 1
        if i == 1 or i % 50 == 0:
            print(i, 'checked, mismatched', failed, flush=True)
