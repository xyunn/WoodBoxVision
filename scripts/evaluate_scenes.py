"""Compare published box faces on the common, frozen visual-audit frames.

Run from the repository root, for example:
  ../woodbox_runtime_1/bin/python scripts/evaluate_scenes.py \
      experiments/size_geometry_37/full_5 experiments/ui_1 --out audit.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

VALIDATION = Path(__file__).resolve().parents[1] / 'experiments/size_geometry_37/validation'
sys.path.insert(0, str(VALIDATION))
import evaluate as frozen

THRESHOLDS = (0.50, 0.75)
NOTE = (
    '冻结的助手目视粗标，包含相邻帧重复箱体，未经人工复核和三维实测。'
    '按相同帧的有效位姿四边形一对一匹配，先最大化匹配数，再最大化总 IoU。'
    '沿用原评估的忽略区规则，precision 排除不确定目标，另列全部预测作分母的比值。'
    '以原标注的木条平行边作为宽边方向代理，误差按图像平面 180° 对称计算。'
    '仅用于版本对照，不能据此证明现场精度、6D 定位误差或抓取成功率。'
)


def references():
    for line in (VALIDATION / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((VALIDATION / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen reference changed: {name}')
    return json.loads((VALIDATION / 'reference.json').read_bytes())


def score_frame(ref, result):
    # Reuse the original scale validation and ignore-zone rule at both gates.
    # A stricter match must not turn a poorly localized prediction into an ignore.
    base = frozen.score(ref, result)
    scale = np.asarray(result['registration']['source_to_working_scale'])
    faces = ref['faces']
    valid = [r for r in result['instances'] if r['valid_pose_6d']]
    quads = [frozen.poly(f['quad']) for f in faces]
    predicted = [frozen.poly(np.asarray(r['body_corners']) / scale) for r in valid]
    matrix = np.array([[frozen.iou(q, p) for p in predicted] for q in quads])
    outputs = {}
    for threshold in THRESHOLDS:
        # Reassign after gating, since the optimal matching can change with IoU.
        pairs = frozen.assign(np.where(matrix >= threshold, matrix, 0.0))
        matches = []
        for i, j in pairs:
            item = frozen.compare(faces[i], valid[j], quads[i], predicted[j], scale)
            edges = [v['edge_index'] for v in valid[j].get('observed_width_edge_centers', [])]
            if not edges:
                edges = valid[j].get('grasp_reference_edge_indices', [])
            item['width_error_deg'] = None
            if len(edges) == 2:
                delta = frozen.axis(quads[i], faces[i]['batten_edges']) - frozen.axis(predicted[j], edges)
                item['width_error_deg'] = float(abs((delta + 90) % 180 - 90))
            matches.append(dict(ref=i, **item))
        missed = sorted(set(range(len(quads))) - {i for i, _ in pairs})
        excluded = set(base['uncertain']) | {m['id'] for m in matches}
        unmatched = [r['instance_id'] for r in valid if r['instance_id'] not in excluded]
        outputs[f'{threshold:.2f}'] = dict(base, matches=matches, missed=missed, unmatched=unmatched)
    return outputs


def metrics(frames):
    values = frozen.summarize(frames)
    angles = [m['width_error_deg'] for frame in frames for m in frame['matches']
              if m['width_error_deg'] is not None]
    aligned = sum(x <= 10 for x in angles)
    return dict(frames=len(frames), references=values['references'], predictions=values['poses'],
                tp=values['matched'], fp=values['unmatched'], fn=values['missed'],
                ignored=values['uncertain'], precision=values['precision_excluding_uncertain'],
                recall=values['recall'], matched_over_all_poses=values['matched_over_all_poses'],
                iou=values['iou'], width_axes=len(angles), width_aligned_10deg=aligned,
                width_axis_rate=aligned / len(angles) if angles else None,
                width_error_deg=frozen.stats(angles),
                matched_with_references=values['matched_with_references'],
                joint=values['joint'], joint_recall=values['joint_recall'])


def summarize(scores, cameras):
    by_threshold = {}
    for gate in THRESHOLDS:
        key = f'{gate:.2f}'
        frames = [row[key] for row in scores]
        grouped = {camera: metrics([f for f in frames if f['camera'] == camera])
                   for camera in cameras}
        grouped['all'] = metrics(frames)
        by_threshold[key] = grouped
    return by_threshold


def evaluate_runs(baseline, candidate):
    refs = references()
    missing = []
    runs = {'baseline': baseline, 'candidate': candidate}
    scores = {name: [] for name in runs}
    for ref in refs:
        relative = Path('frames') / ref['camera'] / ref['frame'] / 'result.json'
        absent = [name for name, root in runs.items() if not (root / relative).is_file()]
        if absent:
            missing.append(dict(camera=ref['camera'], frame=ref['frame'], missing=absent))
            continue
        for name, root in runs.items():
            scores[name].append(score_frame(ref, json.loads((root / relative).read_bytes())))
    if len(missing) == len(refs):
        raise ValueError('No common reference frames found in the two run directories')
    cameras = sorted({r['camera'] for r in refs})
    return dict(note=NOTE, reference_frames=len(refs), common_frames=len(refs)-len(missing),
                missing=missing, runs={k: str(v) for k, v in runs.items()},
                metrics={k: summarize(v, cameras) for k, v in scores.items()}, frames=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--out', type=Path, help='Save metrics, skipped IDs, and every polygon match')
    args = parser.parse_args()
    report = evaluate_runs(args.baseline, args.candidate)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    summary = {k: v for k, v in report.items() if k not in ('frames', 'missing')}
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()

