import json

import cv2
import numpy as np

import decision_data
from proposals import select


def test_two_piece_rejection_preserves_actual_mask_and_rotated_box_areas():
    mask = np.zeros((240, 360), dtype=bool)
    mask[40:160, 50:103] = True
    mask[40:160, 177:230] = True
    raw = [([50,40,230,160], .74, 'wooden crate', mask, None)]
    trace = {}
    assert select(raw, None, mask, None, None, trace=trace) == []
    row = trace[1]
    assert row['reason'] == 'loose_parts'
    assert row['area'] == np.count_nonzero(mask)
    assert np.isclose(cv2.contourArea(np.float32(row['rect'])), row['rect_area'])
    assert np.isclose(row['fill'], mask.sum()/row['rect_area'])
    assert row['fill'] < .79 and row['largest_two'] >= .93 and row['largest'] < .68
    assert min(p[0] for p in row['rect']) >= 49.9


def test_replay_cannot_change_original_or_join_another_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(decision_data, 'EVIDENCE', tmp_path)
    original = dict(instance_id='box_10', confidence=.8, decision=dict(reason='loose_parts'))
    trace = tmp_path / 'trace.json'
    trace.write_text(json.dumps([original]))
    evidence = decision_data.evidence_path(trace.read_bytes())
    evidence.write_text(json.dumps({'box_10': dict(reason='loose_parts', fill=.75)}))
    assert decision_data.load_trace(tmp_path)[0]['decision']['fill'] == .75
    assert json.loads(trace.read_bytes()) == [original]
    other = dict(original, confidence=.73)
    trace.write_text(json.dumps([other]))
    assert decision_data.load_trace(tmp_path) == [other]
