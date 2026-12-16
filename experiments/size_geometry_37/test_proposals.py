"""Synthetic detector records. Selection requires no SAM or GPU."""
import cv2
import numpy as np

from proposals import select


def rectangle(x, y, width, height):
    mask = np.zeros((240, 360), bool)
    mask[y:y + height, x:x + width] = True
    return mask


def run(*records):
    raw = []
    for mask, confidence in records:
        x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
        raw.append(([x, y, x+w, y+h], confidence, 'wooden crate', mask, None))
    gray = np.zeros((240, 360), np.uint8)
    return select(raw, [], gray, None, None)


def test_independent_children_replace_union_and_duplicate_in_sam_order():
    a = rectangle(20, 20, 110, 145)
    b = rectangle(130, 20, 110, 145)
    rows = run((a | b, .99), (a, .74), (b, .7), (a, .6))
    assert [r['instance_id'] for r in rows] == ['box_02', 'box_03']
    assert [r['confidence'] for r in rows] == [.74, .7]
    for row, original in zip(rows, [a, b]):
        assert row['mask'].dtype == np.uint8
        np.testing.assert_array_equal(row['mask'], original)


def test_strip_parts_and_nested_fragment_cannot_replace_whole():
    body = rectangle(20, 30, 180, 145)
    rows = run((rectangle(25, 50, 160, 15), .99),
               (rectangle(25, 115, 160, 15), .99),
               (rectangle(45, 50, 110, 95), .95), (body, .82))
    assert [r['instance_id'] for r in rows] == ['box_04']


def test_boundary_and_partial_observations_survive_without_depth():
    cut = rectangle(0, 30, 110, 145)
    cut[30:100, 60:110] = False
    rows = run((cut, .86), (rectangle(180, 160, 35, 45), .89))
    assert [r['instance_id'] for r in rows] == ['box_01', 'box_02']


def test_dense_array_with_multiple_merged_hypotheses():
    grid = [rectangle(10 + i*60, 10 + j*70, 60, 70)
            for i in range(5) for j in range(3)]
    rows = run((np.logical_or.reduce(grid), .98),
               (np.logical_or.reduce(grid[:3]), .96),
               *((m, .79) for m in grid))
    assert [r['instance_id'] for r in rows] == [f'box_{i:02d}' for i in range(3, 18)]


def test_empty_and_degenerate_masks():
    assert run() == []
    assert run((rectangle(0, 0, 0, 0), .99), (rectangle(0, 0, 1, 1), .97)) == []


def test_strap_gap_preserves_both_halves_without_inventing_pixels():
    split = rectangle(50, 30, 180, 145)
    split[:, 136:144] = False
    rows = run((split, .90))
    assert len(rows) == 1
    np.testing.assert_array_equal(rows[0]['mask'], split)


def test_weak_part_hypotheses_do_not_split_a_clear_body():
    body = rectangle(20, 30, 180, 145)
    rows = run((body, .90), (rectangle(20, 30, 180, 65), .34),
               (rectangle(20, 106, 180, 69), .30))
    assert [r['instance_id'] for r in rows] == ['box_01']
