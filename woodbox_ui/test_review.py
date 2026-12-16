"""Review metrics use only human decisions on published faces in completed frames."""
import json
import pytest
from flask import Flask, abort

from review import register


@pytest.fixture
def client(tmp_path):
    app = Flask(__name__)
    items = []
    for i, (cam, poses) in enumerate([('435le', 2), ('FemtoBolt', 0), ('435le', 1)]):
        row = dict(cam=cam, key=f'frame_{i}')
        items.append(row)
        folder = tmp_path / 'frames' / cam / row['key']
        folder.mkdir(parents=True)
        instances = [dict(instance_id=f'box_{j:02}', valid_pose_6d=j <= poses)
                     for j in range(1, poses + 2)]
        (folder / 'result.json').write_text(json.dumps(dict(instances=instances)))
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(items=items)))

    def frame(n, i):
        if n != 1 or i >= len(items):
            abort(404)
        return tmp_path / 'frames' / items[i]['cam'] / items[i]['key']

    register(app, frame, lambda n: tmp_path)
    return app.test_client()


def save(client, index, labels, missed):
    target = f'/api/review/1/{index}'
    revision = client.get(target).get_json()['revision']
    return client.put(target, json=dict(labels=labels, missed=missed, revision=revision))


def summary(client, frames):
    return client.post('/api/reviews/1/summary', json=dict(frames=frames)).get_json()


def test_manual_counts_filtered_drafts_and_empty_frame(client):
    assert save(client, 0, {'box_01': 'correct', 'box_02': 'false_positive'}, 1).get_json()['complete']
    assert save(client, 1, {}, 2).get_json()['complete']
    assert not save(client, 2, {'box_01': 'uncertain'}, 0).get_json()['complete']
    stats = summary(client, [0, 1, 2, 0])
    assert (stats['frames'], stats['complete'], stats['drafts']) == (3, 2, 1)
    assert (stats['tp'], stats['fp'], stats['fn']) == (1, 1, 3)
    assert stats['precision'] == .5 and stats['recall'] == .25
    assert summary(client, [0, 2])['recall'] == .5
    assert summary(client, [1])['precision'] is None
    assert summary(client, [1])['recall'] == 0
    assert summary(client, [2])['recall'] is None
    assert not save(client, 0, {'box_01': 'correct'}, 0).get_json()['complete']
    assert not save(client, 1, {}, None).get_json()['complete']
    assert summary(client, [0, 1, 2])['complete'] == 0


def test_review_revision_and_result_isolation(client, tmp_path):
    target = '/api/review/1/2'
    result = tmp_path / 'frames/435le/frame_2/result.json'
    original = result.read_bytes()
    saved = save(client, 2, {'box_01': 'correct'}, 0).get_json()
    assert client.get(target).get_json() == saved
    assert save(client, 2, {'box_01': 'false_positive'}, 1).status_code == 200
    assert client.delete(target, json={'revision': saved['revision']}).status_code == 409
    assert result.read_bytes() == original
    result.write_text('{"instances":[]}')
    assert summary(client, [2])['complete'] == 0
    data = client.get(target).get_json()
    assert not data['labels'] and data['stale']
    assert client.delete(target, json={'revision':data['revision']}).status_code == 200
    assert not client.get(target).get_json()['saved']


@pytest.mark.parametrize('labels,missed', [
    ({'box_03': 'correct'}, 0), ({'box_01': 'bad'}, 0), ({'box_01': []}, 1),
    ([], 1), ({}, -1), ({}, True), ({}, 1.5)
])
def test_rejected_candidates_and_bad_counts_are_not_accepted(client, labels, missed):
    assert save(client, 0, labels, missed).status_code == 400
    assert client.get('/api/review/1/99').status_code == 404
    assert client.post('/api/reviews/1/summary', json={'frames':[True]}).status_code == 400

