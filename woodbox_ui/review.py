"""Human review of published panel detections. Never alter inference artifacts."""
import hashlib
import json
import threading
from tempfile import NamedTemporaryFile
from pathlib import Path

from flask import abort, request


DECISIONS = ('correct', 'false_positive', 'uncertain')


def _validate(labels, missed, published):
    if not isinstance(labels, dict) or labels.keys() - published:
        abort(400, description='只能复核本帧已输出位姿的编号。')
    if any(v not in DECISIONS for v in labels.values()):
        abort(400, description='复核结论无效。')
    if missed is not None and (type(missed) is not int or missed < 0 or missed > 9999):
        abort(400, description='漏箱数应为 0 至 9999 之间的整数。')


def _record(path, result):
    payload = result.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    published = {r['instance_id'] for r in json.loads(payload)['instances']
                 if r['valid_pose_6d']}
    review = path.read_bytes() if path.is_file() else b''
    data = json.loads(review) if review else {}
    stale = bool(review) and data.get('digest') != digest
    labels = {} if stale else data.get('labels', {})
    missed = None if stale else data.get('missed')
    complete = (missed is not None and labels.keys() == published and
                all(v in ('correct', 'false_positive') for v in labels.values()))
    revision = hashlib.sha256(digest.encode() + review).hexdigest()
    return dict(saved=bool(review), stale=stale, labels=labels, missed=missed,
                complete=complete, revision=revision, digest=digest,
                published=sorted(published))


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(json.dumps(data, sort_keys=True).encode())
            stream.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def register(app, get_frame, folder):
    lock = threading.Lock()

    @app.route('/api/review/<int:n>/<int:i>', methods=['GET', 'PUT', 'DELETE'])
    def frame_review(n, i):
        frame = get_frame(n, i)
        result = frame / 'result.json'
        path = folder(n) / 'reviews' / frame.parent.name / (frame.name + '.json')
        with lock:
            record = _record(path, result)
            if request.method in ('GET', 'HEAD'):
                return record
            body = request.get_json()
            if not isinstance(body, dict) or body.get('revision') != record['revision']:
                abort(409, description='本帧结果或复核已更新，请关闭后重新打开。')
            if request.method == 'DELETE':
                path.unlink(missing_ok=True)
            else:
                labels = body.get('labels')
                missed = body.get('missed')
                _validate(labels, missed, set(record['published']))
                _save(path, dict(labels=labels, missed=missed, digest=record['digest']))
            return _record(path, result)

    @app.post('/api/reviews/<int:n>/summary')
    def review_summary(n):
        run = folder(n)
        items = json.loads((run / 'manifest.json').read_bytes())['items']
        body = request.get_json()
        frames = body.get('frames') if isinstance(body, dict) else None
        if not isinstance(frames, list) or any(
                type(i) is not int or not 0 <= i < len(items) for i in frames):
            abort(400, description='筛选帧编号无效。')
        selected = set(frames)
        complete = drafts = tp = fp = fn = 0
        with lock:
            for i in selected:
                row = items[i]
                path = run / 'reviews' / row['cam'] / (row['key'] + '.json')
                if not path.is_file():
                    continue
                result = run / 'frames' / row['cam'] / row['key'] / 'result.json'
                if not result.is_file():
                    continue
                record = _record(path, result)
                if record['stale']:
                    continue
                if not record['complete']:
                    drafts += 1
                    continue
                complete += 1
                judged = list(record['labels'].values())
                tp += judged.count('correct')
                fp += judged.count('false_positive')
                fn += record['missed']
        return dict(frames=len(selected), complete=complete, drafts=drafts,
                    tp=tp, fp=fp, fn=fn,
                    precision=tp / (tp + fp) if tp + fp else None,
                    recall=tp / (tp + fn) if tp + fn else None)

