"""Scene tags belong to a verified RGB frame, never to a predicted instance."""
import json
from pathlib import Path

# Sheet1!A1 uses the original field numbers, including the wording of item 2.
SCENES = {
    1: "箱子独立存在，不靠紧其他任何东西",
    2: "箱子与火车每次靠紧",
    3: "箱子与箱子靠紧，包括侧面和正面",
    4: "后面的箱子压着前面的箱子，包括整条边，一个角等情况",
    5: "同一层，箱子高低不一，最大高低落差8㎝，只考虑平面的角度旋转",
    6: "火车门口的强光照射情况，尤其是还有金属条的情况",
    7: "箱子之间的间隙很大",
    8: "火车门口处高低落差很大的情况，即旁边没有箱子的情况",
    9: "把手破损和表面破损（无图片，暂不考虑）",
    10: "只有表面，没有把手的情况",
    11: "一个把手，表面",
    12: "2个把手，但是图中看不出来把手与表面的间距",
    13: "最顶层客户为防止转运过程中木箱移动，会用铁丝把相邻两个木箱捆扎，我们会和客户沟通在机器人作业前把铁丝完全剪断。",
}

# Preserve the actual Finder order, names and original IDs. The shared
# condition (3) and the two unsampled conditions (6, 9) have no folder.
SCENE_FOLDERS = {
    k: {1: "箱子独立存在不靠紧其他任何东西", 13: "有铁丝"}.get(k, SCENES[k])
    for k in (12,4,8,5,1,2,7,11,13,10)
}
ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / 'datasets/field_scenes_1'


def load_index(folder=LABELS):
    index = {}
    for filename, source in [('folders.json', 'folder'), ('sheet.json', 'sheet')]:
        path = folder / filename
        if not path.is_file():
            continue
        for sha, row in json.loads(path.read_text()).items():
            labels = set(row['labels'])
            if not labels <= SCENES.keys() or len(sha) != 64:
                raise ValueError(f'Invalid scene metadata in {filename}')
            key = row['cam'], sha
            item = index.setdefault(key, dict(scenes=[], folder_scenes=[], scene_source=source))
            item['scenes'] = sorted(labels.union(item['scenes']))
            if source == 'folder':
                item['folder_scenes'] = sorted(labels.intersection(SCENE_FOLDERS))
            if item['scene_source'] != source:
                item['scene_source'] = 'both'
    return index


INDEX = load_index()


def tags(cam, sha):
    return INDEX.get((cam, sha), dict(scenes=[], folder_scenes=[], scene_source=None))

