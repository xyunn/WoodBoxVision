"""Read-only sources for regressions after old exports are retired."""
from pathlib import Path

import cv2
import numpy as np

from proposals import select
from woodbox.mask_archive import load_raw

EXP = Path(__file__).resolve().parents[1]/'experiments'
# Only the field snapshots have the 417 verified pairs. Do not use an
# arbitrary newer upload as a substitute for the original SAM3 evidence.
BATCH = next((EXP/name for name in ('ui_24','ui_17','ui_11')
              if (EXP/name/'done.json').is_file()), EXP/'ui_8')


def initial_observations(path, image):
    """Recreate V43's initial selection before V45 mask recovery.

    Checked against all 6,342 archived V43 selections on the original 417
    frame set. V47's final masks differ on eight frames.
    """
    rel = Path(path.parent.name)/(path.stem+'.npz')
    if BATCH.name in ('ui_24','ui_17','ui_11'):
        raw = load_raw(BATCH/'raw_masks'/rel, image.shape[:2])
        return select(raw, None, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                      None, None, min_pair_fill=.70)
    shape = image.shape[:2]
    with np.load(BATCH/'masks'/rel) as data:
        return [dict(instance_id=f'box_{i:02d}', confidence=float(score),
                     mask=np.unpackbits(bits,count=int(np.prod(shape))).reshape(shape))
                for i,score,bits in zip(data['ids'],data['scores'],data['bits'])]
