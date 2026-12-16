"""Production pipeline: locate a supported board, then measure its visible edges."""
import json
from pathlib import Path

from woodbox.mask_recovery import MIN_PAIR_FILL, run_with_checks
from woodbox.rgb_first import frame_locator
from woodbox.section_rim import faces
from woodbox.rgb_boundary import VERSION, measure_frame


def run(job, *, save_views=True, min_pair_fill=MIN_PAIR_FILL):
    """A frame is complete only when its native edge measurement is saved."""
    camera, rgb, dest = job
    status=run_with_checks(job,save_views=save_views,min_pair_fill=min_pair_fill,
                           version=VERSION,check=faces.check_results,
                           locator_factory=frame_locator)
    frame=Path(dest)/'frames'/camera/Path(rgb).stem
    measured=measure_frame(frame)
    if (measured['source_version']!=VERSION or measured['version']!=VERSION or
            len(measured['boxes'])!=status['poses']):
        raise ValueError('Inconsistent visible-edge output')
    payload=frame/'rgb_rim.json'
    tmp=payload.with_suffix('.tmp')
    tmp.write_text(json.dumps(measured,allow_nan=False,separators=(',',':')))
    tmp.replace(payload)
    edges=[item['edges'] for item in measured['boxes'].values()]
    status.update(matched_edges=sum(e['status']=='matched' for box in edges for e in box),
                  matched_ab=sum(all(e['status']=='matched' for e in box[::2]) for box in edges),
                  matched_four=sum(all(e['status']=='matched' for e in box) for box in edges))
    return status
