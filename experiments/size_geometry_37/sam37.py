from pathlib import Path
import numpy as np

class SAM3TextAdapter:
    """Find and segment instances of a text concept in one model pass."""

    def __init__(self, weights, device, imgsz=1008, confidence=.25):
        import sys

        if not Path(weights).is_file():
            raise FileNotFoundError(weights)
        dependencies = Path(__file__).resolve().parents[2] / ".sam3_deps"
        if dependencies.is_dir() and str(dependencies) not in sys.path:
            sys.path.append(str(dependencies))
        try:
            import clip
        except ImportError as error:
            raise RuntimeError("SAM3 requires the CLIP tokenizer and its dependencies") from error
        from ultralytics.models.sam import SAM3SemanticPredictor

        self.predictor = SAM3SemanticPredictor(overrides={
            "model": str(weights), "task": "segment", "mode": "predict",
            "device": device, "imgsz": imgsz, "conf": confidence,
            "quantize": 16 if device != "cpu" else None, "save": False, "verbose": False,
        })

    def predict(self, image, text):
        if not text.strip():
            raise ValueError("SAM3 needs a nonempty text prompt")
        result = self.predictor(source=image, text=[text.strip()])[0]
        if result.masks is None:
            return []
        masks = result.masks.data.cpu().numpy().astype(bool)
        scores = result.boxes.conf.float().cpu().numpy()
        if masks.shape != (len(scores), *image.shape[:2]):
            raise RuntimeError("SAM3 returned masks outside the source image raster")
        records = []
        for index in np.argsort(-scores, kind="stable"):
            mask = masks[index]
            y, x = np.nonzero(mask)
            if len(x):
                box = [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]
                records.append((box, float(scores[index]), text, mask, None))
        return records
