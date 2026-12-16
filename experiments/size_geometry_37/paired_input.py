"""Read user-provided JPG/PLY pairs with explicit units and registration evidence."""
from pathlib import Path

import cv2
import numpy as np


def load_frame(path, camera, max_side=1440, *, include_original=False):
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    height, width = image.shape[:2]
    scale = min(1., max_side / max(height, width))
    size = (round(width * scale), round(height * scale))
    working = image if scale == 1 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    info = dict(camera=camera, source_shape=[height, width],
                working_shape=list(working.shape[:2]),
                source_to_working_scale=[size[0] / width, size[1] / height],
                input_unit="m", algorithm_unit="mm", xyz_scale=1000)
    if camera == "M4_pro":
        info.update(status="rgb_ply_alignment_unverified", exact_rgb_match=False)
        return working, None, None, None, info
    if camera not in ("435le", "FemtoBolt"):
        raise ValueError(f"Unsupported camera: {camera}")

    path_ply = path.with_suffix(".ply")
    dtype = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    expected = [b"ply", b"format binary_little_endian 1.0",
                f"element vertex {height * width}".encode(),
                b"property float x", b"property float y", b"property float z",
                b"property uchar red", b"property uchar green", b"property uchar blue",
                b"end_header"]
    with path_ply.open("rb") as stream:
        for line in expected:
            if stream.readline(512).strip() != line:
                raise ValueError(f"Unsupported PLY layout: {path_ply}")
        offset = stream.tell()
    if path_ply.stat().st_size != offset + height * width * dtype.itemsize:
        raise ValueError(f"Incorrect PLY payload size: {path_ply}")
    data = np.memmap(path_ply, mode="r", dtype=dtype, offset=offset, shape=(height, width))
    xyz = data["xyz"]
    stride = max(1, min(height, width) // 30)
    sample = xyz[::stride, ::stride]
    sample_valid = np.isfinite(sample).all(axis=2) & (sample[..., 2] > 0)
    y, x = np.nonzero(sample_valid)
    y, x = y * stride, x * stride
    if len(x) < 100 or min(np.ptp(x) / width, np.ptp(y) / height) < .35:
        raise ValueError("Insufficient valid XYZ coverage")
    points = xyz[y, x].astype(float)
    design = np.column_stack((points[:, :2] / points[:, 2, None], np.ones(len(points))))
    pixels = np.column_stack((x, y))
    fit, _, rank, _ = np.linalg.lstsq(design[::2], pixels[::2], rcond=None)
    error = np.linalg.norm(design[1::2] @ fit - pixels[1::2], axis=1)
    median, p95 = np.percentile(error, [50, 95])
    if rank != 3 or np.any(fit.diagonal()[:2] <= 0) or median > 3 or p95 > 8:
        raise ValueError(f"XYZ raster projection mismatch: median={median:.2f}, p95={p95:.2f}")
    delta = np.abs(data["rgb"][y, x].astype(np.int16) - image[y, x, ::-1].astype(np.int16))
    color_mae = float(delta.mean())
    if color_mae > 8:
        raise ValueError(f"Sampled PLY and image colors disagree: MAE={color_mae:.2f}")
    # Select the same original pixel for all three XYZ components and color.
    # Look up OpenCV's exact sample centres before reading the strided PLY records.
    # Both RGB and XYZ originate in the same original vertex.
    ix=cv2.resize(np.arange(width,dtype=np.float32)[None,:],(size[0],1),interpolation=cv2.INTER_NEAREST_EXACT).ravel().astype(int)
    iy=cv2.resize(np.arange(height,dtype=np.float32)[:,None],(1,size[1]),interpolation=cv2.INTER_NEAREST_EXACT).ravel().astype(int)
    sampled=data[iy[:,None],ix]
    resized_xyz=sampled["xyz"]
    valid = np.isfinite(resized_xyz).all(axis=2) & (resized_xyz[..., 2] > 0)
    resized_xyz = resized_xyz.astype(np.float32) * 1000.
    rgb=sampled["rgb"]
    info.update(status="sampled_alignment_passed", color_check="sampled_passed",
                exact_rgb_match=False, sampled_rgb_mae=color_mae,
                reprojection_median_px=float(median), reprojection_p95_px=float(p95),
                source_ply=str(path_ply.resolve()))
    frame = working, resized_xyz, valid, rgb, info
    return (*frame, image) if include_original else frame
