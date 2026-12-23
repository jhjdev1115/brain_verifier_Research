"""Reading real clips and writing previews.

Spectra are always measured on lossless uint8 frames held in memory or in .npz files.
The .mp4 previews are lossy and only for looking at.

Real clips come as compressed video (read through PyAV) or as uncompressed 8-bit 4:2:0 test sequences:
.y4m describes itself, headerless .yuv needs raw={"width", "height", "fps"} from the manifest.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

RESAMPLE = {"bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS,
            "box": Image.Resampling.BOX, "bilinear": Image.Resampling.BILINEAR}


def resize_frame(frame: np.ndarray, height: int, width: int, resample: str = "bicubic") -> np.ndarray:
    """Centre-crop to the target aspect ratio, then resize. PIL antialiases when shrinking."""
    h, w = frame.shape[:2]
    if w * height > h * width:  # too wide
        new_w = round(h * width / height)
        frame = frame[:, (w - new_w) // 2:(w - new_w) // 2 + new_w]
    else:
        new_h = round(w * height / width)
        frame = frame[(h - new_h) // 2:(h - new_h) // 2 + new_h]
    if frame.shape[:2] == (height, width):
        return np.ascontiguousarray(frame)
    return np.asarray(Image.fromarray(frame).resize((width, height), RESAMPLE[resample]))


def yuv420_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """8-bit limited-range BT.709 planes (chroma at half size) to RGB uint8 (H, W, 3)."""
    h, w = y.shape
    cb, cr = (np.asarray(Image.fromarray(c).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) - 128.0
              for c in (u, v))
    luma = (y.astype(np.float32) - 16.0) * (255.0 / 219.0)
    cb, cr = cb * (255.0 / 224.0), cr * (255.0 / 224.0)
    rgb = np.stack([luma + 1.5748 * cr, luma - 0.1873 * cb - 0.4681 * cr, luma + 1.8556 * cb], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _raw_layout(path: Path, raw: dict | None) -> tuple[int, int, float, int, int]:
    """width, height, fps, offset of the first frame, bytes between frame starts."""
    if path.suffix.lower() == ".y4m":
        with open(path, "rb") as f:
            header = f.readline()
        tags = {t[:1]: t[1:] for t in header.decode("ascii").split()[1:]}
        if tags.get("C", "420") not in ("420", "420jpeg", "420mpeg2", "420paldv"):  # 420p10 etc. are 16-bit
            raise ValueError(f"{path}: only 8-bit 4:2:0 is supported, got C{tags.get('C')}")
        num, den = tags["F"].split(":")
        w, h = int(tags["W"]), int(tags["H"])
        return w, h, int(num) / int(den), len(header) + 6, w * h * 3 // 2 + 6  # each frame follows "FRAME\n"
    if not raw:
        raise ValueError(f"{path}: a headerless .yuv needs raw={{'width', 'height', 'fps'}} in the manifest")
    w, h = int(raw["width"]), int(raw["height"])
    return w, h, float(raw["fps"]), 0, w * h * 3 // 2


def _read_raw(path: Path, raw: dict | None, wanted: list[float]) -> list[np.ndarray]:
    w, h, src_fps, first, stride = _raw_layout(path, raw)
    total = (path.stat().st_size - first + (stride - w * h * 3 // 2)) // stride
    out = []
    with open(path, "rb") as f:
        for t in wanted:
            i = round(t * src_fps)
            if i >= total:
                break
            f.seek(first + i * stride)
            buf = np.frombuffer(f.read(w * h * 3 // 2), dtype=np.uint8)
            y, u, v = buf[:w * h], buf[w * h:w * h * 5 // 4], buf[w * h * 5 // 4:]
            out.append(yuv420_to_rgb(y.reshape(h, w), u.reshape(h // 2, w // 2), v.reshape(h // 2, w // 2)))
    return out


def read_clip(path: str | Path, num_frames: int = 33, height: int = 480, width: int = 832,
              fps: float = 16.0, start_sec: float = 0.0, resample: str = "bicubic",
              raw: dict | None = None, crop: tuple[float, float, float, float] | None = None) -> np.ndarray:
    """num_frames RGB frames sampled at fps from start_sec, resized: (T, H, W, 3) uint8.

    crop = (left, top, right, bottom) as fractions of the source frame keeps only that box before the
    centre crop and resize, e.g. (0, 0, 1, 0.88) drops a logo burned into the bottom edge.
    """
    path = Path(path)
    times = [start_sec + k / fps for k in range(num_frames)]

    def fit(frame: np.ndarray) -> np.ndarray:
        if crop:
            h, w = frame.shape[:2]
            frame = frame[round(crop[1] * h):round(crop[3] * h), round(crop[0] * w):round(crop[2] * w)]
        return resize_frame(frame, height, width, resample)

    if path.suffix.lower() in (".yuv", ".y4m"):
        out = [fit(f) for f in _read_raw(path, raw, times)]
    else:
        import imageio.v3 as iio

        src_fps = float(iio.immeta(path, plugin="pyav")["fps"])
        wanted = [round(t * src_fps) for t in times]
        out, k = [], 0
        for i, frame in enumerate(iio.imiter(path, plugin="pyav")):
            while k < num_frames and wanted[k] == i:
                out.append(fit(frame))
                k += 1
            if k == num_frames:
                break
    if len(out) < num_frames:
        raise ValueError(f"{path}: only {len(out)} of {num_frames} frames available from {start_sec}s at {fps} fps")
    return np.stack(out)


def write_preview(frames: np.ndarray, path: str | Path, fps: float = 16.0) -> None:
    """Lossy H.264 preview for viewing only."""
    import imageio.v3 as iio

    iio.imwrite(path, frames, plugin="pyav", codec="libx264", fps=fps)
