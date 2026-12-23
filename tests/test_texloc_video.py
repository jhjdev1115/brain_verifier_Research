import numpy as np
import pytest

from texloc.video import read_clip, yuv420_to_rgb

W, H = 32, 16


def _frames(n):
    """Frame i is flat grey with luma code 16 + 2 * i, neutral chroma."""
    y = np.stack([np.full((H, W), 16 + 2 * i, np.uint8) for i in range(n)])
    c = np.full((n, H // 2, W // 2), 128, np.uint8)
    return y, c, c


def _write(path, n, y4m):
    y, u, v = _frames(n)
    with open(path, "wb") as f:
        if y4m:
            f.write(f"YUV4MPEG2 W{W} H{H} F50:1 Ip A1:1 C420jpeg\n".encode())
        for i in range(n):
            if y4m:
                f.write(b"FRAME\n")
            f.write(y[i].tobytes() + u[i].tobytes() + v[i].tobytes())


def test_bt709_limited_range_conversion():
    grey = yuv420_to_rgb(np.full((H, W), 126, np.uint8), *[np.full((H // 2, W // 2), 128, np.uint8)] * 2)
    assert (grey == 128).all()  # (126 - 16) / 219 * 255
    red = yuv420_to_rgb(np.full((H, W), 63, np.uint8), np.full((H // 2, W // 2), 102, np.uint8),
                        np.full((H // 2, W // 2), 240, np.uint8))
    assert np.abs(red[0, 0].astype(int) - [255, 0, 0]).max() <= 2  # BT.709 primary red is (63, 102, 240)


@pytest.mark.parametrize("y4m", [False, True])
def test_raw_clip_picks_frames_by_time(tmp_path, y4m):
    path = tmp_path / ("clip.y4m" if y4m else "clip.yuv")
    _write(path, 40, y4m)
    raw = None if y4m else {"width": W, "height": H, "fps": 50}
    clip = read_clip(path, num_frames=4, height=H, width=W, fps=10.0, start_sec=0.2, raw=raw)
    assert clip.shape == (4, H, W, 3)
    source_index = [10, 15, 20, 25]  # (0.2 + k / 10) * 50
    expected = [round((2 * i) * 255 / 219) for i in source_index]
    assert [int(f[0, 0, 0]) for f in clip] == expected
    with pytest.raises(ValueError, match="only"):
        read_clip(path, num_frames=4, height=H, width=W, fps=10.0, start_sec=0.6, raw=raw)


def test_headerless_yuv_needs_size(tmp_path):
    path = tmp_path / "clip.yuv"
    _write(path, 2, False)
    with pytest.raises(ValueError, match="raw="):
        read_clip(path, num_frames=1, height=H, width=W)


def test_crop_box_is_applied_before_resize(tmp_path):
    path = tmp_path / "clip.yuv"
    y = np.full((H, W), 16, np.uint8)
    y[H // 2:] = 235  # bottom half white, as a stand-in for a burned-in logo
    c = np.full((H // 2, W // 2), 128, np.uint8)
    path.write_bytes(y.tobytes() + c.tobytes() + c.tobytes())
    raw = {"width": W, "height": H, "fps": 50}
    assert read_clip(path, 1, H, W, raw=raw).max() == 255
    assert read_clip(path, 1, H // 2, W, raw=raw, crop=(0, 0, 1, 0.5)).max() == 0
