import numpy as np

from dreamwm.data import ClipDataset, generate, save


def test_generate_balanced_and_reproducible(tmp_path):
    a = generate(12, [0, 1, 2], n_frames=16, seed=7)
    b = generate(12, [0, 1, 2], n_frames=16, seed=7)
    assert np.bincount(a["world"]).tolist() == [4, 4, 4]
    assert np.array_equal(a["pos"], b["pos"], equal_nan=True)

    path = tmp_path / "clips.npz"
    save(path, a)
    ds = ClipDataset(path)
    item = ds[3]
    assert len(ds) == 12
    assert item["frames"].shape == (16, 64, 64, 3) and item["frames"].dtype == np.uint8
    assert item["world"] == int(a["world"][3])


def test_colors_are_independent_of_world():
    clips = generate(600, [0, 1], n_frames=2, seed=0)
    first = clips["colors"][:, 0]
    by_world = [np.bincount(first[clips["world"] == w], minlength=7) / (clips["world"] == w).sum()
                for w in (0, 1)]
    assert np.abs(by_world[0] - by_world[1]).max() < 0.08


def test_switch_metadata():
    clips = generate(40, [0, 1], n_frames=32, seed=3, switch_prob=1.0)
    assert (clips["switch_t"] >= 8).all() and (clips["switch_t"] < 24).all()
    assert (clips["switch_world"] != clips["world"]).all()
