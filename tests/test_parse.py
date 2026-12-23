import numpy as np
import pytest

from dreamwm.metrics import classify_world
from dreamwm.parse import Track, detect_colors, estimate_laws, parse
from dreamwm.render import PALETTE, render
from dreamwm.worlds import BOX, G, WORLDS, sample_scene, simulate


def clip(world, rng, n_balls=None, n_frames=32):
    k = n_balls or int(rng.integers(1, 4))
    scene = sample_scene(rng, k)
    colors = rng.choice(len(PALETTE), k, replace=False)
    p, v = simulate(scene, world, n_frames)
    return render(p, scene.radii, colors), colors, p, scene.radii


def test_render_shape_and_padding():
    pos = np.array([[[5.0, 5.0], [np.nan, np.nan]]], np.float32)
    frames = render(pos, np.array([1.0, np.nan]), np.array([0, -1]))
    assert frames.shape == (1, 64, 64, 3) and frames.dtype == np.uint8
    assert frames[0, 32, 32].tolist() == [255, 0, 0]


def test_parser_recovers_positions_and_colors():
    rng = np.random.default_rng(0)
    for w in WORLDS:
        for _ in range(10):
            frames, colors, p, radii = clip(w, rng)
            track = parse(frames, colors)
            err_px = np.linalg.norm(track.pos - p, axis=-1) * 64 / BOX
            assert np.nanmedian(err_px) < 0.1
            assert np.allclose(np.sort(track.radius), np.sort(radii), atol=0.05)
            assert set(detect_colors(frames[0]).tolist()) == set(colors.tolist())


@pytest.mark.parametrize("world", WORLDS, ids=lambda w: w.name)
def test_gravity_read_from_frames(world):
    rng = np.random.default_rng(1)
    g = []
    for _ in range(40):
        frames, colors, _, _ = clip(world, rng)
        g.append(estimate_laws(parse(frames, colors)).g)
    g = np.array(g)
    # Inelastic balls come to rest on the floor, leaving no free flight to read.
    assert np.isfinite(g).mean() >= (0.85 if world.restitution < 1 else 0.95)
    assert np.nanmax(np.abs(g - world.gravity)) < 0.1 * G


def test_true_clips_have_no_impossible_events_and_classify_correctly():
    rng = np.random.default_rng(2)
    for w in WORLDS:
        for _ in range(25):
            frames, colors, _, _ = clip(w, rng)
            est = estimate_laws(parse(frames, colors))
            assert not est.any_impossible
            assert classify_world(est) in (w.id, -1)


def test_impossible_events_are_detected():
    still = np.tile(np.array([[[3.0, 5.0]]], np.float32), (20, 1, 1))   # one red ball, at rest
    r, c = np.array([1.0]), np.array([0])
    frames = render(still, r, c)
    assert not estimate_laws(parse(frames, c)).any_impossible

    gone = frames.copy()
    gone[10:] = 0
    assert estimate_laws(parse(gone, c)).events["vanish"][10:].all()

    jump = still.copy()
    jump[10:, 0, 0] += 4.0
    assert estimate_laws(parse(render(jump, r, c), c)).events["teleport"][10, 0]
    assert estimate_laws(Track.from_states(jump, r)).events["teleport"][10, 0]
    fast = np.array([[[x, 5.0]] for x in (1.0, 1.0, 4.0, 7.0, 4.0, 1.0)], np.float32)
    assert not estimate_laws(Track.from_states(fast, r)).events["teleport"].any()   # hit, then keeps going

    grown = np.concatenate([frames[:10], render(still[10:], r * 1.5, c)])
    assert estimate_laws(parse(grown, c)).events["resize"][10:].all()

    pair = np.concatenate([still, still + np.array([4.0, 0.0], np.float32)], axis=1)
    split = np.concatenate([frames[:10], render(pair[10:], np.array([1.0, 1.0]), np.array([0, 0]))])
    assert estimate_laws(parse(split, c)).events["split"][10:].all()


def test_energy_retention_separates_elastic_and_inelastic():
    rng = np.random.default_rng(4)
    for w in (WORLDS[0], WORLDS[3]):
        rets = []
        for _ in range(20):
            frames, colors, _, _ = clip(w, rng)
            rets.append(estimate_laws(parse(frames, colors)).energy_retention)
        rets = np.array(rets)[np.isfinite(rets)]
        if w.restitution == 1.0:
            assert rets.min() > 0.9
        else:
            assert rets.max() < 0.8
