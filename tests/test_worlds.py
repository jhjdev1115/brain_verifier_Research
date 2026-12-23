import math

import numpy as np
import pytest

from dreamwm.worlds import BOX, WORLDS, Scene, sample_scene, simulate


def energy(p, v, radii, g):
    m = math.pi * radii ** 2
    y_ref = 0.0 if g <= 0 else BOX
    return (0.5 * m * (v ** 2).sum(-1) - g * m * (p[..., 1] - y_ref)).sum(-1)


def one_ball(y=5.0, vx=1.0):
    return Scene(np.array([1.0]), np.array([[5.0, y]]), np.array([[vx, 0.0]]))


@pytest.mark.parametrize("world", WORLDS[:3], ids=lambda w: w.name)
def test_free_flight_follows_gravity(world):
    p, _ = simulate(one_ball(), world, 6)
    acc = (p[2:, 0, 1] - 2 * p[1:-1, 0, 1] + p[:-2, 0, 1]) * 10 ** 2
    assert np.allclose(acc, world.gravity, atol=0.05)


@pytest.mark.parametrize("world", WORLDS[:3], ids=lambda w: w.name)
def test_elastic_worlds_conserve_energy(world):
    rng = np.random.default_rng(0)
    for _ in range(20):
        scene = sample_scene(rng, 3)
        p, v = simulate(scene, world, 64)
        e = energy(p, v, scene.radii, world.gravity)
        assert abs(e[-1] / e[0] - 1) < 0.02


def test_inelastic_world_loses_energy():
    rng = np.random.default_rng(0)
    w = WORLDS[3]
    ratios = []
    for _ in range(20):
        scene = sample_scene(rng, 2)
        p, v = simulate(scene, w, 32)
        e = energy(p, v, scene.radii, w.gravity)
        ratios.append(e[-1] / e[0])
    assert max(ratios) < 0.9


def test_balls_stay_in_box():
    rng = np.random.default_rng(1)
    for w in WORLDS:
        for _ in range(20):
            scene = sample_scene(rng, 3)
            p, _ = simulate(scene, w, 64)
            r = scene.radii[None, :, None]
            assert (p - r).min() > -0.1 and (p + r).max() < BOX + 0.1


def test_rule_switch_changes_gravity():
    p, _ = simulate(one_ball(y=5.0, vx=0.0), WORLDS[2], 8, switch=(3, WORLDS[0]))
    y = p[:, 0, 1]
    assert np.allclose(y[:4], 5.0)            # zero gravity: ball floats
    assert y[-1] < y[3] - 0.5                 # normal gravity after the switch


def test_simulation_is_deterministic():
    scene = sample_scene(np.random.default_rng(5), 3)
    a, _ = simulate(scene, WORLDS[0], 32)
    b, _ = simulate(scene, WORLDS[0], 32)
    assert np.array_equal(a, b)


def test_ood_scenes_use_ood_ranges():
    rng = np.random.default_rng(2)
    for _ in range(50):
        s = sample_scene(rng, 2, ood=True)
        assert all((0.3 <= r <= 0.6) or (1.5 <= r <= 2.0) for r in s.radii)
        speeds = np.linalg.norm(s.vel, axis=1)
        assert all((sp <= 0.8) or (4.5 <= sp <= 6.0) for sp in speeds)
