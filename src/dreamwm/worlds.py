"""Four 2D physics worlds that differ only in their laws, and a pymunk simulator.

W0 is the reference reality. W1-W3 each change one law. Balls bounce inside a
closed BOX x BOX arena, so clips of any length stay in frame. Units are world
units; y points up.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pymunk

BOX = 10.0       # arena side, world units
G = 9.8          # gravity magnitude, world units / s^2
FPS = 10         # recorded frames per second
SUBSTEPS = 20    # physics steps per recorded frame
WALL = 1.0       # wall thickness; walls sit outside the arena so nothing tunnels

# Ball size and speed ranges follow PhyWorld (Kang et al., ICML 2025).
ID_RADIUS = ((0.7, 1.5),)
OOD_RADIUS = ((0.3, 0.6), (1.5, 2.0))
ID_SPEED = ((1.0, 4.0),)
OOD_SPEED = ((0.0, 0.8), (4.5, 6.0))


@dataclass(frozen=True)
class World:
    id: int
    name: str
    gravity: float       # signed vertical gravity; negative points down
    restitution: float   # bounce coefficient of every contact


WORLDS = (
    World(0, "normal", -G, 1.0),
    World(1, "reversed_gravity", +G, 1.0),
    World(2, "zero_gravity", 0.0, 1.0),
    World(3, "inelastic", -G, 0.5),
)


@dataclass
class Scene:
    radii: np.ndarray   # (N,)
    pos: np.ndarray     # (N, 2) initial positions
    vel: np.ndarray     # (N, 2) initial velocities


def _uniform_from(rng: np.random.Generator, ranges) -> float:
    """Sample uniformly from a union of intervals."""
    lengths = np.array([hi - lo for lo, hi in ranges])
    lo, hi = ranges[rng.choice(len(ranges), p=lengths / lengths.sum())]
    return float(rng.uniform(lo, hi))


def _place(rng: np.random.Generator, radii: np.ndarray) -> np.ndarray:
    """Non-overlapping positions; restarts when early balls leave no room."""
    for _ in range(200):
        pos = np.zeros((len(radii), 2))
        for i, r in enumerate(radii):
            for _ in range(200):
                p = rng.uniform(r, BOX - r, size=2)
                if all(np.linalg.norm(p - pos[j]) > r + radii[j] + 0.1 for j in range(i)):
                    pos[i] = p
                    break
            else:
                break
        else:
            return pos
    raise RuntimeError("could not place balls without overlap")


def sample_scene(rng: np.random.Generator, n_balls: int, ood: bool = False) -> Scene:
    """Random non-overlapping balls with random speed and direction."""
    radius_ranges = OOD_RADIUS if ood else ID_RADIUS
    speed_ranges = OOD_SPEED if ood else ID_SPEED
    radii = np.array([_uniform_from(rng, radius_ranges) for _ in range(n_balls)])
    pos = _place(rng, radii)
    angles = rng.uniform(0, 2 * math.pi, size=n_balls)
    speeds = np.array([_uniform_from(rng, speed_ranges) for _ in range(n_balls)])
    vel = np.stack([np.cos(angles), np.sin(angles)], axis=1) * speeds[:, None]
    return Scene(radii, pos, vel)


def _apply_world(space: pymunk.Space, shapes, world: World) -> None:
    space.gravity = (0.0, world.gravity)
    # pymunk multiplies the two shapes' elasticities, so sqrt gives every
    # contact (ball-wall and ball-ball) the world's restitution.
    e = math.sqrt(world.restitution)
    for s in shapes:
        s.elasticity = e


def simulate(scene: Scene, world: World, n_frames: int,
             switch: tuple[int, World] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Run the scene and return positions and velocities, each (n_frames, N, 2).

    Frame 0 is the initial state. `switch=(t, other_world)` swaps the laws
    just before frame t is recorded, for rule-switch (insight latency) tests.
    """
    space = pymunk.Space()
    space.collision_slop = 0.005
    shapes = []
    w, b = WALL, BOX
    for a, c in [((-w, -w), (b + w, -w)), ((-w, b + w), (b + w, b + w)),
                 ((-w, -w), (-w, b + w)), ((b + w, -w), (b + w, b + w))]:
        seg = pymunk.Segment(space.static_body, a, c, w)
        seg.friction = 0.0
        shapes.append(seg)
    space.add(*shapes)

    bodies = []
    for r, p, v in zip(scene.radii, scene.pos, scene.vel):
        mass = math.pi * r * r
        body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, r))
        body.position = (float(p[0]), float(p[1]))
        body.velocity = (float(v[0]), float(v[1]))
        circle = pymunk.Circle(body, float(r))
        circle.friction = 0.0
        space.add(body, circle)
        bodies.append(body)
        shapes.append(circle)
    _apply_world(space, shapes, world)

    n = len(bodies)
    pos = np.empty((n_frames, n, 2), dtype=np.float32)
    vel = np.empty((n_frames, n, 2), dtype=np.float32)
    h = 1.0 / (FPS * SUBSTEPS)
    for t in range(n_frames):
        if switch is not None and t == switch[0]:
            _apply_world(space, shapes, switch[1])
        for i, body in enumerate(bodies):
            pos[t, i] = body.position
            vel[t, i] = body.velocity
        for _ in range(SUBSTEPS):
            space.step(h)
    return pos, vel
