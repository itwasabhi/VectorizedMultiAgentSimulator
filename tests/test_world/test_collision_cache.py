#  Copyright (c) 2025.
#  All rights reserved.
import unittest
from unittest import mock

import torch

from vmas.simulator.core import Agent, Box, Landmark, Line, Sphere, World


def _make_world(device="cpu", batch_dim=4):
    world = World(batch_dim=batch_dim, device=device, dt=0.1, substeps=3)
    entities = [
        Landmark("box", shape=Box(length=0.5, width=0.3), movable=True, collide=True),
        Landmark("wall", shape=Line(length=1.0), collide=True),
        Landmark("hollow", shape=Box(length=0.4, width=0.4, hollow=True), collide=True),
    ]
    entities += [Agent(f"a{i}", shape=Sphere(0.1), collide=True) for i in range(4)]
    for e in entities:
        (world.add_landmark if isinstance(e, Landmark) else world.add_agent)(e)
    gen = torch.Generator().manual_seed(0)
    for e in world.entities:
        e.state.pos = (torch.rand(batch_dim, 2, generator=gen) * 0.6 - 0.3).to(device)
        e.state.vel = torch.zeros(batch_dim, 2, device=device)
        e.state.rot = torch.zeros(batch_dim, 1, device=device)
        e.state.ang_vel = torch.zeros(batch_dim, 1, device=device)
    return world


def _snapshot(world):
    return torch.cat(
        [
            torch.cat([e.state.pos, e.state.vel, e.state.rot], dim=-1)
            for e in world.entities
        ],
        dim=-1,
    )


class TestCollisionCache(unittest.TestCase):
    def test_results_match_uncached(self):
        # Reference: tensors rebuilt from python scalars on every call (old behaviour)
        cached, ref = _make_world(), _make_world()
        ref._scalar = lambda v, dtype=None: torch.tensor(v, dtype=dtype)
        for _ in range(8):
            cached.step()
            ref.step()
            torch.testing.assert_close(
                _snapshot(cached), _snapshot(ref), rtol=0, atol=0
            )

    def test_no_torch_tensor_after_first_step(self):
        world = _make_world()
        world.step()
        with mock.patch("torch.tensor", wraps=torch.tensor) as m:
            for _ in range(3):
                world.step()
        self.assertEqual(m.call_count, 0)

    def test_shape_change_invalidates(self):
        cached, ref = _make_world(), _make_world()
        ref._scalar = lambda v, dtype=None: torch.tensor(v, dtype=dtype)
        for _ in range(2):
            cached.step()
            ref.step()
        for w in (cached, ref):  # e.g. randomized sizes in reset
            w.agents[0].shape._radius = 0.2
            w.landmarks[0].shape._length = 0.7
        for _ in range(4):
            cached.step()
            ref.step()
            torch.testing.assert_close(
                _snapshot(cached), _snapshot(ref), rtol=0, atol=0
            )

    def test_cache_is_keyed_on_type_and_dtype(self):
        world = _make_world()
        self.assertEqual(world._scalar(True).dtype, torch.bool)
        self.assertEqual(world._scalar(1.0).dtype, torch.get_default_dtype())
        self.assertEqual(world._scalar(0.0, torch.float64).dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
