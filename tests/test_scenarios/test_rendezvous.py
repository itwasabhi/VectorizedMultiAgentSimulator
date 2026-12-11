#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
import pytest
import torch

from vmas import make_env
from vmas.scenarios import rendezvous


def _make_env(n_envs=4, **kwargs):
    return make_env(
        scenario="rendezvous",
        num_envs=n_envs,
        device="cpu",
        continuous_actions=True,
        seed=0,
        **kwargs,
    )


def _drive_to(env, target: torch.Tensor, n_steps: int = 200):
    """Proportional controller that sends every agent to ``target`` ``[batch, 2]``."""
    for _ in range(n_steps):
        actions = [
            torch.clamp(5 * (target - agent.state.pos), -1, 1) for agent in env.agents
        ]
        _, rews, _, _ = env.step(actions)
    return rews


@pytest.mark.parametrize("layout", list(rendezvous.LAYOUTS))
@pytest.mark.parametrize("reward_type", rendezvous.REWARD_TYPES)
def test_layouts_and_rewards(layout, reward_type, n_envs=4):
    env = _make_env(n_envs, layout=layout, reward_type=reward_type)
    obs = env.reset()
    num_landmarks = len(rendezvous.LAYOUTS[layout].landmark_positions)
    assert obs[0].shape == (n_envs, 4 + 2 * num_landmarks + 2)
    for _ in range(5):
        obs, rews, _, _ = env.step(env.get_random_actions())
        assert all(torch.isfinite(r).all() for r in rews)


def test_spawn_regions_and_separation(n_envs=64):
    env = _make_env(n_envs, layout="square_walled")
    env.reset()
    region = rendezvous.LAYOUTS["square_walled"].agent_spawn_regions[0]
    positions = torch.stack([a.state.pos for a in env.agents], dim=1)
    assert (positions[..., 0] >= region.x[0] - 1e-6).all()
    assert (positions[..., 1] <= region.y[1] + 1e-6).all()
    dist = torch.linalg.vector_norm(positions[:, 0] - positions[:, 1], dim=-1)
    assert (dist >= env.scenario.min_spawn_distance - 1e-5).all()


def test_overrides():
    walls = [{"pos": (0.0, 0.0), "length": 0.5}]
    env = _make_env(
        layout="square",
        n_agents=3,
        landmark_positions=[(0.5, 0.5), (-0.5, -0.5)],
        walls=walls,
        agent_spawn_regions=[
            {"x": [-0.9, -0.8], "y": [0.0, 0.1]},
            {"x": [0.8, 0.9], "y": [0.0, 0.1]},
            [{"x": [0.0, 0.1], "y": [0.8, 0.9]}, {"x": [0.0, 0.1], "y": [-0.9, -0.8]}],
        ],
    )
    env.reset()
    assert len(env.scenario.landmarks) == 2
    assert len(env.scenario.walls) == 1
    assert (env.agents[0].state.pos[:, 0] <= -0.8 + 1e-6).all()
    assert (env.agents[1].state.pos[:, 0] >= 0.8 - 1e-6).all()
    assert (env.agents[2].state.pos[:, 1].abs() >= 0.8 - 1e-6).all()


def test_custom_layout_object():
    layout = rendezvous.RendezvousLayout(
        landmark_positions=[(0.0, 0.8)],
        agent_spawn_regions=[rendezvous.Region(x=(-0.5, 0.5), y=(-0.5, 0.0))],
    )
    env = _make_env(layout=layout)
    env.reset()
    assert len(env.scenario.landmarks) == 1


def test_invalid_config():
    with pytest.raises(ValueError):
        _make_env(layout="unknown")
    with pytest.raises(ValueError):
        _make_env(n_agents=3, reward_type="reward_to_oppose_landmark")
    with pytest.raises(ValueError):
        _make_env(landmark_values=[1.0, 2.0])
    with pytest.raises(ValueError):
        _make_env(
            n_agents=3,
            agent_spawn_regions=[{"x": [0, 1], "y": [0, 1]}] * 2,
        )


def test_sparse_reward_on_shared_landmark(n_envs=4):
    env = _make_env(
        n_envs,
        layout="square",
        reward_type="reward_to_share_landmark_sparse",
        landmark_values={0: 2.0},
    )
    env.reset()
    target = env.scenario.landmarks[0].state.pos.clone()
    rews = _drive_to(env, target)
    assert torch.allclose(rews[0], torch.full((n_envs,), 2.0))


def test_dense_reward_prefers_shared_landmark(n_envs=4):
    env = _make_env(n_envs, layout="square")
    env.reset()
    apart = _drive_to(env, torch.zeros(n_envs, 2), n_steps=1)[0]
    target = env.scenario.landmarks[1].state.pos.clone()
    together = _drive_to(env, target)[0]
    assert (together > apart).all()


@pytest.mark.parametrize("n_agents", [2, 4])
def test_observation_flags(n_agents, n_envs=4):
    env = _make_env(
        n_envs,
        n_agents=n_agents,
        observe_closest_landmark=True,
        observe_partners_closest_landmark=True,
        observe_partners_closest_landmark_distance=True,
        observe_partner_velocity=True,
    )
    obs = env.reset()
    num_partners = n_agents - 1
    expected = 4 + 2 * 4 + 4 + num_partners * (4 + 1) + num_partners * 4
    assert all(o.shape == (n_envs, expected) for o in obs)
