#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
import math

import pytest
import torch

from vmas import make_env
from vmas.scenarios import multi_agent_push


def _make_env(n_envs=4, **kwargs):
    return make_env(
        scenario="multi_agent_push",
        num_envs=n_envs,
        device="cpu",
        continuous_actions=True,
        seed=0,
        **kwargs,
    )


def _obs_dim(n_agents, num_obstacles, package_frame=True):
    num_partners = n_agents - 1
    frame = 8 + 2 * num_partners if package_frame else 0
    return 4 + 2 * num_partners + 12 + frame + 3 * num_obstacles


@pytest.mark.parametrize("layout", list(multi_agent_push.LAYOUTS))
def test_layouts(layout, n_envs=4):
    env = _make_env(n_envs, layouts=layout)
    obs = env.reset()
    num_obstacles = len(multi_agent_push.LAYOUTS[layout].obstacles)
    assert obs[0].shape == (n_envs, _obs_dim(2, num_obstacles))
    for _ in range(5):
        _, rews, _, _ = env.step(env.get_random_actions())
        assert torch.isfinite(rews[0]).all()


def test_default_layouts_mix(n_envs=64):
    env = _make_env(n_envs)
    env.reset()
    assert env.scenario.layout_idx.unique().numel() > 1


def test_spare_obstacles_are_parked(n_envs=32):
    env = _make_env(n_envs, layouts=["free", "obstacles_two_e", "single_obs_t"])
    obs = env.reset()
    counts = torch.tensor([0, 2, 1])[env.scenario.layout_idx]
    active = env.scenario.obstacle_active
    assert active.shape == (n_envs, 2)
    assert torch.equal(active.sum(dim=-1), counts)
    flags = obs[0][:, -6:].reshape(n_envs, 2, 3)[..., 2]
    assert torch.equal(flags.bool(), active)


@pytest.mark.parametrize("agent_spawn", multi_agent_push.AGENT_SPAWNS)
def test_spawns_clear_of_package(agent_spawn, n_envs=64):
    env = _make_env(n_envs, layouts=["free", "rotate_cw_90"], agent_spawn=agent_spawn)
    env.reset()
    scenario = env.scenario
    package_half = torch.tensor(
        [scenario.package_length / 2, scenario.package_width / 2]
    )
    for agent in env.agents:
        local = multi_agent_push.to_package_frame(
            agent.state.pos - scenario.package.state.pos,
            scenario.package.state.rot,
        ).abs()
        gap = torch.linalg.vector_norm((local - package_half).clamp(min=0), dim=-1)
        assert (gap >= scenario.agent_radius).all()


def test_custom_layout():
    layout = {
        "package_start": {"x": [-0.5, -0.5], "y": [0.0, 0.0]},
        "package_goal": {"x": [0.5, 0.5], "y": [0.0, 0.0], "rot": [math.pi / 2] * 2},
        "agent_start": [
            {"x": [-0.9, -0.85], "y": [0.0, 0.05]},
            {"x": [-0.9, -0.85], "y": [-0.05, 0.0]},
            {"x": [0.85, 0.9], "y": [0.8, 0.9]},
        ],
        "obstacles": [{"x": [0.0, 0.0], "y": [0.5, 0.5]}],
        "obstacle_size": 0.2,
    }
    built = multi_agent_push.obstacle_layout(
        (0.0, 1.0), [(0.3, 0.0)], obstacle_size=0.2
    )
    env = _make_env(n_agents=3, layouts=[layout, built], obstacle_shape="circle")
    obs = env.reset()
    assert obs[0].shape[-1] == _obs_dim(3, 1)
    assert env.scenario.obstacle_size == 0.2


def test_invalid_config():
    with pytest.raises(ValueError):
        _make_env(layouts="unknown")
    with pytest.raises(ValueError):
        _make_env(layouts=["obstacles_two_e", "obstacles_gap_turn_n"])
    with pytest.raises(ValueError):
        _make_env(n_agents=3, layouts="rotate_cw_90")
    with pytest.raises(ValueError):
        _make_env(obstacle_shape="triangle")


def test_pushing_toward_goal_is_rewarded(n_envs=4):
    env = _make_env(n_envs, layouts="translate_e", approach_shaping_factor=0.0)
    env.reset()
    total = torch.zeros(n_envs)
    for _ in range(100):
        actions = []
        for agent in env.agents:
            target = env.scenario.package.state.pos - torch.tensor([0.35, 0.0])
            to_target = target - agent.state.pos
            behind = to_target.norm(dim=-1, keepdim=True) < 0.1
            push = torch.tensor([1.0, 0.0]).expand(n_envs, 2)
            actions.append(torch.where(behind, push, (5 * to_target).clamp(-1, 1)))
        _, rews, _, _ = env.step(actions)
        total += rews[0]
    assert (total > 0).all()


@pytest.mark.parametrize("obstacle_shape", multi_agent_push.OBSTACLE_SHAPES)
def test_agents_do_not_enter_obstacles(obstacle_shape, n_envs=4):
    env = _make_env(n_envs, layouts="single_obs_t", obstacle_shape=obstacle_shape)
    env.reset()
    obstacle = env.scenario.obstacles[0]
    half = env.scenario.obstacle_size / 2
    for _ in range(100):
        actions = [
            (5 * (obstacle.state.pos - agent.state.pos)).clamp(-1, 1)
            for agent in env.agents
        ]
        env.step(actions)
        for agent in env.agents:
            offset = agent.state.pos - obstacle.state.pos
            if obstacle_shape == "circle":
                depth = half - torch.linalg.vector_norm(offset, dim=-1)
            else:
                depth = (half - offset.abs()).min(dim=-1).values
            assert (depth < 1e-3).all()


def test_diff_drive(n_envs=4):
    env = _make_env(n_envs, diff_drive=True, observe_package_frame=False)
    obs = env.reset()
    assert obs[0].shape[-1] == _obs_dim(2, 0, package_frame=False) + 2
    env.step(env.get_random_actions())


def test_terminate_on_goal(n_envs=4):
    env = _make_env(n_envs, layouts="free", terminate_on_goal=True)
    env.reset()
    scenario = env.scenario
    scenario.package.set_pos(scenario.goal.state.pos.clone(), batch_index=None)
    scenario.package.set_rot(scenario.goal.state.rot.clone(), batch_index=None)
    zeros = [torch.zeros(n_envs, 2) for _ in env.agents]
    _, rews, dones, info = env.step(zeros)
    assert dones.all()
    assert info[0]["on_goal"].all()
    assert torch.allclose(rews[0], torch.full((n_envs,), scenario.on_goal_reward))
