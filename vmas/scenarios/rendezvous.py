#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

"""Point-mass rendezvous: agents must meet at one of several landmarks.

Every landmark is equally valid (unless weighted by ``landmark_values``), so the
task is a coordination game: agents only score when they pick the same one.

The arena is described by a :class:`RendezvousLayout` (landmark positions, walls
and agent spawn regions). Pass ``layout`` as the name of one of the helper
layouts in :data:`LAYOUTS` or as a :class:`RendezvousLayout`, and override any of
its fields with the ``landmark_positions``, ``walls`` and ``agent_spawn_regions``
kwargs.
"""

import dataclasses
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from vmas import render_interactively
from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color, ScenarioUtils

REWARD_TYPES = (
    "reward_to_share_landmark",
    "reward_to_share_landmark_differentiated",
    "reward_to_share_landmark_sparse",
    "reward_to_oppose_landmark",
)
_WEIGHTED_REWARD_TYPES = (
    "reward_to_share_landmark_differentiated",
    "reward_to_share_landmark_sparse",
)
_AGENT_COLORS = (
    Color.BLUE,
    Color.RED,
    Color.GREEN,
    Color.ORANGE,
    Color.PINK,
    Color.PURPLE,
)
_LANDMARK_BASE_COLOR = (0.45, 0.95, 0.45)
_LANDMARK_FADED_COLOR = (0.95, 0.95, 0.95)
# Agents count as being on top of each other within this distance of the
# rendezvous centroid in the dense rewards.
_COHESION_OFFSET = 0.1
_MIN_COLLISION_DISTANCE = 0.05
_MAX_SPAWN_RESAMPLES = 10


@dataclasses.dataclass(frozen=True)
class Region:
    """Axis-aligned rectangle; agents spawn uniformly inside it."""

    x: Tuple[float, float]
    y: Tuple[float, float]


@dataclasses.dataclass(frozen=True)
class Wall:
    """A static box obstacle centered at ``pos``, rotated by ``orientation``."""

    pos: Tuple[float, float]
    length: float
    width: float = 0.1
    orientation: float = 0.0


# One entry per agent: a region, or a list of candidate regions drawn uniformly.
SpawnEntry = Union[Region, Sequence[Region]]


@dataclasses.dataclass(frozen=True)
class RendezvousLayout:
    """Static description of the arena.

    ``agent_spawn_regions`` has either one entry, shared by all agents (and
    when it lists several regions, all agents spawn in the same one), or one
    entry per agent, each picking its candidate region independently.
    """

    landmark_positions: Sequence[Tuple[float, float]]
    agent_spawn_regions: Sequence[SpawnEntry]
    walls: Sequence[Wall] = ()


# Layout objects are checked by duck typing: ``make_env`` loads this module
# from its file, so its classes differ from those of ``vmas.scenarios.rendezvous``.
def _as_region(region: Union[Region, dict]) -> Region:
    if isinstance(region, dict):
        return Region(x=tuple(region["x"]), y=tuple(region["y"]))
    return region


def _as_spawn_entry(entry) -> List[Region]:
    regions = list(entry) if isinstance(entry, (list, tuple)) else [entry]
    if not regions:
        raise ValueError("Each agent_spawn_regions entry needs at least one region.")
    return [_as_region(r) for r in regions]


def _as_wall(wall: Union[Wall, dict]) -> Wall:
    return Wall(**wall) if isinstance(wall, dict) else wall


def _ring(num_landmarks: int, radius: float) -> List[Tuple[float, float]]:
    return [
        (
            radius * math.sin(2 * math.pi * i / num_landmarks),
            radius * math.cos(2 * math.pi * i / num_landmarks),
        )
        for i in range(num_landmarks)
    ]


def _square(half_side: float) -> List[Tuple[float, float]]:
    return [
        (half_side, half_side),
        (half_side, -half_side),
        (-half_side, -half_side),
        (-half_side, half_side),
    ]


def _line(x: float, num_landmarks: int) -> List[Tuple[float, float]]:
    return [(x, -1.0 + 2.0 * i / (num_landmarks - 1)) for i in range(num_landmarks)]


def _enclosure(half_side: float) -> List[Wall]:
    return [
        Wall(pos=(-half_side, 0.0), length=2 * half_side, orientation=math.pi / 2),
        Wall(pos=(half_side, 0.0), length=2 * half_side, orientation=math.pi / 2),
        Wall(pos=(0.0, -half_side), length=2 * half_side),
        Wall(pos=(0.0, half_side), length=2 * half_side),
    ]


_CENTER_REGION = Region(x=(-0.65, 0.65), y=(-0.65, 0.65))
_TRIANGLE_HALF_HEIGHT = math.sqrt(3) / 4

LAYOUTS: Dict[str, RendezvousLayout] = {
    "square": RendezvousLayout(
        landmark_positions=_square(0.75), agent_spawn_regions=[_CENTER_REGION]
    ),
    "double_square": RendezvousLayout(
        landmark_positions=_square(0.75) + _square(1.5),
        agent_spawn_regions=[Region(x=(-0.55, 0.55), y=(-0.55, 0.55))],
    ),
    "triangle": RendezvousLayout(
        landmark_positions=[
            (0.0, _TRIANGLE_HALF_HEIGHT),
            (-0.5, -_TRIANGLE_HALF_HEIGHT),
            (0.5, -_TRIANGLE_HALF_HEIGHT),
        ],
        agent_spawn_regions=[_CENTER_REGION],
    ),
    "hexagon": RendezvousLayout(
        landmark_positions=_ring(6, 1.25 * math.sqrt(2)),
        agent_spawn_regions=[_CENTER_REGION],
    ),
    "circle": RendezvousLayout(
        landmark_positions=_ring(8, 1.0), agent_spawn_regions=[_CENTER_REGION]
    ),
    # Agents start at fixed points, equidistant from the middle two landmarks.
    "line": RendezvousLayout(
        landmark_positions=_line(0.5, 4),
        agent_spawn_regions=[
            Region(x=(-0.2, -0.2), y=(0.0, 0.0)),
            Region(x=(0.2, 0.2), y=(0.0, 0.0)),
        ],
    ),
    # A wall splits the enclosure; agents start in the bottom half.
    "square_walled": RendezvousLayout(
        landmark_positions=_square(0.75),
        walls=_enclosure(1.0) + [Wall(pos=(0.0, 0.0), length=1.2)],
        agent_spawn_regions=[Region(x=(-0.65, 0.65), y=(-0.9, -0.15))],
    ),
    "line_walled": RendezvousLayout(
        landmark_positions=_line(0.5, 4),
        walls=_enclosure(1.0) + [Wall(pos=(0.0, 0.0), length=1.2)],
        agent_spawn_regions=[Region(x=(-0.65, 0.65), y=(-0.9, -0.15))],
    ),
    # Agents start in the top chamber; the landmarks lie past a central doorway.
    "square_chamber": RendezvousLayout(
        landmark_positions=[(0.7, -0.2), (-0.7, -0.2), (0.7, -0.75), (-0.7, -0.75)],
        walls=_enclosure(1.0)
        + [
            Wall(pos=(-0.65, 0.1), length=0.7),
            Wall(pos=(0.65, 0.1), length=0.7),
        ],
        agent_spawn_regions=[Region(x=(-0.85, 0.85), y=(0.25, 0.85))],
    ),
    # Landmarks inside and outside a box with a doorway in the middle of each
    # side; two of them are partly hidden behind extra walls.
    "box_scatter": RendezvousLayout(
        landmark_positions=[(0.9, 0.9), (-0.9, 0.9), (0.9, -0.9), (-0.9, -0.9)]
        + [(1.8, 0.0), (-1.8, 0.0), (0.0, 1.8), (0.0, -1.8), (1.8, 1.8)],
        walls=[
            Wall(pos=(-1.2, 0.7), length=1.0, orientation=math.pi / 2),
            Wall(pos=(-1.2, -0.7), length=1.0, orientation=math.pi / 2),
            Wall(pos=(1.2, 0.7), length=1.0, orientation=math.pi / 2),
            Wall(pos=(1.2, -0.7), length=1.0, orientation=math.pi / 2),
            Wall(pos=(0.7, 1.2), length=1.0),
            Wall(pos=(-0.7, 1.2), length=1.0),
            Wall(pos=(0.7, -1.2), length=1.0),
            Wall(pos=(-0.7, -1.2), length=1.0),
            Wall(pos=(0.9, 0.6), length=0.6),
            Wall(pos=(0.0, -1.5), length=0.6),
        ],
        agent_spawn_regions=[Region(x=(-2.0, 2.0), y=(-2.0, 2.0))],
    ),
}


def get_layout(
    layout: Union[str, RendezvousLayout] = "square",
    landmark_positions: Optional[Sequence[Tuple[float, float]]] = None,
    walls: Optional[Sequence[Union[Wall, dict]]] = None,
    agent_spawn_regions: Optional[Sequence] = None,
) -> RendezvousLayout:
    """Resolves a layout name (or layout) and applies field overrides.

    Walls and regions may be given as dicts, e.g. ``{"x": [0, 1], "y": [0, 1]}``.
    """
    if isinstance(layout, str):
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}; options: {list(LAYOUTS)}.")
        layout = LAYOUTS[layout]
    return RendezvousLayout(
        landmark_positions=[
            tuple(p)
            for p in (
                layout.landmark_positions
                if landmark_positions is None
                else landmark_positions
            )
        ],
        walls=[_as_wall(w) for w in (layout.walls if walls is None else walls)],
        agent_spawn_regions=[
            _as_spawn_entry(e)
            for e in (
                layout.agent_spawn_regions
                if agent_spawn_regions is None
                else agent_spawn_regions
            )
        ],
    )


def landmark_color(value: float, max_value: float) -> Tuple[float, float, float]:
    """Fades from white (value 0) to green (``max_value``)."""
    ratio = value / max_value if max_value > 0 else 0.0
    return tuple(
        base * ratio + faded * (1 - ratio)
        for base, faded in zip(_LANDMARK_BASE_COLOR, _LANDMARK_FADED_COLOR)
    )


def _cohesion_cost(agent_positions: torch.Tensor) -> torch.Tensor:
    """Mean squashed distance of agents to their centroid, ``[batch]``."""
    centroid = agent_positions.mean(dim=1, keepdim=True)
    dists = torch.linalg.vector_norm(agent_positions - centroid, dim=-1)
    return torch.tanh((dists - _COHESION_OFFSET).abs()).mean(dim=1)


def dense_share_reward(
    agent_positions: torch.Tensor, landmark_positions: torch.Tensor
) -> torch.Tensor:
    """Pulls agents together and their centroid to the nearest landmark.

    Positions are ``[batch, num_agents, 2]`` and ``[batch, num_landmarks, 2]``.
    """
    centroid = agent_positions.mean(dim=1, keepdim=True)
    centroid_to_landmark = torch.linalg.vector_norm(
        landmark_positions - centroid, dim=-1
    ).amin(dim=1)
    return -_cohesion_cost(agent_positions) - torch.tanh(centroid_to_landmark)


def dense_share_differentiated_reward(
    agent_positions: torch.Tensor,
    landmark_positions: torch.Tensor,
    landmark_values: torch.Tensor,
) -> torch.Tensor:
    """As :func:`dense_share_reward`, with landmark proximity weighted by value."""
    centroid = agent_positions.mean(dim=1, keepdim=True)
    proximity = 1.0 - torch.tanh(
        torch.linalg.vector_norm(landmark_positions - centroid, dim=-1)
    )
    best = (proximity * landmark_values).amax(dim=1)
    # Keeps the cohesion penalty above any gain from parking the centroid
    # between agents that stay apart.
    cohesion_scale = landmark_values.max().clamp(min=1.0)
    return best - cohesion_scale * _cohesion_cost(agent_positions)


def sparse_share_reward(
    agent_positions: torch.Tensor,
    landmark_positions: torch.Tensor,
    landmark_values: torch.Tensor,
    landmark_radius: float,
    step_penalty: float = -0.001,
    miscoordination_penalty: float = -0.01,
) -> torch.Tensor:
    """The value of the landmark all agents are on, if any.

    Otherwise ``step_penalty``, or ``miscoordination_penalty`` when every agent
    is on some landmark but not the same one.
    """
    dists = torch.linalg.vector_norm(
        agent_positions.unsqueeze(2) - landmark_positions.unsqueeze(1), dim=-1
    )  # [batch, num_agents, num_landmarks]
    in_landmark = dists <= landmark_radius
    all_in_landmark = in_landmark.all(dim=1)
    shared = all_in_landmark.any(dim=1)
    rew = (all_in_landmark.float() * landmark_values).amax(dim=1)
    rew = torch.where(shared, rew, torch.full_like(rew, step_penalty))
    miscoordinated = in_landmark.any(dim=2).all(dim=1) & ~shared
    return torch.where(
        miscoordinated, torch.full_like(rew, miscoordination_penalty), rew
    )


def dense_oppose_reward(
    agent_positions: torch.Tensor, landmark_positions: torch.Tensor
) -> torch.Tensor:
    """Two agents each reach a landmark, as far apart from each other as possible."""
    dists = torch.linalg.vector_norm(
        agent_positions.unsqueeze(2) - landmark_positions.unsqueeze(1), dim=-1
    )
    min_dists, closest = dists.min(dim=2)  # [batch, num_agents]
    proximity = (1.0 - torch.tanh(min_dists)).mean(dim=1)
    rows = torch.arange(agent_positions.shape[0], device=agent_positions.device)
    separation = torch.linalg.vector_norm(
        landmark_positions[rows, closest[:, 0]]
        - landmark_positions[rows, closest[:, 1]],
        dim=-1,
    )
    return proximity + torch.tanh(separation) - 1.0


def _sample_in_regions(
    regions: List[Region], region_idx: torch.Tensor, device: torch.device
) -> torch.Tensor:
    low = torch.tensor(
        [[r.x[0], r.y[0]] for r in regions], device=device, dtype=torch.float32
    )[region_idx]
    high = torch.tensor(
        [[r.x[1], r.y[1]] for r in regions], device=device, dtype=torch.float32
    )[region_idx]
    return low + (high - low) * torch.rand_like(low)


class Scenario(BaseScenario):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        n_agents = kwargs.pop("n_agents", 2)
        self.layout = get_layout(
            kwargs.pop("layout", "square"),
            landmark_positions=kwargs.pop("landmark_positions", None),
            walls=kwargs.pop("walls", None),
            agent_spawn_regions=kwargs.pop("agent_spawn_regions", None),
        )
        self.agent_radius = kwargs.pop("agent_radius", 0.08)
        self.landmark_radius = kwargs.pop("landmark_radius", 0.25)
        self.min_spawn_distance = kwargs.pop(
            "min_spawn_distance", 2 * self.agent_radius + 0.02
        )
        self.reward_type = kwargs.pop("reward_type", "reward_to_share_landmark")
        # Per-landmark weights, as a list or a {landmark index: value} dict
        # (missing entries are 1); used by the differentiated and sparse rewards.
        landmark_values = kwargs.pop("landmark_values", None)
        self.cost_per_collision = kwargs.pop("cost_per_collision", 0.0)
        self.energy_reward_coeff = kwargs.pop("energy_reward_coeff", 0.0)

        self.observe_partner_position = kwargs.pop("observe_partner_position", True)
        self.observe_partner_velocity = kwargs.pop("observe_partner_velocity", False)
        self.observe_closest_landmark = kwargs.pop("observe_closest_landmark", False)
        self.observe_partners_closest_landmark = kwargs.pop(
            "observe_partners_closest_landmark", False
        )
        self.observe_partners_closest_landmark_distance = kwargs.pop(
            "observe_partners_closest_landmark_distance", False
        )
        ScenarioUtils.check_kwargs_consumed(kwargs)

        if n_agents < 2:
            raise ValueError("Rendezvous needs at least 2 agents.")
        if self.reward_type not in REWARD_TYPES:
            raise ValueError(
                f"Unknown reward_type {self.reward_type!r}; options: {REWARD_TYPES}."
            )
        if self.reward_type == "reward_to_oppose_landmark" and n_agents != 2:
            raise ValueError("reward_to_oppose_landmark needs 2 agents.")
        if self.cost_per_collision > 0:
            raise ValueError("cost_per_collision must be non-positive.")
        if self.energy_reward_coeff < 0:
            raise ValueError("energy_reward_coeff must be non-negative.")
        if (
            self.observe_partners_closest_landmark_distance
            and not self.observe_partners_closest_landmark
        ):
            raise ValueError(
                "observe_partners_closest_landmark_distance needs "
                "observe_partners_closest_landmark."
            )

        num_entries = len(self.layout.agent_spawn_regions)
        if num_entries not in (1, n_agents):
            raise ValueError(
                f"agent_spawn_regions has {num_entries} entries; expected 1 "
                f"(shared by all agents) or {n_agents} (one per agent)."
            )
        # A single entry means all agents draw the same region in each env.
        self.shared_spawn_region = num_entries == 1
        self.spawn_regions = (
            list(self.layout.agent_spawn_regions) * n_agents
            if self.shared_spawn_region
            else list(self.layout.agent_spawn_regions)
        )

        num_landmarks = len(self.layout.landmark_positions)
        if isinstance(landmark_values, dict):
            landmark_values = [
                landmark_values.get(i, 1.0) for i in range(num_landmarks)
            ]
        elif landmark_values is None:
            landmark_values = [1.0] * num_landmarks
        if len(landmark_values) != num_landmarks:
            raise ValueError(
                f"landmark_values has {len(landmark_values)} entries for "
                f"{num_landmarks} landmarks."
            )
        self.landmark_values = torch.tensor(
            landmark_values, device=device, dtype=torch.float32
        )
        self.landmark_positions = torch.tensor(
            self.layout.landmark_positions, device=device, dtype=torch.float32
        )

        world = World(batch_dim=batch_dim, device=device, collision_force=25)
        for i in range(n_agents):
            world.add_agent(
                Agent(
                    name=f"agent_{i}",
                    collide=True,
                    shape=Sphere(radius=self.agent_radius),
                    color=_AGENT_COLORS[i % len(_AGENT_COLORS)],
                    render_action=True,
                    mass=0.5,
                    f_range=1.0,
                )
            )

        weighted = self.reward_type in _WEIGHTED_REWARD_TYPES
        max_value = max(landmark_values)
        self.landmarks = []
        for i, value in enumerate(landmark_values):
            landmark = Landmark(
                name=f"landmark_{i}",
                collide=False,
                shape=Sphere(radius=self.landmark_radius),
                color=landmark_color(value, max_value)
                if weighted
                else Color.LIGHT_GREEN,
            )
            world.add_landmark(landmark)
            self.landmarks.append(landmark)

        self.walls = []
        for i, spec in enumerate(self.layout.walls):
            wall = Landmark(
                name=f"wall_{i}",
                collide=True,
                shape=Box(length=spec.length, width=spec.width),
                color=Color.BLACK,
            )
            world.add_landmark(wall)
            self.walls.append(wall)

        return world

    def reset_world_at(self, env_index: Optional[int] = None):
        device = self.world.device
        batch_size = 1 if env_index is not None else self.world.batch_dim
        shared_idx = torch.randint(
            len(self.spawn_regions[0]), (batch_size,), device=device
        )

        positions = []
        for regions in self.spawn_regions:
            region_idx = (
                shared_idx
                if self.shared_spawn_region
                else torch.randint(len(regions), (batch_size,), device=device)
            )
            pos = _sample_in_regions(regions, region_idx, device)
            positions.append(self._separate(pos, positions, regions, region_idx))

        for agent, pos in zip(self.world.agents, positions):
            agent.set_pos(pos, batch_index=env_index)
        for landmark, pos in zip(self.landmarks, self.landmark_positions):
            landmark.set_pos(pos.expand(batch_size, -1).clone(), batch_index=env_index)
        for wall, spec in zip(self.walls, self.layout.walls):
            wall.set_pos(
                torch.tensor(spec.pos, device=device, dtype=torch.float32)
                .expand(batch_size, -1)
                .clone(),
                batch_index=env_index,
            )
            wall.set_rot(
                torch.full((batch_size, 1), spec.orientation, device=device),
                batch_index=env_index,
            )

    def _separate(
        self,
        pos: torch.Tensor,
        earlier: List[torch.Tensor],
        regions: List[Region],
        region_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Resamples ``pos`` until it clears earlier agents by ``min_spawn_distance``.

        Positions still too close afterwards are pushed out from the nearest
        earlier agent.
        """
        if not earlier:
            return pos
        earlier_pos = torch.stack(earlier, dim=1)

        def nearest(p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            dists = torch.linalg.vector_norm(earlier_pos - p.unsqueeze(1), dim=-1)
            dist, idx = dists.min(dim=1)
            return dist, earlier_pos[torch.arange(p.shape[0], device=p.device), idx]

        for _ in range(_MAX_SPAWN_RESAMPLES):
            dist, _ = nearest(pos)
            violating = dist < self.min_spawn_distance
            if not violating.any():
                return pos
            pos = torch.where(
                violating.unsqueeze(-1),
                _sample_in_regions(regions, region_idx, self.world.device),
                pos,
            )

        dist, other = nearest(pos)
        violating = (dist < self.min_spawn_distance).unsqueeze(-1)
        delta = pos - other
        direction = torch.where(
            (dist < 1e-6).unsqueeze(-1),
            torch.tensor([1.0, 0.0], device=pos.device),
            delta / dist.clamp(min=1e-6).unsqueeze(-1),
        )
        return torch.where(violating, other + direction * self.min_spawn_distance, pos)

    def _agent_positions(self) -> torch.Tensor:
        return torch.stack([a.state.pos for a in self.world.agents], dim=1)

    def _landmark_positions(self) -> torch.Tensor:
        return torch.stack([lm.state.pos for lm in self.landmarks], dim=1)

    def reward(self, agent: Agent):
        if agent != self.world.agents[0]:
            return self.rew

        agent_pos = self._agent_positions()
        landmark_pos = self._landmark_positions()
        if self.reward_type == "reward_to_share_landmark":
            self.rew = dense_share_reward(agent_pos, landmark_pos)
        elif self.reward_type == "reward_to_share_landmark_differentiated":
            self.rew = dense_share_differentiated_reward(
                agent_pos, landmark_pos, self.landmark_values
            )
        elif self.reward_type == "reward_to_share_landmark_sparse":
            self.rew = sparse_share_reward(
                agent_pos, landmark_pos, self.landmark_values, self.landmark_radius
            )
        else:
            self.rew = dense_oppose_reward(agent_pos, landmark_pos)

        if self.cost_per_collision < 0:
            for other in self.world.agents[1:]:
                colliding = (
                    self.world.get_distance(agent, other) <= _MIN_COLLISION_DISTANCE
                )
                self.rew = self.rew + colliding.float() * self.cost_per_collision

        if self.energy_reward_coeff > 0:
            energy = torch.stack(
                [
                    torch.linalg.vector_norm(a.action.u, dim=-1)
                    / math.sqrt(self.world.dim_p * a.f_range**2)
                    for a in self.world.agents
                ],
                dim=1,
            ).sum(dim=-1)
            self.rew = self.rew - self.energy_reward_coeff * energy

        return self.rew

    def _closest_landmark(self, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dists = torch.linalg.vector_norm(
            self._landmark_positions() - pos.unsqueeze(1), dim=-1
        )
        dist, idx = dists.min(dim=-1)
        return dist, idx

    def observation(self, agent: Agent):
        partners = [a for a in self.world.agents if a != agent]
        num_landmarks = len(self.landmarks)
        obs = [
            agent.state.pos,
            agent.state.vel,
            *(lm.state.pos - agent.state.pos for lm in self.landmarks),
        ]
        if self.observe_closest_landmark:
            _, idx = self._closest_landmark(agent.state.pos)
            obs.append(torch.nn.functional.one_hot(idx, num_landmarks).float())
        if self.observe_partners_closest_landmark:
            for partner in partners:
                dist, idx = self._closest_landmark(partner.state.pos)
                obs.append(torch.nn.functional.one_hot(idx, num_landmarks).float())
                if self.observe_partners_closest_landmark_distance:
                    obs.append(dist.unsqueeze(-1))
        if self.observe_partner_position:
            obs.extend(p.state.pos - agent.state.pos for p in partners)
        if self.observe_partner_velocity:
            obs.extend(p.state.vel for p in partners)
        return torch.cat(obs, dim=-1)


if __name__ == "__main__":
    render_interactively(
        __file__,
        control_two_agents=True,
        layout="square",
        reward_type="reward_to_share_landmark_sparse",
    )
