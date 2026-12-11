#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

"""Multi-agent push: agents push a heavy, rotatable box to a goal pose.

Unlike ``transport``, the package is a rotatable box and the goal fixes both its
position and its yaw, so agents must coordinate where they push: off-center
pushes turn the package, and a single agent is too weak to move it quickly.
Static obstacles may block the direct route.

Each episode is drawn from a :class:`PushLayout`, which gives the regions that
the package start pose, the goal pose, the agents and the obstacles are sampled
from. Pass ``layouts`` as a layout, a name from :data:`LAYOUTS`, a dict of
:class:`PushLayout` fields, or a list mixing these (each env draws one per
reset, uniformly). The ``translation_layout``, ``rotation_layout`` and
``obstacle_layout`` helpers build parametrised layouts of each family.
"""

import dataclasses
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from vmas import render_interactively
from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
from vmas.simulator.dynamics.diff_drive import DiffDrive
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color, ScenarioUtils

OBSTACLE_SHAPES = ("box", "circle")
AGENT_SPAWNS = ("layout", "around")
DEFAULT_PACKAGE_LENGTH = 0.6
DEFAULT_PACKAGE_WIDTH = 0.2
DEFAULT_AGENT_RADIUS = 0.03
DEFAULT_OBSTACLE_SIZE = 0.3
_SPAWN_MARGIN = 0.02
_MAX_SPAWN_RESAMPLES = 100


@dataclasses.dataclass(frozen=True)
class Region:
    """Axis-aligned rectangle that a position is drawn uniformly from."""

    x: Tuple[float, float]
    y: Tuple[float, float]


@dataclasses.dataclass(frozen=True)
class PoseRegion:
    """A :class:`Region` plus a yaw range, in radians."""

    x: Tuple[float, float]
    y: Tuple[float, float]
    rot: Tuple[float, float] = (0.0, 0.0)


@dataclasses.dataclass(frozen=True)
class PushLayout:
    """Where an episode's package, goal, agents and obstacles are sampled from.

    ``agent_start`` has one region shared by all agents or one per agent.
    ``obstacles`` holds one region per obstacle center; obstacles are
    axis-aligned squares (or circles) of side ``obstacle_size``, the scenario
    default when None. With ``agents_follow_package``, agent regions are
    shifted by the package's offset from the center of its start region.
    """

    package_start: PoseRegion
    package_goal: PoseRegion
    agent_start: Sequence[Region]
    obstacles: Sequence[Region] = ()
    obstacle_size: Optional[float] = None
    agents_follow_package: bool = False


def _around(
    center: Tuple[float, float], half_extent: Union[float, Tuple[float, float]]
) -> Region:
    half_x, half_y = (
        (half_extent, half_extent)
        if isinstance(half_extent, (int, float))
        else half_extent
    )
    return Region(
        x=(center[0] - half_x, center[0] + half_x),
        y=(center[1] - half_y, center[1] + half_y),
    )


def _pose_around(
    center: Tuple[float, float],
    half_extent: Union[float, Tuple[float, float]],
    rot: Tuple[float, float] = (0.0, 0.0),
) -> PoseRegion:
    region = _around(center, half_extent)
    return PoseRegion(x=region.x, y=region.y, rot=rot)


DIRECTIONS: Dict[str, Tuple[float, float]] = {
    "e": (1.0, 0.0),
    "w": (-1.0, 0.0),
    "n": (0.0, 1.0),
    "s": (0.0, -1.0),
    "ne": (math.sqrt(0.5), math.sqrt(0.5)),
    "nw": (-math.sqrt(0.5), math.sqrt(0.5)),
    "se": (math.sqrt(0.5), -math.sqrt(0.5)),
    "sw": (-math.sqrt(0.5), -math.sqrt(0.5)),
}
_ARENA_HALF = 1.0
_FREE_REGION = Region(x=(-_ARENA_HALF, _ARENA_HALF), y=(-_ARENA_HALF, _ARENA_HALF))
_PACKAGE_JITTER = 0.05
_AGENT_JITTER = 0.1
_AGENT_CLEARANCE = 0.05


def translation_layout(
    direction: Tuple[float, float],
    package_offset: float = 0.4,
    agent_offset: float = 0.75,
    goal_rot: float = 0.0,
    free_agents: bool = False,
    package_half: Tuple[float, float] = (
        DEFAULT_PACKAGE_LENGTH / 2,
        DEFAULT_PACKAGE_WIDTH / 2,
    ),
) -> PushLayout:
    """Push the package along the unit vector ``direction`` through the center.

    The package starts ``package_offset`` behind the center (at yaw 0) and the
    goal lies as far ahead, at yaw ``goal_rot``. Agents start behind the
    package, or anywhere with ``free_agents``. The offsets are capped so the
    agent region clears a package of half extents ``package_half`` and stays
    in the arena.
    """
    dx, dy = direction
    package_extent = abs(dx) * package_half[0] + abs(dy) * package_half[1]
    clear_offset = (
        package_offset
        + _PACKAGE_JITTER
        + package_extent
        + _AGENT_CLEARANCE
        + _AGENT_JITTER
    )
    agent_offset = min(max(agent_offset, clear_offset), _ARENA_HALF - _AGENT_JITTER)
    package_offset = min(
        package_offset,
        agent_offset
        - _AGENT_JITTER
        - _AGENT_CLEARANCE
        - _PACKAGE_JITTER
        - package_extent,
    )
    agent_region = _around((-agent_offset * dx, -agent_offset * dy), _AGENT_JITTER)
    return PushLayout(
        package_start=_pose_around(
            (-package_offset * dx, -package_offset * dy), _PACKAGE_JITTER
        ),
        package_goal=_pose_around(
            (package_offset * dx, package_offset * dy),
            _PACKAGE_JITTER,
            (goal_rot, goal_rot),
        ),
        agent_start=[_FREE_REGION if free_agents else agent_region],
    )


_ROTATION_AGENT_INSET = 0.05
_ROTATION_AGENT_GAP = 0.07
_ROTATION_AGENT_JITTER = 0.04
_ROTATION_FREE_AGENT_HALF = 0.6


def rotation_layout(
    degrees: float,
    ccw: bool,
    free_agents: bool = False,
    package_half: Tuple[float, float] = (
        DEFAULT_PACKAGE_LENGTH / 2,
        DEFAULT_PACKAGE_WIDTH / 2,
    ),
    agent_radius: float = DEFAULT_AGENT_RADIUS,
) -> PushLayout:
    """Turn the package in place by ``degrees``, counterclockwise if ``ccw``.

    Two agents start beside opposite ends of the package, on the sides that
    turn it the right way, or anywhere near it with ``free_agents``.
    """
    target = math.radians(degrees) * (1.0 if ccw else -1.0)
    side = -1.0 if ccw else 1.0
    agent_x = package_half[0] - _ROTATION_AGENT_INSET
    agent_y = package_half[1] + agent_radius + _ROTATION_AGENT_GAP
    package = _pose_around((0.0, 0.0), _PACKAGE_JITTER)
    agent_start = (
        [_around((0.0, 0.0), _ROTATION_FREE_AGENT_HALF)]
        if free_agents
        else [
            _around((agent_x, side * agent_y), _ROTATION_AGENT_JITTER),
            _around((-agent_x, -side * agent_y), _ROTATION_AGENT_JITTER),
        ]
    )
    return PushLayout(
        package_start=package,
        package_goal=dataclasses.replace(package, rot=(target, target)),
        agent_start=agent_start,
    )


_OBSTACLE_PACKAGE_JITTER = 0.03
_OBSTACLE_AGENT_OFFSET = 0.93
_OBSTACLE_AGENT_JITTER = 0.04


def obstacle_layout(
    direction: Tuple[float, float],
    obstacle_centers: Sequence[Tuple[float, float]],
    package_rot: float = 0.0,
    goal_rot: Optional[float] = None,
    package_offset: float = 0.5,
    goal_offset: float = 0.5,
    lateral: float = 0.0,
    start_half_extent: Optional[Tuple[float, float]] = None,
    start_rot_half: float = 0.0,
    obstacle_size: float = DEFAULT_OBSTACLE_SIZE,
    obstacle_jitter: float = 0.02,
    agent_offset: float = _OBSTACLE_AGENT_OFFSET,
    agent_half_extent: Tuple[float, float] = (
        _OBSTACLE_AGENT_JITTER,
        _OBSTACLE_AGENT_JITTER,
    ),
) -> PushLayout:
    """Push the package along ``direction`` past obstacles near ``obstacle_centers``.

    The package starts ``package_offset`` behind the center at yaw
    ``package_rot`` (+- ``start_rot_half``) and ends ``goal_offset`` ahead at
    ``goal_rot`` (``package_rot`` when None); ``lateral`` shifts both to the
    left of ``direction``. ``start_half_extent`` widens the start region, and
    then agents follow the package. Agents start ``agent_offset`` behind the
    center.
    """
    dx, dy = direction
    shift_x, shift_y = -dy * lateral, dx * lateral
    start_rot = (package_rot - start_rot_half, package_rot + start_rot_half)
    goal_yaw = package_rot if goal_rot is None else goal_rot
    start_center = (-package_offset * dx + shift_x, -package_offset * dy + shift_y)
    return PushLayout(
        package_start=_pose_around(
            start_center,
            _OBSTACLE_PACKAGE_JITTER
            if start_half_extent is None
            else start_half_extent,
            start_rot,
        ),
        package_goal=_pose_around(
            (goal_offset * dx + shift_x, goal_offset * dy + shift_y),
            _OBSTACLE_PACKAGE_JITTER,
            (goal_yaw, goal_yaw),
        ),
        agent_start=[
            _around(
                (-agent_offset * dx + shift_x, -agent_offset * dy + shift_y),
                agent_half_extent,
            )
        ],
        obstacles=[_around(c, obstacle_jitter) for c in obstacle_centers],
        obstacle_size=obstacle_size,
        agents_follow_package=start_half_extent is not None,
    )


_CARDINALS = ("e", "w", "n", "s")
_PAIR_OFFSET = 0.45
_PAIR_E = ((0.0, _PAIR_OFFSET), (0.0, -_PAIR_OFFSET))
_FREE_NEAR_HALF = 0.4

LAYOUTS: Dict[str, PushLayout] = {
    # Package anywhere, goal near (0.5, 0) at any yaw.
    "free": PushLayout(
        package_start=PoseRegion(x=_FREE_REGION.x, y=_FREE_REGION.y),
        package_goal=_pose_around((0.5, 0.0), 0.03, (0.0, math.pi)),
        agent_start=[_FREE_REGION],
    ),
    # Free poses, translation only.
    "free_trans_only": PushLayout(
        package_start=PoseRegion(x=_FREE_REGION.x, y=_FREE_REGION.y),
        package_goal=PoseRegion(x=_FREE_REGION.x, y=_FREE_REGION.y),
        agent_start=[_FREE_REGION],
    ),
    # Free poses in a smaller arena.
    "free_near": PushLayout(
        package_start=_pose_around((0.0, 0.0), _FREE_NEAR_HALF),
        package_goal=_pose_around((0.0, 0.0), _FREE_NEAR_HALF, (0.0, math.pi)),
        agent_start=[_around((0.0, 0.0), _FREE_NEAR_HALF)],
    ),
    **{
        f"translate_{name}": translation_layout(direction)
        for name, direction in DIRECTIONS.items()
    },
    **{
        f"translate_far_{name}": translation_layout(
            DIRECTIONS[name], package_offset=0.6, agent_offset=0.9
        )
        for name in _CARDINALS
    },
    **{
        f"approach_{name}": translation_layout(DIRECTIONS[name], free_agents=True)
        for name in _CARDINALS
    },
    **{
        f"transrot_{name}_{'ccw' if ccw else 'cw'}_{degrees}": translation_layout(
            DIRECTIONS[name], goal_rot=math.radians(degrees) * (1 if ccw else -1)
        )
        for name in _CARDINALS
        for degrees in (45, 90)
        for ccw in (True, False)
    },
    **{
        f"rotate_{'ccw' if ccw else 'cw'}_{degrees}": rotation_layout(degrees, ccw)
        for degrees in (45, 90, 135)
        for ccw in (True, False)
    },
    **{
        f"rotate_free_agents_{'ccw' if ccw else 'cw'}_{degrees}": rotation_layout(
            degrees, ccw, free_agents=True
        )
        for degrees in (45, 90, 135)
        for ccw in (True, False)
    },
    # Three routes: between the obstacles, above, or below.
    "obstacles_two_e": obstacle_layout((1.0, 0.0), _PAIR_E),
    # As above from a wider start region with yaw +-45 degrees.
    "obstacles_two_e_wide": obstacle_layout(
        (1.0, 0.0),
        _PAIR_E,
        package_offset=0.625,
        start_half_extent=(0.075, 0.2),
        start_rot_half=math.pi / 4,
        agent_offset=_OBSTACLE_AGENT_OFFSET + 0.125,
    ),
    # Ends turned a quarter, past the obstacles so pushers can get around it.
    "obstacles_two_e_rot_90": obstacle_layout(
        (1.0, 0.0), _PAIR_E, goal_rot=math.pi / 2, goal_offset=0.62
    ),
    # The package's long side runs along the direction of travel.
    "obstacles_two_n": obstacle_layout(
        (0.0, 1.0),
        ((_PAIR_OFFSET, 0.0), (-_PAIR_OFFSET, 0.0)),
        package_rot=math.pi / 2,
    ),
    # Translation only, above or below a single obstacle.
    "single_obs_t": obstacle_layout(
        (1.0, 0.0),
        ((0.0, 0.0),),
        package_offset=0.7,
        goal_offset=0.7,
        start_half_extent=(_OBSTACLE_PACKAGE_JITTER, 0.05),
    ),
    # As above, starting a quarter turn (+-22.5 degrees) from the goal yaw.
    "single_obs_tr": obstacle_layout(
        (1.0, 0.0),
        ((0.0, 0.0),),
        package_rot=math.pi / 2,
        goal_rot=0.0,
        package_offset=0.65,
        goal_offset=0.65,
        start_half_extent=(0.03, 0.3),
        start_rot_half=math.pi / 8,
    ),
    # No obstacles; the long side faces the push and the yaw is nearly right.
    "free_t": obstacle_layout(
        (1.0, 0.0),
        (),
        package_rot=math.pi / 2,
        goal_offset=0.4,
        start_half_extent=(_OBSTACLE_PACKAGE_JITTER, 0.3),
        start_rot_half=0.15,
        agent_offset=_OBSTACLE_AGENT_OFFSET - 0.18,
        agent_half_extent=(0.04, 0.2),
    ),
    # No obstacles, start yaw up to 45 degrees off the goal yaw.
    "free_tr": obstacle_layout(
        (1.0, 0.0),
        (),
        goal_offset=0.3,
        start_half_extent=(_OBSTACLE_PACKAGE_JITTER, 0.05),
        start_rot_half=math.pi / 4,
    ),
    # Three gaps between two small obstacles and the walls; the narrowest only
    # fits the package turned a quarter, which the goal also requires.
    "obstacles_gap_turn_n": obstacle_layout(
        (0.0, 1.0),
        ((-0.55, 0.0), (0.25, 0.0)),
        goal_rot=math.pi / 2,
        package_offset=0.66,
        goal_offset=0.66,
        lateral=0.1,
        start_half_extent=(0.75, 0.15),
        start_rot_half=0.6,
        obstacle_size=0.1,
        obstacle_jitter=0.01,
    ),
    # As above with the goal behind the right obstacle; the start decides
    # between the middle and the right gap.
    "obstacles_gap_choice_n": obstacle_layout(
        (0.0, 1.0),
        ((-0.64, 0.0), (0.24, 0.0)),
        goal_rot=math.pi / 2,
        package_offset=0.66,
        goal_offset=0.66,
        lateral=-0.24,
        start_half_extent=(0.42, 0.1),
        obstacle_size=0.1,
        obstacle_jitter=0.01,
    ),
}

DEFAULT_LAYOUTS = (
    "free",
    "translate_e",
    "translate_n",
    "translate_ne",
    "approach_w",
    "approach_s",
    "translate_far_e",
    "translate_far_w",
    "translate_far_n",
    "translate_far_s",
    "transrot_e_cw_45",
    "transrot_w_ccw_45",
    "transrot_n_cw_90",
    "transrot_s_ccw_90",
    "rotate_cw_45",
    "rotate_cw_90",
    "rotate_free_agents_cw_135",
)

LayoutSpec = Union[str, PushLayout, dict]


# Layout objects are checked by duck typing: ``make_env`` loads this module
# from its file, so its classes differ from those of
# ``vmas.scenarios.multi_agent_push``.
def _as_region(region: Union[Region, dict]) -> Region:
    if isinstance(region, dict):
        return Region(x=tuple(region["x"]), y=tuple(region["y"]))
    return region


def _as_pose_region(region: Union[PoseRegion, dict]) -> PoseRegion:
    if isinstance(region, dict):
        return PoseRegion(
            x=tuple(region["x"]),
            y=tuple(region["y"]),
            rot=tuple(region.get("rot", (0.0, 0.0))),
        )
    return region


def get_layout(layout: LayoutSpec) -> PushLayout:
    """Resolves a layout name or a dict of :class:`PushLayout` fields.

    Dict regions may themselves be dicts, e.g. ``{"x": [0, 1], "y": [0, 1]}``.
    """
    if isinstance(layout, str):
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}; options: {list(LAYOUTS)}.")
        return LAYOUTS[layout]
    if not isinstance(layout, dict):
        return layout
    fields = dict(layout)
    fields["package_start"] = _as_pose_region(fields["package_start"])
    fields["package_goal"] = _as_pose_region(fields["package_goal"])
    fields["agent_start"] = [_as_region(r) for r in fields["agent_start"]]
    fields["obstacles"] = [_as_region(r) for r in fields.get("obstacles", ())]
    return PushLayout(**fields)


def to_package_frame(vec: torch.Tensor, package_rot: torch.Tensor) -> torch.Tensor:
    """Rotates ``vec`` ``[..., 2]`` into the frame of a body with yaw ``package_rot`` ``[..., 1]``."""
    cos, sin = torch.cos(package_rot), torch.sin(package_rot)
    return torch.cat(
        [
            cos * vec[..., 0:1] + sin * vec[..., 1:2],
            -sin * vec[..., 0:1] + cos * vec[..., 1:2],
        ],
        dim=-1,
    )


class Scenario(BaseScenario):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        n_agents = kwargs.pop("n_agents", 2)
        layouts = kwargs.pop("layouts", list(DEFAULT_LAYOUTS))
        if not isinstance(layouts, (list, tuple)):
            layouts = [layouts]
        self.layouts = [get_layout(layout) for layout in layouts]
        self.package_length = kwargs.pop("package_length", DEFAULT_PACKAGE_LENGTH)
        self.package_width = kwargs.pop("package_width", DEFAULT_PACKAGE_WIDTH)
        self.package_mass = kwargs.pop("package_mass", 15)
        # Constant-magnitude torque resisting spin.
        self.package_angular_friction = kwargs.pop("package_angular_friction", 0.2)
        # Coulomb friction of the package (the world's when None): the force a
        # lone pusher has to overcome, which makes two pushers much faster.
        self.package_linear_friction = kwargs.pop("package_linear_friction", None)
        self.linear_friction = kwargs.pop("linear_friction", 0.01)
        self.agent_radius = kwargs.pop("agent_radius", DEFAULT_AGENT_RADIUS)
        self.agent_mass = kwargs.pop("agent_mass", 1.0)
        self.agent_u_multiplier = kwargs.pop("agent_u_multiplier", 0.75)
        # Differential-drive agents act with (forward velocity, yaw rate) and
        # observe their heading.
        self.diff_drive = kwargs.pop("diff_drive", False)
        self.diff_drive_u_multiplier = list(
            kwargs.pop("diff_drive_u_multiplier", [1.0, 1.0])
        )
        self.substeps = kwargs.pop("substeps", 5)
        # Overrides the layouts' obstacle size; a circle's diameter.
        obstacle_size = kwargs.pop("obstacle_size", None)
        self.obstacle_shape = kwargs.pop("obstacle_shape", "box")
        # "layout" spawns agents in the layout's regions; "around" on any side of
        # the package, ``agent_spawn_gap`` off its surface.
        self.agent_spawn = kwargs.pop("agent_spawn", "layout")
        self.agent_spawn_gap = tuple(kwargs.pop("agent_spawn_gap", (0.02, 0.3)))

        self.reward_shaping = kwargs.pop("reward_shaping", True)
        self.trans_shaping_factor = kwargs.pop("trans_shaping_factor", 100.0)
        self.rot_shaping_factor = kwargs.pop("rot_shaping_factor", 30.0)
        # Pull of agents toward the package surface; zero once in contact.
        self.approach_shaping_factor = kwargs.pop("approach_shaping_factor", 0.25)
        self.on_goal_reward = kwargs.pop("on_goal_reward", 10.0)
        self.on_goal_pos_tolerance = kwargs.pop("on_goal_pos_tolerance", 0.1)
        self.on_goal_rot_tolerance = kwargs.pop(
            "on_goal_rot_tolerance", math.radians(5.0)
        )
        self.terminate_on_goal = kwargs.pop("terminate_on_goal", False)

        self.observe_partner_position = kwargs.pop("observe_partner_position", True)
        self.observe_package_frame = kwargs.pop("observe_package_frame", True)
        ScenarioUtils.check_kwargs_consumed(kwargs)

        if not self.layouts:
            raise ValueError("layouts must not be empty.")
        if self.obstacle_shape not in OBSTACLE_SHAPES:
            raise ValueError(
                f"Unknown obstacle_shape {self.obstacle_shape!r}; options: {OBSTACLE_SHAPES}."
            )
        if self.agent_spawn not in AGENT_SPAWNS:
            raise ValueError(
                f"Unknown agent_spawn {self.agent_spawn!r}; options: {AGENT_SPAWNS}."
            )
        for layout in self.layouts:
            if len(layout.agent_start) not in (1, n_agents):
                raise ValueError(
                    f"agent_start needs 1 region (shared) or {n_agents} (one per "
                    f"agent), got {len(layout.agent_start)}."
                )
        if obstacle_size is None:
            sizes = {
                layout.obstacle_size or DEFAULT_OBSTACLE_SIZE
                for layout in self.layouts
                if layout.obstacles
            }
            if len(sizes) > 1:
                raise ValueError(
                    f"Layouts disagree on the obstacle size {sorted(sizes)}; "
                    "set obstacle_size."
                )
            obstacle_size = sizes.pop() if sizes else DEFAULT_OBSTACLE_SIZE
        self.obstacle_size = obstacle_size

        # Layouts with fewer obstacles park the spare ones outside the arena.
        self.num_obstacles = max(len(layout.obstacles) for layout in self.layouts)
        self.obstacle_active = torch.zeros(
            (batch_dim, self.num_obstacles), device=device, dtype=torch.bool
        )
        self.layout_idx = torch.zeros(batch_dim, device=device, dtype=torch.long)

        world_semidim = _ARENA_HALF
        self.play_semidim = (
            world_semidim
            + 2 * self.agent_radius
            + max(self.package_length, self.package_width)
        )
        self.obstacle_park_pos = torch.full(
            (2,), 3 * self.play_semidim, device=device, dtype=torch.float32
        )
        world = World(
            batch_dim,
            device,
            substeps=self.substeps,
            collision_force=500,
            linear_friction=self.linear_friction,
            x_semidim=self.play_semidim,
            y_semidim=self.play_semidim,
        )

        for i in range(n_agents):
            if self.diff_drive:
                agent = Agent(
                    name=f"agent_{i}",
                    shape=Sphere(self.agent_radius),
                    mass=self.agent_mass,
                    u_range=[1, 1],
                    u_multiplier=self.diff_drive_u_multiplier,
                    dynamics=DiffDrive(world, integration="rk4"),
                )
            else:
                agent = Agent(
                    name=f"agent_{i}",
                    shape=Sphere(self.agent_radius),
                    mass=self.agent_mass,
                    u_multiplier=self.agent_u_multiplier,
                )
            world.add_agent(agent)

        self.goal = Landmark(
            name="goal",
            collide=False,
            shape=Box(length=self.package_length, width=self.package_width),
            color=Color.LIGHT_GREEN,
        )
        world.add_landmark(self.goal)
        self.package = Landmark(
            name="package",
            collide=True,
            movable=True,
            rotatable=True,
            mass=self.package_mass,
            angular_friction=self.package_angular_friction,
            linear_friction=self.package_linear_friction,
            shape=Box(length=self.package_length, width=self.package_width),
            color=Color.RED,
        )
        world.add_landmark(self.package)

        self.obstacles = []
        for i in range(self.num_obstacles):
            obstacle = Landmark(
                name=f"obstacle_{i}",
                collide=True,
                shape=(
                    Sphere(radius=self.obstacle_size / 2)
                    if self.obstacle_shape == "circle"
                    else Box(length=self.obstacle_size, width=self.obstacle_size)
                ),
                color=Color.GRAY,
            )
            world.add_landmark(obstacle)
            self.obstacles.append(obstacle)
        return world

    def reset_world_at(self, env_index: Optional[int] = None):
        batch_size = 1 if env_index is not None else self.world.batch_dim
        layout_idx = torch.randint(
            0, len(self.layouts), (batch_size,), device=self.world.device
        )
        if env_index is None:
            self.layout_idx = layout_idx
        else:
            self.layout_idx[env_index] = layout_idx[0]

        self._sample_pose(
            self.goal, [lay.package_goal for lay in self.layouts], layout_idx, env_index
        )
        self._sample_pose(
            self.package,
            [lay.package_start for lay in self.layouts],
            layout_idx,
            env_index,
        )
        self._place_obstacles(layout_idx, env_index)

        for agent, pos in zip(
            self.world.agents, self._sample_agent_positions(layout_idx, env_index)
        ):
            agent.set_pos(pos, batch_index=env_index)
            if self.diff_drive:
                agent.set_rot(
                    (2 * torch.rand_like(pos[:, :1]) - 1) * math.pi,
                    batch_index=env_index,
                )

        self.package.on_goal = self._is_on_goal()
        if self.reward_shaping:
            shaping = self._shaping_potential()
            if env_index is None:
                self.package.global_shaping = shaping
            else:
                self.package.global_shaping[env_index] = shaping[env_index]

    def _sample_region(
        self, regions: Sequence[Union[Region, PoseRegion]], layout_idx: torch.Tensor
    ) -> torch.Tensor:
        """Draws one point per env from ``regions[layout_idx]``, ``[batch, 2]``."""
        low = torch.tensor(
            [[r.x[0], r.y[0]] for r in regions],
            device=self.world.device,
            dtype=torch.float32,
        )[layout_idx]
        high = torch.tensor(
            [[r.x[1], r.y[1]] for r in regions],
            device=self.world.device,
            dtype=torch.float32,
        )[layout_idx]
        return low + (high - low) * torch.rand_like(low)

    def _sample_pose(
        self,
        entity: Landmark,
        regions: Sequence[PoseRegion],
        layout_idx: torch.Tensor,
        env_index: Optional[int],
    ):
        pos = self._sample_region(regions, layout_idx)
        rot_bounds = torch.tensor(
            [r.rot for r in regions], device=self.world.device, dtype=torch.float32
        )[layout_idx]
        rot = rot_bounds[:, :1] + (rot_bounds[:, 1:] - rot_bounds[:, :1]) * torch.rand(
            (layout_idx.shape[0], 1), device=self.world.device
        )
        entity.set_pos(pos, batch_index=env_index)
        entity.set_rot(rot, batch_index=env_index)

    def _place_obstacles(self, layout_idx: torch.Tensor, env_index: Optional[int]):
        unused = Region(x=(0.0, 0.0), y=(0.0, 0.0))
        counts = torch.tensor(
            [len(lay.obstacles) for lay in self.layouts], device=self.world.device
        )[layout_idx]
        for slot, obstacle in enumerate(self.obstacles):
            pos = self._sample_region(
                [
                    lay.obstacles[slot] if slot < len(lay.obstacles) else unused
                    for lay in self.layouts
                ],
                layout_idx,
            )
            active = (slot < counts).unsqueeze(-1)
            obstacle.set_pos(
                torch.where(active, pos, self.obstacle_park_pos), batch_index=env_index
            )
            if env_index is None:
                self.obstacle_active[:, slot] = active.squeeze(-1)
            else:
                self.obstacle_active[env_index, slot] = active[0, 0]

    def _env_slice(self, env_index: Optional[int]) -> slice:
        return slice(None) if env_index is None else slice(env_index, env_index + 1)

    def _sample_agent_positions(
        self, layout_idx: torch.Tensor, env_index: Optional[int]
    ) -> List[torch.Tensor]:
        """Agent starts, resampled away from the package, obstacles and each other.

        Best effort: layouts that leave no free room keep their last sample.
        """
        n_agents = len(self.world.agents)
        env_slice = self._env_slice(env_index)
        start_centers = torch.tensor(
            [
                [sum(lay.package_start.x) / 2, sum(lay.package_start.y) / 2]
                for lay in self.layouts
            ],
            device=self.world.device,
        )[layout_idx]
        follows = torch.tensor(
            [lay.agents_follow_package for lay in self.layouts],
            device=self.world.device,
        )[layout_idx].unsqueeze(-1)
        follow_offset = (self.package.state.pos[env_slice] - start_centers) * follows

        def sample() -> List[torch.Tensor]:
            if self.agent_spawn == "around":
                return [self._sample_around_package(env_index) for _ in range(n_agents)]
            return [
                self._sample_region(
                    [
                        lay.agent_start[0 if len(lay.agent_start) == 1 else i]
                        for lay in self.layouts
                    ],
                    layout_idx,
                )
                + follow_offset
                for i in range(n_agents)
            ]

        positions = sample()
        for _ in range(_MAX_SPAWN_RESAMPLES):
            invalid = self._spawn_overlaps(positions, env_index)
            if not any(mask.any() for mask in invalid):
                break
            fresh = sample()
            positions = [
                torch.where(mask.unsqueeze(-1), new, old)
                for mask, new, old in zip(invalid, fresh, positions)
            ]
        return positions

    def _sample_around_package(self, env_index: Optional[int]) -> torch.Tensor:
        """A point off a uniformly random point of the package's perimeter."""
        env_slice = self._env_slice(env_index)
        package_pos = self.package.state.pos[env_slice]
        draw = torch.rand((package_pos.shape[0], 4), device=package_pos.device)
        gap_low, gap_high = self.agent_spawn_gap
        off_surface = self.agent_radius + gap_low + (gap_high - gap_low) * draw[:, 0]
        along = 2 * draw[:, 1] - 1
        sign = torch.where(draw[:, 2] < 0.5, 1.0, -1.0)
        half_length, half_width = self.package_length / 2, self.package_width / 2
        on_short_face = draw[:, 3] < half_width / (half_length + half_width)
        local = torch.where(
            on_short_face.unsqueeze(-1),
            torch.stack([sign * (half_length + off_surface), along * half_width], -1),
            torch.stack([along * half_length, sign * (half_width + off_surface)], -1),
        )
        offset = to_package_frame(local, -self.package.state.rot[env_slice])
        limit = self.play_semidim - self.agent_radius
        return (package_pos + offset).clamp(-limit, limit)

    def _spawn_overlaps(
        self, positions: List[torch.Tensor], env_index: Optional[int]
    ) -> List[torch.Tensor]:
        """Per agent, whether it overlaps the package, an obstacle or an earlier agent."""
        env_slice = self._env_slice(env_index)
        package_pos = self.package.state.pos[env_slice]
        package_rot = self.package.state.rot[env_slice]
        package_half = torch.tensor(
            [self.package_length / 2, self.package_width / 2], device=self.world.device
        )
        obstacle_half = self.obstacle_size / 2
        clearance = self.agent_radius + _SPAWN_MARGIN
        masks = []
        for i, pos in enumerate(positions):
            local = to_package_frame(pos - package_pos, package_rot).abs()
            mask = (
                torch.linalg.vector_norm((local - package_half).clamp(min=0), dim=-1)
                < clearance
            )
            for earlier in positions[:i]:
                mask |= torch.linalg.vector_norm(pos - earlier, dim=-1) < 2 * clearance
            for slot, obstacle in enumerate(self.obstacles):
                offset = pos - obstacle.state.pos[env_slice]
                if self.obstacle_shape == "circle":
                    dist = torch.linalg.vector_norm(offset, dim=-1) - obstacle_half
                else:
                    dist = torch.linalg.vector_norm(
                        (offset.abs() - obstacle_half).clamp(min=0), dim=-1
                    )
                mask |= (dist < clearance) & self.obstacle_active[env_slice, slot]
            masks.append(mask)
        return masks

    def post_step(self):
        self._resolve_obstacle_penetration()

    def _resolve_obstacle_penetration(self):
        """Pushes the package and agents out of obstacles.

        VMAS box contacts only repel near the surface, so fast bodies can
        otherwise tunnel into obstacles.
        """
        half = torch.full((2,), self.obstacle_size / 2, device=self.world.device)
        radius = self.obstacle_size / 2
        circle = self.obstacle_shape == "circle"
        for slot, obstacle in enumerate(self.obstacles):
            active = self.obstacle_active[:, slot]
            center = obstacle.state.pos
            push = (
                self._package_circle_push(center, radius)
                if circle
                else self._package_box_push(center, half)
            )
            self._apply_push(self.package, push, active)
            for agent in self.world.agents:
                agent_radius = agent.shape.circumscribed_radius()
                push = (
                    self._sphere_circle_push(
                        agent.state.pos, agent_radius, center, radius
                    )
                    if circle
                    else self._sphere_box_push(
                        agent.state.pos, agent_radius, center, half
                    )
                )
                self._apply_push(agent, push, active)

    @staticmethod
    def _apply_push(entity, push: torch.Tensor, active: torch.Tensor):
        """Moves ``entity`` by ``push`` where ``active``, cancelling inward velocity."""
        push = push * active.unsqueeze(-1)
        entity.state.pos = entity.state.pos + push
        norm = torch.linalg.vector_norm(push, dim=-1, keepdim=True)
        normal = push / norm.clamp(min=1e-8)
        inward = (entity.state.vel * normal).sum(dim=-1, keepdim=True).clamp(max=0)
        entity.state.vel = entity.state.vel - inward * normal * (norm > 0)

    def _package_box_push(
        self, center: torch.Tensor, half: torch.Tensor
    ) -> torch.Tensor:
        """Minimum translation separating the package from an axis-aligned box (SAT)."""
        package = self.package
        cos, sin = torch.cos(package.state.rot), torch.sin(package.state.rot)
        package_axes = torch.stack(
            [torch.cat([cos, sin], dim=-1), torch.cat([-sin, cos], dim=-1)], dim=-2
        )  # [batch, 2, 2]
        world_axes = torch.eye(2, device=center.device).expand_as(package_axes)
        axes = torch.cat([world_axes, package_axes], dim=-2)  # [batch, 4, 2]
        package_half = torch.tensor(
            [self.package_length / 2, self.package_width / 2], device=center.device
        )
        offset = package.state.pos - center
        center_dist = (axes * offset.unsqueeze(-2)).sum(dim=-1)
        package_reach = (
            (axes.unsqueeze(-2) * package_axes.unsqueeze(-3)).sum(dim=-1).abs()
            * package_half
        ).sum(dim=-1)
        obstacle_reach = (
            (axes.unsqueeze(-2) * world_axes.unsqueeze(-3)).sum(dim=-1).abs() * half
        ).sum(dim=-1)
        overlap = package_reach + obstacle_reach - center_dist.abs()
        min_overlap, axis_idx = overlap.min(dim=-1)
        colliding = (overlap > 0).all(dim=-1)
        axis = axes[torch.arange(axes.shape[0]), axis_idx]
        direction = torch.where(
            center_dist.gather(-1, axis_idx.unsqueeze(-1)) >= 0, 1.0, -1.0
        )
        return axis * direction * (min_overlap * colliding).unsqueeze(-1)

    def _package_circle_push(self, center: torch.Tensor, radius: float) -> torch.Tensor:
        """Minimum translation separating the package from a circle."""
        rot = self.package.state.rot
        package_half = torch.tensor(
            [self.package_length / 2, self.package_width / 2], device=center.device
        )
        local = to_package_frame(center - self.package.state.pos, rot)
        gap = local - torch.maximum(torch.minimum(local, package_half), -package_half)
        gap_dist = torch.linalg.vector_norm(gap, dim=-1, keepdim=True)
        push_outside = (
            -gap / gap_dist.clamp(min=1e-8) * (radius - gap_dist).clamp(min=0)
        )
        # Circle center inside the package: leave along the shallowest axis.
        depth = package_half - local.abs()
        axis = depth.argmin(dim=-1, keepdim=True)
        push_inside = (
            -torch.zeros_like(local).scatter_(-1, axis, 1.0)
            * torch.where(local >= 0, 1.0, -1.0)
            * (depth.gather(-1, axis) + radius)
        )
        inside = (depth > 0).all(dim=-1, keepdim=True)
        return to_package_frame(torch.where(inside, push_inside, push_outside), -rot)

    @staticmethod
    def _sphere_circle_push(
        pos: torch.Tensor, radius: float, center: torch.Tensor, circle_radius: float
    ) -> torch.Tensor:
        offset = pos - center
        dist = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        return (
            offset / dist.clamp(min=1e-8) * (radius + circle_radius - dist).clamp(min=0)
        )

    @staticmethod
    def _sphere_box_push(
        pos: torch.Tensor, radius: float, center: torch.Tensor, half: torch.Tensor
    ) -> torch.Tensor:
        offset = pos - center
        outside = (offset.abs() - half).clamp(min=0) * offset.sign()
        outside_dist = torch.linalg.vector_norm(outside, dim=-1, keepdim=True)
        push_outside = (
            outside
            / outside_dist.clamp(min=1e-8)
            * (radius - outside_dist).clamp(min=0)
        )
        # Sphere center inside the box: leave along the shallowest axis.
        depth = half - offset.abs()
        axis = depth.argmin(dim=-1, keepdim=True)
        push_inside = (
            torch.zeros_like(offset).scatter_(-1, axis, 1.0)
            * torch.where(offset >= 0, 1.0, -1.0)
            * (depth.gather(-1, axis) + radius)
        )
        inside = (depth > 0).all(dim=-1, keepdim=True)
        touching = outside_dist < radius
        return torch.where(inside, push_inside, push_outside * touching)

    def _rot_dist(self) -> torch.Tensor:
        """Yaw error modulo a half turn, as the box is symmetric under it."""
        delta = self.package.state.rot - self.goal.state.rot
        wrapped = torch.atan2(torch.sin(delta), torch.cos(delta)).abs()
        return torch.minimum(wrapped, math.pi - wrapped).squeeze(-1)

    def _mean_agent_surface_dist(self) -> torch.Tensor:
        package_half = torch.tensor(
            [self.package_length / 2, self.package_width / 2], device=self.world.device
        )
        dists = [
            torch.linalg.vector_norm(
                (
                    to_package_frame(
                        agent.state.pos - self.package.state.pos,
                        self.package.state.rot,
                    ).abs()
                    - package_half
                ).clamp(min=0),
                dim=-1,
            )
            for agent in self.world.agents
        ]
        return torch.stack(dists, dim=-1).mean(dim=-1)

    def _shaping_potential(self) -> torch.Tensor:
        # Gap between the package and goal outlines; zero once they overlap.
        potential = (
            self.world.get_distance(self.package, self.goal).clamp(min=0)
            * self.trans_shaping_factor
            + self._rot_dist() * self.rot_shaping_factor
        )
        if self.approach_shaping_factor:
            potential = (
                potential
                + self._mean_agent_surface_dist() * self.approach_shaping_factor
            )
        return potential

    def _is_on_goal(self) -> torch.Tensor:
        pos_dist = torch.linalg.vector_norm(
            self.package.state.pos - self.goal.state.pos, dim=-1
        )
        return (pos_dist <= self.on_goal_pos_tolerance) & (
            self._rot_dist() <= self.on_goal_rot_tolerance
        )

    def reward(self, agent: Agent):
        if agent != self.world.agents[0]:
            return self.rew

        package = self.package
        package.on_goal = self._is_on_goal()
        package.color = torch.where(
            package.on_goal.unsqueeze(-1),
            torch.tensor(Color.GREEN.value, device=self.world.device),
            torch.tensor(Color.RED.value, device=self.world.device),
        )
        self.rew = package.on_goal.float() * self.on_goal_reward
        if self.reward_shaping:
            shaping = self._shaping_potential()
            progress = package.global_shaping - shaping
            self.rew = self.rew + torch.where(
                package.on_goal, torch.zeros_like(progress), progress
            )
            package.global_shaping = shaping
        return self.rew

    def observation(self, agent: Agent):
        """Concatenates, in order: own position and velocity (2 + 2), own
        heading cos/sin with ``diff_drive`` (2), partner offsets (2 each), the
        package (12: offset to goal, offset from agent, velocity, yaw error
        cos/sin, angular velocity, on-goal flag, goal yaw cos/sin), the
        package-frame block with ``observe_package_frame`` (6 + 2 per partner)
        and per obstacle slot its offset and an active flag (3 each).
        """
        partners = [a for a in self.world.agents if a != agent]
        package = self.package
        obs = [agent.state.pos, agent.state.vel]
        if self.diff_drive:
            obs += [torch.cos(agent.state.rot), torch.sin(agent.state.rot)]
        if self.observe_partner_position:
            obs += [p.state.pos - agent.state.pos for p in partners]

        delta_rot = package.state.rot - self.goal.state.rot
        obs += [
            package.state.pos - self.goal.state.pos,
            package.state.pos - agent.state.pos,
            package.state.vel,
            torch.cos(delta_rot),
            torch.sin(delta_rot),
            package.state.ang_vel,
            package.on_goal.unsqueeze(-1).float(),
            torch.cos(self.goal.state.rot),
            torch.sin(self.goal.state.rot),
        ]
        if self.observe_package_frame:
            frame_vecs = [
                agent.state.pos - package.state.pos,
                self.goal.state.pos - package.state.pos,
            ] + [p.state.pos - package.state.pos for p in partners]
            obs += [to_package_frame(v, package.state.rot) for v in frame_vecs]
            obs += [
                torch.cos(package.state.rot),
                torch.sin(package.state.rot),
                # Consistent under the box's half-turn symmetry.
                torch.cos(2 * delta_rot),
                torch.sin(2 * delta_rot),
            ]
        for slot, obstacle in enumerate(self.obstacles):
            active = self.obstacle_active[:, slot : slot + 1].float()
            obs += [(obstacle.state.pos - agent.state.pos) * active, active]
        return torch.cat(obs, dim=-1)

    def info(self, agent: Agent) -> Dict[str, torch.Tensor]:
        return {"on_goal": self.package.on_goal, "layout_idx": self.layout_idx}

    def done(self):
        if self.terminate_on_goal:
            return self.package.on_goal
        return torch.zeros_like(self.package.on_goal)


if __name__ == "__main__":
    render_interactively(__file__, control_two_agents=True)
