"""CuRoboPlanner: the pure-Python planning core (no ROS imports).

    from rammp_curobo import CuRoboPlanner

    planner = CuRoboPlanner.from_config(
        'example:gen3.yaml', urdf_path='robot_description.urdf'
    )
    res = planner.plan_to_pose([0.45, 0.0, 0.35], [1, 0, 0, 0], q_now, quat_order='wxyz')
    res = planner.plan_to_joints(q_goal, q_now)
    planner.update_world([{'name': 'box', 'position': [0.5, 0, 0], 'dims': [0.1, 0.1, 0.1]}])

Everything cuRobo stays behind this class; results come back as plain
numpy-backed dataclasses (types.PlanResult / types.Trajectory).

Jetson-specific decisions inherited from RAMMP-Kinova's field notes (do not
"clean these up" without re-testing on the Orin):
  * the graph (PRM) planner stays OFF unless enable_graph or graph_fallback
    asks for it: it calls torch.svd, which on the Jetson needs the image's
    cuSOLVER 11.7 (docker/Dockerfile); JetPack's 11.6 lacks
    cusolverDnXsyevBatched and every CUDA linalg op dies.
  * plan_to_joints tries native plan_single_js first (verified working on
    the torch 2.10 jp6/cu126 wheel) and falls back to FK-pose planning on
    failure; the graph fallback that killed js planning on older wheels
    stays hard-disabled either way.
  * cuRobo velocity_scale is never passed (plan at 1.0); slow execution is
    time dilation at the execution layer (retime.py).
  * Only the TRIMMED interpolated plan leaves this class — cuRobo result
    buffers are padded and a stale tail is the violent-motion failure mode.
"""

import contextlib
import logging
import math
import time
from pathlib import Path

import numpy as np

from rammp_curobo import blend, geometry, held_preset
from rammp_curobo.contract import check_robot_dir
from rammp_curobo.config import PLANNER_DEFAULTS, load_planner_config, resolve_config
from rammp_curobo import constraints
from rammp_curobo.constraints import PoseConstraint, ViaPoint
from rammp_curobo.resample import resample_quintic
from rammp_curobo.robot_config import load_robot_config
from rammp_curobo.scene import (
    Obstacle,
    Scene,
    load_layers,
    load_scene,
    scene_from_obstacles,
)
from rammp_curobo.types import PlanResult, Trajectory
from rammp_curobo.validate import validate_trajectory
from rammp_curobo.world import (
    compose_cuboids,
    point_box_distance,
    select_layers,
    sphere_box_penetration,
    summarize,
    to_world_config,
)

log = logging.getLogger("rammp_curobo")
_WORLD_UNAVAILABLE = "collision world unavailable after a backend write failure"

# blend_legs: a leg must start and end slower than this (cuRobo's plans end
# within about 0.02 rad/s of rest), and start within this of where the one
# before ends (a leg planned from that point starts on it to float32
# precision): every later leg runs shifted by the sum of these gaps.
LEG_REST_RAD_S = 0.05
LEG_JOIN_RAD = 1e-5


def _boxes(hits):
    """_colliding_boxes' hits as text: "person/lap (154 mm), person/legs_0
    (12 mm)"."""
    return ", ".join("%s (%.0f mm)" % (key, depth * 1e3) for key, _, depth in hits)


# A seed_traj whose first point is farther than this from the start state gets
# the start prepended (_prepare_seed_traj): the plan begins at the start state,
# so the seed has to as well to be a path the plan can be compared against.
SEED_ANCHOR_RAD = 1e-3
# Largest end-to-end gap (rad, any joint) between a plan and its seed_traj for
# which the straight-line homotopy check still means something. Beyond it (a
# pose plan that ended on another IK branch of the same pose, say) pinning the
# seed's end onto the plan's would shear the seed into a path nobody asked for,
# so the check is SKIPPED and reported instead of refusing a possibly fine plan.
# 60 deg: measured on the Orin, a pose plan seeded over/under a 10 cm obstacle
# ends 7-25 deg from its seed's end (IK picks the end, the seed only shapes the
# path), so a tighter limit skips the check on ordinary pose plans; a changed
# IK branch moves a joint far more than this.
SEED_HOMOTOPY_END_GAP_RAD = math.radians(60.0)
# Fraction of the trajopt horizon over which a seeded slot turns from the seed
# onto that slot's own goal configuration (_seed_trajopt's splice). Shorter
# keeps more of the seed's shape; longer makes a far-branch slot's turn gentler.
SEED_SPLICE_TAIL = 0.25


def _splice_ramp(horizon):
    """`(horizon, 1)` weights, 0 until the last `SEED_SPLICE_TAIL` of the
    horizon and rising linearly to 1 at its end: how much of a seeded trajopt
    slot is its own goal configuration rather than the seed."""
    n = max(1, int(round(SEED_SPLICE_TAIL * (horizon - 1))))
    k = np.arange(horizon, dtype=float)
    return np.clip((k - (horizon - 1 - n)) / float(n), 0.0, 1.0).reshape(-1, 1)


def _resample_seed_traj(waypoints, horizon):
    """Arc-length linearly resample `(M, dof)` waypoints (`M >= 2`) onto
    `(horizon, dof)`. Degenerate zero-length paths repeat waypoint 0."""
    wp = np.asarray(waypoints, dtype=float)
    diffs = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(diffs)))
    total = float(s[-1])
    if total <= 1e-9:
        return np.repeat(wp[:1], horizon, axis=0)
    u = np.linspace(0.0, total, horizon)
    return np.column_stack([np.interp(u, s, wp[:, j]) for j in range(wp.shape[1])])


class CuRoboPlanner:
    """One cuRobo MotionGen instance wrapped in a config-driven API.

    Construction is HEAVY (CUDA init + kernel warmup, tens of seconds on
    the Orin the first time) — build once, keep it alive.
    """

    def __init__(self, config, config_dir=None, *, urdf_path=None):
        self._cfg = config
        self._config_dir = config_dir
        p = config["planner"]
        self.interpolation_dt = float(p["interpolation_dt"])
        self.max_attempts = int(p["max_attempts"])
        self.finetune_attempts = int(p["finetune_attempts"])
        self.enable_finetune = bool(p["enable_finetune"])
        self.enable_graph = bool(p["enable_graph"])
        self.collision_cache_obb = int(p["collision_cache_obb"])
        self.collision_cache_mesh = int(p["collision_cache_mesh"])
        self.collision_activation_distance = float(p["collision_activation_distance"])
        self.world_padding = float(p["world_padding"])
        # One tolerance, two jobs: it gates the start-vs-goal check AND the
        # verification of the returned trajectory, because the start is part
        # of "held throughout".
        self.constraint_tolerance_rad = math.radians(
            float(p["constraint_tolerance_deg"])
        )
        self.no_pad_names = frozenset(p["no_pad_names"] or [])
        self.joint_space_method = str(p["joint_space_method"])
        self.limit_clamp_rad = float(p["limit_clamp_rad"])
        # .get: a config dict built before these keys existed gets cuRobo's own
        self.num_ik_seeds = p.get("num_ik_seeds")
        if self.num_ik_seeds is not None and (
            isinstance(self.num_ik_seeds, bool)
            or not isinstance(self.num_ik_seeds, int)
            or self.num_ik_seeds < 1
        ):
            raise ValueError(
                "num_ik_seeds must be a positive integer (or null for cuRobo's "
                "32), got %r" % (self.num_ik_seeds,)
            )
        self.reseed_each_plan = bool(p.get("reseed_each_plan", False))
        self.graph_fallback = bool(p.get("graph_fallback", False))
        held = PLANNER_DEFAULTS["planner"]
        self.held_preset_ik_answers = p.get(
            "held_preset_ik_answers", held["held_preset_ik_answers"]
        )
        if (
            isinstance(self.held_preset_ik_answers, bool)
            or not isinstance(self.held_preset_ik_answers, int)
            or self.held_preset_ik_answers < 1
        ):
            raise ValueError(
                "held_preset_ik_answers must be a positive integer, got %r"
                % (self.held_preset_ik_answers,)
            )
        shape = p.get("max_preset_shape_deg", held["max_preset_shape_deg"])
        if (
            isinstance(shape, bool)
            or not isinstance(shape, (int, float))
            or not math.isfinite(shape)
            or shape < 0
        ):
            raise ValueError(
                "max_preset_shape_deg must be a finite number >= 0, got %r" % (shape,)
            )
        self.max_preset_shape_deg = float(shape)
        self.joint_limit_margin_rad = float(p["joint_limit_margin_rad"])
        if not self.joint_limit_margin_rad >= 0.0:
            raise ValueError(
                "joint_limit_margin_rad must be >= 0, got %r"
                % p["joint_limit_margin_rad"]
            )
        self.tool_spin_deg = float(config["tool"]["spin_deg"])
        self.tool_tip_offset = float(config["tool"]["tip_offset_m"])

        if urdf_path is not None:
            # one error listing every problem, before any file is loaded for
            # real; a model checked already (the node) checks again, silently
            check_robot_dir(config, config_dir, Path(urdf_path).read_text())
        robot_path = resolve_config(
            config["robot"], relative_to=config_dir, search_cwd=False
        )
        world_path = resolve_config(
            config["world"], relative_to=config_dir, search_cwd=False
        )
        # The arm's model: the URDF from /arm/robot_description, as a file.
        self._robot_cfg = load_robot_config(robot_path, urdf_path=urdf_path)
        # The frame every Cartesian input and trajectory is in. cuRobo calls the
        # root of the chain it plans in "base_link"; it is the robot file's root
        # link (the Gen3's is arm_mount, the gravity-aligned root, NOT the arm's
        # own arm_base_link). prepare_urdf checks the model has that root.
        self.base_frame = str(self._robot_cfg["kinematics"]["base_link"])
        # The link plan_to_pose goals and fk() poses are for (arm_tool_frame).
        self.ee_link = str(self._robot_cfg["kinematics"]["ee_link"])
        # retract_config, in controller order: where warm-up plans from. NOT
        # the IK seed of a plan (cuRobo seeds a plan's goal IK from the start;
        # plan_to_pose's `preferred` replaces that), and NOT a statement about
        # where the arm belongs — this planner has no such opinion (issue #6).
        cspace = self._robot_cfg["kinematics"]["cspace"]
        # The controller's joint order: the config's, which must name the
        # robot file's joints, or the robot file's own order when it names none.
        names = config.get("joint_names")
        self.joint_names = list(cspace["joint_names"] if names is None else names)
        if sorted(self.joint_names) != sorted(cspace["joint_names"]):
            raise ValueError(
                "planner config joint_names %s are not the robot file's joints %s"
                % (self.joint_names, list(cspace["joint_names"]))
            )
        by_name = dict(zip(cspace["joint_names"], cspace["retract_config"]))
        self.retract_pose = [float(by_name[n]) for n in self.joint_names]
        # cuRobo plans (IK, trajopt, the constraint re-check) inside limits
        # narrowed by the margin, so no plan reaches a URDF limit.
        cspace["position_limit_clip"] = self.joint_limit_margin_rad
        # Composed into every world, set_world pushes included, as loaded
        # here: a file edited later changes nothing until a restart. A config
        # dict built for v1.0.0, which had no such key, lists none.
        self._layers = load_layers(
            config.get("layers", []),
            relative_to=config_dir,
            listed_in="planner config in %s" % config_dir,
        )
        for layer in self._layers:
            log.info(
                "Config layer %s: %d boxes, %s, %s",
                layer.name,
                len(layer.obstacles),
                "excludable" if layer.excludable else "not excludable",
                layer.path,
            )
        self._scene = load_scene(world_path, frame=self.base_frame)
        self._boot_scene = self._scene  # what reset() restores
        self._added = ()
        self._world_ignore = ()
        self._world_ready = True
        # Pure Python, so a bad layer, an overflow or a duplicate box fails
        # here, before any GPU work.
        self._compose(self._scene, allow_empty=True)
        self._init_curobo(warmup=bool(p["warmup"]))

    @classmethod
    def from_config(cls, name_or_path, *, urdf_path=None):
        """Build from a planner YAML ('example:gen3.yaml' for the image's
        copy, or a filesystem path). See configs/gen3.yaml for the schema. urdf_path is
        the arm's model as a file (urdf_model.write_urdf)."""
        cfg, cfg_dir = load_planner_config(name_or_path)
        return cls(cfg, config_dir=cfg_dir, urdf_path=urdf_path)

    # ------------------------------------------------------------ cuRobo setup
    def _init_curobo(self, warmup=True):
        import torch

        try:
            # Newer warp-lang (>=~1.6) needs the torch interop imported
            # explicitly; cuRobo v0.7.8 assumes implicit wp.torch and
            # crashes in its mesh collision checker otherwise.
            import warp.torch  # noqa: F401
        except ImportError:
            pass
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.types.base import TensorDeviceType
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

        self._torch = torch
        self._tensor_args = TensorDeviceType()
        cuboids, sources = self._compose(self._scene, allow_empty=True)
        # cuRobo warms up by planning from the retract, and a start in
        # collision returns INVALID_START before any solver runs: where the
        # config's layers collide with the retract (on the chair it is 154 mm
        # inside the person), warm-up would compile nothing. So MotionGen
        # starts in the scene's own world, its layers included, and the
        # config's layers load after warm-up. The CUDA graphs warm-up records
        # stay valid: the box cache is allocated at full size here,
        # update_world writes into it in place, and the kernels read the box
        # count from the device.
        warm_first = bool(self._layers) and warmup
        warm = (
            self._compose(self._scene, layers=(), allow_empty=True)[0]
            if warm_first
            else cuboids
        )
        log.info("Loading cuRobo MotionGen (%s)...", self._cfg["robot"])
        cfg = MotionGenConfig.load_from_robot_config(
            self._robot_cfg,
            to_world_config(warm, allow_empty=True),
            tensor_args=self._tensor_args,
            interpolation_dt=self.interpolation_dt,
            collision_checker_type=CollisionCheckerType.MESH,
            collision_cache={
                "obb": self.collision_cache_obb,
                "mesh": self.collision_cache_mesh,
            },
            collision_activation_distance=self.collision_activation_distance,
            # at construction, not per plan: warm-up records CUDA graphs for
            # this many seeds, and replaying them at another count crashes
            **(
                {}
                if self.num_ik_seeds is None
                else {"num_ik_seeds": int(self.num_ik_seeds)}
            ),
        )
        self._motion_gen = MotionGen(cfg)
        # cuRobo consumes start states in ITS cspace order, not by name —
        # plan_single does not reorder. Remap by name at every boundary.
        self._curobo_joint_names = list(self._motion_gen.kinematics.joint_names)
        if set(self._curobo_joint_names) != set(self.joint_names):
            raise RuntimeError(
                "cuRobo joints %s != configured joints %s"
                % (self._curobo_joint_names, self.joint_names)
            )
        self._fixed_spheres = self._joint_independent_spheres()
        self._check_fixed_spheres(cuboids, sources, self._scene)
        if warmup:
            if warm_first:
                log.info(
                    "warming up in the scene-only world (%d %s); config layers "
                    "load after warm-up",
                    len(warm),
                    "box" if len(warm) == 1 else "boxes",
                )
            else:
                log.info("Warming up cuRobo (first-run kernel compile)...")
            self._motion_gen.warmup(
                enable_graph=self.enable_graph or self.graph_fallback
            )
            log.info("cuRobo warmup complete.")
        if warm_first:
            self._motion_gen.update_world(to_world_config(cuboids))
        self._world_cuboids, self._world_sources = cuboids, sources
        self._warm_boxes = len(warm)
        log.info("Collision world: %s", self.world_summary())
        ok, detail = self.check_state_valid(self.retract_pose)
        if not ok:
            log.warning(
                "retract_config (the warm-up start) is not a valid state in this "
                "world: %s — plans still work from valid starts; a chair seed "
                "is #20",
                detail,
            )

    def _compose(self, scene, ignore=frozenset(), layers=None, allow_empty=False):
        """compose_cuboids with this planner's padding, exemptions and cache,
        and its config layers unless `layers` says otherwise. Pass
        `allow_empty` for construction or an install that can clear the cache."""
        return compose_cuboids(
            scene,
            padding=self.world_padding,
            ignore=ignore,
            no_pad_names=self.no_pad_names,
            cache_obb=self.collision_cache_obb,
            layers=self._layers if layers is None else layers,
            allow_empty=allow_empty,
        )

    def _joint_independent_spheres(self):
        """The arm's collision spheres that no joint moves, (n, 4): x, y, z
        and the radius cuRobo checks. They are the ones FK puts in the same
        place at the retract and at two seeded configurations within the
        limits: arm_base_link's, and arm_shoulder_link's on the arm_joint_1 axis."""
        lim = self.joint_limits()["position"]
        rng = np.random.default_rng(0)
        states = [self.retract_pose] + [rng.uniform(lim[0], lim[1]) for _ in range(2)]
        spheres = np.stack([self._spheres(q) for q in states])
        moved = np.linalg.norm(spheres[..., :3] - spheres[0, :, :3], axis=2).max(axis=0)
        return spheres[0, (moved <= 1e-6) & (spheres[0, :, 3] > 0)]

    def _check_fixed_spheres(self, cuboids, sources, scene):
        """Refuse a world in which a padded layer box reaches into a sphere
        that no joint moves: every state, the start of every plan, would be
        in collision. Scene boxes are cuRobo's to judge, as in v1.0.0.
        `scene` is the one `cuboids` were composed from, whose layers say
        what padding they were generated for."""
        layered = {key: box for key, box in cuboids.items() if sources[key] != "scene"}
        hits = sphere_box_penetration(self._fixed_spheres, layered)
        if hits:
            key = max(hits, key=hits.get)
            # The padding the intruding layers were generated for, as they
            # state it (meta.padding_assumed_m), falling back to the default
            # for a layer that states none. Read from the layers rather than
            # assumed, so this and compose_cuboids' check cannot disagree.
            # The padding is to blame when it is above that and every box that
            # intrudes clears the spheres at it; otherwise a box reaches them
            # by itself, and restoring the padding would not help.
            claims = {
                layer.padding_assumed
                for layer in self._layers + list(scene.layers)
                if layer.name in {sources[k] for k in hits}
                and layer.padding_assumed is not None
            }
            assumed = (
                min(claims) if claims else PLANNER_DEFAULTS["planner"]["world_padding"]
            )
            grown = 2.0 * (self.world_padding - assumed)
            shrunk = {
                k: dict(layered[k], dims=[d - grown for d in layered[k]["dims"]])
                for k in hits
            }
            if grown > 0 and not sphere_box_penetration(self._fixed_spheres, shrunk):
                fix = (
                    "the layers were generated for %g m — regenerate them or "
                    "restore world_padding" % assumed
                )
            else:
                fix = "move or shrink that box, or regenerate its layer"
            raise ValueError(
                "layer box %s intrudes %.1f mm into the arm's fixed base/shoulder "
                "spheres (world_padding %.3f m): every start state would be "
                "infeasible; %s" % (key, hits[key] * 1e3, self.world_padding, fix)
            )

    # ---------------------------------------------------------------- planning
    def plan_to_pose(
        self,
        position,
        quaternion,
        start,
        quat_order="xyzw",
        apply_tool_correction=None,
        constraint=None,
        via=None,
        preferred=None,
        preferred_exact=False,
        seed_traj=None,
    ):
        """Plan a collision-free trajectory to an end-effector pose.

        position: [x, y, z] metres in arm_mount (base_frame).
        quaternion: orientation of cuRobo's ee_link (arm_tool_frame — for the
            Gen3 config that is 0.120 m beyond the wrist flange, roughly the
            fingertip midpoint). quat_order says how it is packed: 'xyzw'
            (ROS, the default) or 'wxyz' (cuRobo).
        start: joint positions in controller order. REQUIRED — the planner
            does not know where the arm is and will not guess.
        apply_tool_correction: apply the configured tool spin/tip-offset
            calibration (authored-fingertip goals). None = apply whenever
            the config carries non-zero values.
        constraint: PoseConstraint — how much of the tool's orientation to
            hold for the whole trajectory (keeping a carried object level).
            None = free.
        via: ViaPoint — one blended intermediate target offset from the
            goal along a tool axis. The path passes NEAR it without
            stopping; it is a cost, not a waypoint to hit. None = none.
            An active hold and an active via together are refused as
            BAD_CONSTRAINT: cuRobo's approach metric zeroes the per-step
            pose cost before tstep_fraction, so the hold would not be
            applied for most of the path.
        preferred: joint positions in controller order the plan should END
            near: the goal's IK is pulled toward them (its null-space
            target) and seeded from them and the start, instead of from the
            start alone. A strong nudge, not a guarantee: the pose is the
            goal, and trajopt picks among its IK goals by its own cost, which
            still favours the start. A joint whose limits
            span 2*pi or more takes the 2*pi winding nearest the start;
            every joint is then clamped into the planning limits. The
            result's preferred_mismatch_rad says how close the end came to
            the values given (continuous joints modulo 2*pi). Even for a
            configuration that solves the goal pose exactly, trajopt can end
            on another solution of it.
            None = the start, cuRobo's own.
        preferred_exact: for a `preferred` known to solve the goal pose:
            EVERY goal-IK seed is `preferred`, not just the first, so all
            of IK's solutions (trajopt's goal candidates) converge to it.
            Requires `preferred` (else BAD_PREFERRED).
        seed_traj: nominal joint-space path (controller order, `(M, dof)`
            with `M >= 2`, or a `Trajectory`) to warm-start every parallel
            trajopt seed slot. It sets the SHAPE of the path, not the
            configuration it ends in: each seed slot keeps its own goal IK
            solution as its last state, so `preferred` and `preferred_exact`
            still choose the end branch. `start` is prepended when the seed
            does not begin there. A successful plan is checked against the
            seed with a conservative straight-line homotopy check
            (`HOMOTOPY_VIOLATED`), skipped when the plan ends too far from
            the seed to compare (`seed_homotopy_skipped`). None = cuRobo's
            default seeds.
        """
        if not self._world_ready:
            return PlanResult.failure("WORLD_UNAVAILABLE", _WORLD_UNAVAILABLE)
        t0 = time.monotonic()
        try:
            self._pose_cost_kwargs(constraint, via)
        except ValueError as exc:
            return PlanResult.failure("BAD_CONSTRAINT", str(exc))
        if preferred_exact and preferred is None:
            return PlanResult.failure(
                "BAD_PREFERRED", "preferred_exact needs preferred"
            )
        if preferred is not None:
            preferred = [float(v) for v in preferred]
            if len(preferred) != len(self.joint_names):
                return PlanResult.failure(
                    "BAD_PREFERRED",
                    "preferred has %d values for %d joints"
                    % (len(preferred), len(self.joint_names)),
                )
            if not all(math.isfinite(v) for v in preferred):
                return PlanResult.failure(
                    "BAD_PREFERRED", "preferred contains a non-finite value"
                )
        if quat_order == "xyzw":
            wxyz = geometry.xyzw_to_wxyz(quaternion)
        elif quat_order == "wxyz":
            wxyz = [float(v) for v in quaternion]
        else:
            raise ValueError("quat_order must be 'xyzw' or 'wxyz'")
        n = float(np.linalg.norm(wxyz))
        if n < 1e-6:
            return PlanResult.failure("BAD_GOAL", "zero-length quaternion")
        wxyz = [v / n for v in wxyz]
        xyz = [float(v) for v in position]

        correct = apply_tool_correction
        if correct is None:
            correct = bool(self.tool_spin_deg or self.tool_tip_offset)
        if correct and self.tool_spin_deg:
            wxyz = geometry.spin_about_tool(wxyz, self.tool_spin_deg)
        if correct and self.tool_tip_offset:
            xyz = geometry.tip_to_tool(xyz, wxyz, self.tool_tip_offset)

        start, err = self._clamp_to_limits(start, "start")
        if err is not None:
            return PlanResult.failure(*err)
        seed_ctrl, seed_curobo, err = self._prepare_seed_traj(seed_traj, start)
        if err is not None:
            return PlanResult.failure(*err)
        asked = preferred  # what the caller sent: the mismatch is measured to it
        if preferred is not None:
            preferred = self._preferred_near(preferred, start)

        # Refuse a self-contradictory request BEFORE planning. cuRobo does
        # not check a base-frame hold's start itself, so without this a
        # contradictory goal would only surface as a hold violation after a
        # wasted plan.
        if constraint is not None and constraint.is_active():
            ok, why = self.constraint_satisfied_at_start(
                start, xyz, wxyz, constraint, quat_order="wxyz"
            )
            if not ok:
                return PlanResult.failure(
                    "CONSTRAINT_UNSATISFIABLE", why, timing=time.monotonic() - t0
                )
            if why:
                log.warning("%s", why)

        from curobo.types.math import Pose

        start_state = self._start_state(start)
        goal = Pose(position=self._tensor([xyz]), quaternion=self._tensor([wxyz]))
        seed_fallback = False
        try:
            if self.reseed_each_plan:
                # the generators AND the graph planner's roadmap, which
                # otherwise carries over from earlier plans
                self._motion_gen.reset(reset_seed=True)
            with (
                self._ik_toward(preferred, preferred_exact),
                self._seed_trajopt(seed_curobo),
            ):
                result = self._motion_gen.plan_single(
                    start_state, goal, self._plan_config(constraint, via)
                )
            if (
                seed_curobo is not None
                and not bool(result.success.item())
                and self._seed_fallback_worthwhile(result.status)
            ):
                log.warning(
                    "seeded plan_single failed (%s) — falling back to default seeds",
                    result.status,
                )
                if self.reseed_each_plan:
                    self._motion_gen.reset(reset_seed=True)
                with self._ik_toward(preferred, preferred_exact):
                    result = self._motion_gen.plan_single(
                        start_state, goal, self._plan_config(constraint, via)
                    )
                seed_fallback = bool(result.success.item())
        except Exception as exc:
            # cuRobo resets the pose cost metric only on a normal return, so
            # a raise would leave this plan's hold or via in the rollouts and
            # silently constrain the next, unconstrained plan.
            self._reset_pose_cost_metric()
            return PlanResult.failure(
                "EXCEPTION",
                "cuRobo plan_single raised: %s" % exc,
                timing=time.monotonic() - t0,
            )
        out = self._with_failure_note(
            self._finish(result, t0), result, start, goal_point=xyz
        )
        # IK can land a continuous joint on a 2*pi branch away from the
        # start, and the plan then goes the long way round -- a full
        # revolution for a goal at the start's own angle (#14). cuRobo
        # already seeds IK with the start, but +/-pi cost the same and
        # plan_single takes no seed of its own. So: if the plan ENDS off the
        # start's branch, replan in joint space to the end moved onto it.
        # A plan that ends on the branch can only have detoured, not wound.
        # 'js' only: 'auto' could fall back into this path. A success without
        # final_joints (a subclass's _finish may return one) has no branch.
        # With a preferred configuration this is unchanged on purpose: the
        # replan only re-winds, to the same physical configuration, so it
        # cannot undo the preferred IK branch, and _nearest_branch never
        # re-winds past a limit (where _preferred_near took the next turn in).
        if out.success and out.final_joints is not None:
            final = [float(v) for v in out.final_joints]
            if self._nearest_branch(final, start) != final:
                held = (constraint is not None and constraint.is_active()) or (
                    via is not None and via.is_active()
                )
                if held:
                    # a joint-space replan would drop the hold or via
                    log.warning(
                        "plan ends on a 2*pi branch away from the start "
                        "(it goes the long way round); not replanned "
                        "under a hold or via"
                    )
                else:
                    replan_kw = {} if seed_traj is None else {"seed_traj": seed_traj}
                    res = self.plan_to_joints(final, start, method="js", **replan_kw)
                    if res.success:
                        res.goal_mismatch_rad = None
                        res.timing = time.monotonic() - t0
                        if asked is not None:
                            res.preferred_mismatch_rad = self._wound_distance(
                                res.final_joints, asked
                            )
                        return res
                    out.error = (
                        "plan ends on a 2*pi branch away from the start (it "
                        "goes the long way round) and the replan onto the "
                        "start's branch failed (%s); returning it as planned"
                        % res.status
                    )
                    log.warning("%s", out.error)
        # A hold is a COST, so a returned plan is a proposal, not a promise.
        # Measure it and refuse rather than hand over a trajectory that quietly
        # tipped the thing we were asked to keep upright.
        if out.success and constraint is not None and constraint.is_active():
            bad = self._verify_hold(out.joint_traj, wxyz, constraint)
            if bad is not None:
                return PlanResult.failure(
                    "CONSTRAINT_VIOLATED", bad, timing=time.monotonic() - t0
                )
        if out.success and asked is not None and out.final_joints is not None:
            out.preferred_mismatch_rad = self._wound_distance(out.final_joints, asked)
        if out.success and seed_ctrl is not None and out.joint_traj is not None:
            bad, skipped = self._verify_seed_homotopy(
                out.joint_traj.positions, seed_ctrl
            )
            if bad is not None:
                return PlanResult.failure(
                    "HOMOTOPY_VIOLATED", bad, timing=time.monotonic() - t0
                )
            if skipped is not None:
                log.warning("%s", skipped)
            out.seed_homotopy_skipped = skipped
            out.seed_deviation_rad = self._seed_deviation(
                out.joint_traj.positions, seed_ctrl
            )
            out.seed_fallback = seed_fallback
        return out

    def _preferred_near(self, preferred, start):
        """`preferred` (controller order, checked) with each joint whose
        limits span 2*pi or more moved by the 2*pi*k nearest `start` (or the
        next turn in, where that one is past a limit), then clamped into
        the planning limits (the URDF's narrowed by joint_limit_margin_rad).

        Without the winding, a start at arm_joint_3 = -178.5 deg against a
        preferred +179 deg asks IK for a configuration a full turn away,
        and every plan failed (DT_EXCEPTION, gen_1_5, 2026-12-02)."""
        lo, hi = (np.asarray(v, dtype=float) for v in self.joint_limits()["position"])
        m = self.joint_limit_margin_rad
        lo, hi, wraps = lo + m, hi - m, hi - lo >= 2 * math.pi
        q = np.asarray(preferred, dtype=float)
        turns = np.round((np.asarray(start, dtype=float) - q) / (2 * math.pi))
        q = np.where(wraps, q + 2 * math.pi * turns, q)
        q = np.where(wraps & (q > hi), q - 2 * math.pi, q)
        q = np.where(wraps & (q < lo), q + 2 * math.pi, q)
        return np.clip(q, lo, hi).tolist()

    def _wound_distance(self, q, ref):
        """The largest joint difference between q and ref, rad; a joint
        whose limits span 2*pi or more is compared modulo 2*pi."""
        lo, hi = (np.asarray(v, dtype=float) for v in self.joint_limits()["position"])
        d = np.asarray(q, dtype=float) - np.asarray(ref, dtype=float)
        d = np.where(hi - lo >= 2 * math.pi, (d + math.pi) % (2 * math.pi) - math.pi, d)
        return float(np.abs(d).max())

    @contextlib.contextmanager
    def _ik_toward(self, preferred, exact=False):
        """For the block, plan_single's goal IK takes `preferred`
        (controller order, from _preferred_near) as its null-space target
        and seeds from [preferred, start]. None changes nothing. `exact`
        seeds every one of the num_ik_seeds IK seeds from preferred instead.

        cuRobo v0.7.8 has no argument for it: the private
        MotionGen._solve_ik_from_solve_state hard-codes the start as
        retract_config and as the one fixed seed (the robot file's
        retract_config never reaches it). This shadows it on the instance
        with a copy that differs in those two arguments only, and removes
        it afterwards, raise or not. test_smoke pins upstream's signature
        and call: cuRobo 0.8 rewrites them. At most num_ik_seeds seeds go
        in, and cuRobo pads them to num_ik_seeds with random ones, so the
        CUDA graphs warm-up recorded keep their shapes."""
        if preferred is None:
            yield
            return
        mg = self._motion_gen
        dof = mg._dof
        target = self._tensor([self._to_curobo_order(preferred)])  # (1, dof)
        cat = self._torch.cat

        def solve_ik(
            goal_pose,
            solve_state,
            start_state,
            use_nn_seed,
            partial_ik_opt,
            link_poses=None,
        ):
            if exact:
                seeds = target.repeat(solve_state.num_ik_seeds, 1)
            else:
                seeds = cat([target, start_state.position.view(1, dof)])
            return mg.ik_solver.solve_any(
                solve_state.solve_type,
                goal_pose,
                target,
                seeds[: solve_state.num_ik_seeds].view(1, -1, dof),
                solve_state.num_trajopt_seeds,
                solve_state.num_ik_seeds,
                use_nn_seed,
                mg.partial_ik_iters if partial_ik_opt else None,
                link_poses,
            )

        mg._solve_ik_from_solve_state = solve_ik
        try:
            yield
        finally:
            del mg._solve_ik_from_solve_state
            if exact:
                # Seeds that all start at an optimum leave their solution in
                # the IK LBFGS optimizer's best_q (only best_cost is reset
                # per solve) and later plain plans return it as their IK
                # solution. Zero it so an exact plan leaves no trace.
                for opt in mg.ik_solver.solver.optimizers:
                    if hasattr(opt, "best_q"):
                        opt.best_q.zero_()

    def _prepare_seed_traj(self, seed_traj, start):
        """Validate, continuously unwrap from `start`, clamp into planning
        limits, anchor to `start`, and reorder an optional `seed_traj` to
        cuRobo cspace order.

        A seed whose first point is more than `SEED_ANCHOR_RAD` from `start`
        gets `start` prepended: the plan starts there whatever the seed says.

        Accepts None, a `Trajectory`, or any 2D array-like `(M, dof)` with
        `M >= 2` in controller joint order. Returns
        `(array_controller_order, array_curobo_order, None)` or
        `(None, None, ("BAD_SEED", reason))`.
        """
        if seed_traj is None:
            return None, None, None
        dof = len(self.joint_names)
        if isinstance(seed_traj, Trajectory):
            if sorted(seed_traj.joint_names) != sorted(self.joint_names):
                return (
                    None,
                    None,
                    (
                        "BAD_SEED",
                        "seed_traj joints [%s], expected [%s]"
                        % (
                            ", ".join(seed_traj.joint_names),
                            ", ".join(self.joint_names),
                        ),
                    ),
                )
            order = [list(seed_traj.joint_names).index(j) for j in self.joint_names]
            raw = np.asarray(seed_traj.positions, dtype=float)[:, order]
        else:
            try:
                raw = np.asarray(seed_traj, dtype=float)
            except (TypeError, ValueError):
                return (
                    None,
                    None,
                    ("BAD_SEED", "seed_traj must be a 2D array of joint positions"),
                )
        if raw.ndim != 2 or raw.shape[1] != dof:
            return (
                None,
                None,
                (
                    "BAD_SEED",
                    "seed_traj shape %s, expected (M, %d) with M >= 2"
                    % (raw.shape, dof),
                ),
            )
        if raw.shape[0] < 2:
            return (
                None,
                None,
                (
                    "BAD_SEED",
                    "seed_traj has %d point(s), expected at least 2" % raw.shape[0],
                ),
            )
        if not np.isfinite(raw).all():
            return None, None, ("BAD_SEED", "seed_traj contains a non-finite value")

        lo, hi = (np.asarray(v, dtype=float) for v in self.joint_limits()["position"])
        m = self.joint_limit_margin_rad
        lo, hi = lo + m, hi - m
        wraps = (hi - lo) >= 2 * math.pi

        # Unwrap continuously starting from `start` so crossing +/-pi never
        # introduces a 2*pi jump, then clip inside planning limits without
        # inserting any mid-path 2*pi wrap.
        unwrapped = raw.copy()
        prev = np.asarray(start, dtype=float)
        for k in range(len(unwrapped)):
            q = unwrapped[k]
            turns = np.round((prev - q) / (2 * math.pi))
            q = np.where(wraps, q + 2 * math.pi * turns, q)
            unwrapped[k] = np.clip(q, lo, hi)
            prev = unwrapped[k]

        # Anchor the seed's FIRST point to `start`. Every plan begins at the
        # start state (trajopt holds it fixed), so a seed that begins somewhere
        # else both wastes its first segment as a warm start and leaves the
        # homotopy check's u=0 end comparing two unrelated configurations.
        # Prepending `start` makes the seed a path from where the arm is.
        q_start = np.clip(np.asarray(start, dtype=float), lo, hi)
        if np.abs(unwrapped[0] - q_start).max() > SEED_ANCHOR_RAD:
            unwrapped = np.vstack([q_start, unwrapped])

        to_curobo = [self.joint_names.index(n) for n in self._curobo_joint_names]
        return (
            np.ascontiguousarray(unwrapped),
            np.ascontiguousarray(unwrapped[:, to_curobo]),
            None,
        )

    def _seed_deviation(self, positions, seed_ctrl):
        """Largest joint difference (rad, continuous joints modulo 2*pi)
        between `positions` (N, dof) and `seed_ctrl` (M, dof), matched by
        normalized joint-space arc length."""
        pos = np.asarray(positions, dtype=float)
        seed = np.asarray(seed_ctrl, dtype=float)
        if len(pos) == 0:
            return 0.0
        if len(pos) == 1:
            u_pos = np.array([0.0])
        else:
            d_p = np.linalg.norm(np.diff(pos, axis=0), axis=1)
            s_p = np.concatenate(([0.0], np.cumsum(d_p)))
            u_pos = s_p / s_p[-1] if s_p[-1] > 1e-9 else np.linspace(0.0, 1.0, len(pos))
        d_s = np.linalg.norm(np.diff(seed, axis=0), axis=1)
        s_s = np.concatenate(([0.0], np.cumsum(d_s)))
        u_s = s_s / s_s[-1] if s_s[-1] > 1e-9 else np.linspace(0.0, 1.0, len(seed))
        ref = np.column_stack(
            [np.interp(u_pos, u_s, seed[:, j]) for j in range(seed.shape[1])]
        )
        lo, hi = (np.asarray(v, dtype=float) for v in self.joint_limits()["position"])
        wraps = (hi - lo) >= 2 * math.pi
        diff = pos - ref
        diff = np.where(wraps, (diff + math.pi) % (2 * math.pi) - math.pi, diff)
        return float(np.abs(diff).max())

    def _verify_seed_homotopy(
        self, positions, seed_ctrl, n_arc=20, n_blend=11, max_end_gap_rad=None
    ):
        """Conservative straight-line homotopy check between `positions` and
        `seed_ctrl` in the current collision world.

        Returns `(refusal_reason, skipped_reason)`, each None when it does not
        apply: `(None, None)` passed, `(reason, None)` refuse the plan,
        `(None, reason)` the two paths' ends are too far apart to compare, so
        nothing was checked.

        A homotopy of PATHS is only defined with both ends held fixed, and the
        plan's ends are not the seed's: `_prepare_seed_traj` anchors the seed's
        start to the start state, but a pose goal's plan can end on a different
        IK branch of the same pose than the seed does. So the seed's ends are
        pinned onto the plan's with a linear-in-u correction before sampling,
        which collapses H(0, lam) and H(1, lam) onto the plan's own endpoints:
        a blend between two unrelated end configurations (which can sweep
        through self-collision) can no longer be reported as a crossing. When
        that correction would be larger than `max_end_gap_rad` (default
        `SEED_HOMOTOPY_END_GAP_RAD`), the pinned seed is no longer the path the
        caller sent, so the check is skipped rather than refusing the plan.

        Samples the straight-line homotopy sheet H(u, lam) = (1-lam)*seed(u) +
        lam*plan(u) across normalized joint-space arc length u in [0, 1] and
        lam in [0, 1] in one batched `_feasible` check. A clear sheet shows the
        plan is homotopic to the seed (on the sampled grid). This check is
        conservative: a blocked straight-line sheet does not prove a homotopy
        class switch (a valid curved deformation around a non-convex obstacle
        can still be refused).

        A grazing seed pushed outward monotonically on the same side
        (`infeasible -> ... -> feasible`) is allowed. If the planned endpoint
        at `lam=1` is reported infeasible (including when `check_constraints`
        raises and `_feasible` returns all-False), the check fails closed.
        """
        pos = np.asarray(positions, dtype=float)
        seed = np.asarray(seed_ctrl, dtype=float)
        if len(pos) < 2 or len(seed) < 2:
            return None, None
        k_pts = max(2, min(int(n_arc), len(pos)))
        u_grid = np.linspace(0.0, 1.0, k_pts)

        def _at_arc(arr):
            d = np.linalg.norm(np.diff(arr, axis=0), axis=1)
            s = np.concatenate(([0.0], np.cumsum(d)))
            u = s / s[-1] if s[-1] > 1e-9 else np.linspace(0.0, 1.0, len(arr))
            return np.column_stack(
                [np.interp(u_grid, u, arr[:, j]) for j in range(arr.shape[1])]
            )

        p_u = _at_arc(pos)
        s_u = _at_arc(seed)
        # Align continuous joints onto p_u's branch so H(u, lam) interpolates the short way
        lo, hi = (np.asarray(v, dtype=float) for v in self.joint_limits()["position"])
        wraps = (hi - lo) >= 2 * math.pi
        turns = np.round((p_u - s_u) / (2 * math.pi))
        s_u = np.where(wraps, s_u + 2 * math.pi * turns, s_u)

        # Pin the seed's ends onto the plan's (fixed-endpoint homotopy). Both
        # gaps are what the plan did NOT get from the seed: the start gap is
        # whatever survived anchoring, the end gap is the IK branch (or joint
        # goal) trajopt chose. A gap too big to pin leaves the paths
        # incomparable: skip, do not refuse.
        gap_0 = p_u[0] - s_u[0]
        gap_1 = p_u[-1] - s_u[-1]
        gap = float(max(np.abs(gap_0).max(), np.abs(gap_1).max()))
        tol = SEED_HOMOTOPY_END_GAP_RAD if max_end_gap_rad is None else max_end_gap_rad
        if gap > tol:
            return None, (
                "homotopy check skipped: the plan ends %.1f deg from seed_traj "
                "(limit %.1f deg), too far to compare the two paths' classes"
                % (math.degrees(gap), math.degrees(tol))
            )
        s_u = s_u + (1.0 - u_grid)[:, None] * gap_0 + u_grid[:, None] * gap_1

        lams = np.linspace(0.0, 1.0, int(n_blend))
        # (k_pts, n_blend, dof)
        sheet = (1.0 - lams[None, :, None]) * s_u[:, None, :] + lams[
            None, :, None
        ] * p_u[:, None, :]
        feas = self._feasible(sheet.reshape(-1, pos.shape[1])).reshape(k_pts, len(lams))
        for idx in range(k_pts):
            row = feas[idx]
            if not row[-1]:
                return (
                    "cannot verify homotopy with seed_traj: planned state at "
                    "%.0f%% along the path failed the feasibility check "
                    "(conservative straight-line check)" % (100.0 * u_grid[idx],),
                    None,
                )
            # Find first feasible state along lam: once feasible, any later
            # infeasible state before the feasible plan at lam=1 blocks the
            # straight-line deformation between seed(u) and plan(u).
            first_ok = int(np.argmax(row))
            if first_ok < len(row) - 1 and not row[first_ok:].all():
                return (
                    "cannot verify homotopy with seed_traj: straight-line blend "
                    "crossed an obstacle at %.0f%% along the path (conservative "
                    "check)" % (100.0 * u_grid[idx],),
                    None,
                )
        return None, None

    @staticmethod
    def _seed_fallback_worthwhile(status):
        """Whether retrying with cuRobo's default seeds could succeed after a
        seeded attempt failed. Skip retries for start-state or IK failures that
        do not depend on the trajectory seed."""
        s = str(status).upper().replace(" ", "_")
        return not any(k in s for k in ("INVALID_START", "IK_FAIL", "NO_IK"))

    @contextlib.contextmanager
    def _seed_trajopt(self, seed_curobo):
        """For the block, warm-start ALL parallel seed slots of cuRobo's
        initial trajectory optimization pass with `seed_curobo` (cuRobo cspace
        order, `(M, dof)`).

        Filling all seed slots avoids competing default linear seeds pulling
        the solution into a different homotopy class; if the all-seed solve
        fails, callers fall back to cuRobo's default seeds.

        Each slot KEEPS its own final state where cuRobo built one (a pose
        goal's per-slot IK solution, including the ones `preferred` /
        `preferred_exact` steered): the seed sets the shape of the path, not
        the IK branch it ends on. See the splice below.

        cuRobo v0.7.8's `plan_single` and `plan_single_js` take no seed
        trajectory argument; shadowing `MotionGen._solve_trajopt_from_solve_state`
        on the instance lets us fill the seed batch on `trajopt_solver` and
        `js_trajopt_solver` while leaving `finetune_*_solver` untouched and
        preserving CUDA graph shapes (`num_seeds` unchanged). Removed in
        `finally`.
        """
        if seed_curobo is None:
            yield
            return
        mg = self._motion_gen
        orig = mg._solve_trajopt_from_solve_state

        def solve_trajopt(
            goal,
            solve_state,
            act_seed=None,
            use_nn_seed=False,
            return_all_solutions=False,
            seed_success=None,
            newton_iters=None,
            trajopt_instance=None,
            num_seeds_override=None,
        ):
            inst = mg.trajopt_solver if trajopt_instance is None else trajopt_instance
            finetune_solvers = (
                getattr(mg, "finetune_trajopt_solver", None),
                getattr(mg, "finetune_js_trajopt_solver", None),
            )
            if inst not in finetune_solvers:
                resampled = _resample_seed_traj(seed_curobo, inst.action_horizon)
                seed_t = self._tensor(resampled)
                if act_seed is None:
                    n_seeds = (
                        solve_state.num_trajopt_seeds
                        if num_seeds_override is None
                        else num_seeds_override
                    )
                    act_seed = (
                        seed_t.view(1, 1, inst.action_horizon, seed_t.shape[-1])
                        .repeat(n_seeds, 1, 1, 1)
                        .contiguous()
                    )
                else:
                    # cuRobo already built one seed per slot, each ENDING at
                    # one of the goal's IK solutions (the ones `_ik_toward`
                    # steered with `preferred` / `preferred_exact`, and the
                    # exact preset HOLD_LEVEL plans to). Overwriting a slot
                    # whole would throw that end away and let the seed pick
                    # the end branch. Splice instead: every slot follows the
                    # seed, then turns onto its OWN goal over the last
                    # SEED_SPLICE_TAIL of the horizon. The turn is confined to
                    # the tail so that a slot whose IK goal sits on a far
                    # branch does not drag the whole seed (and the homotopy
                    # class it was sent for) across the scene with it.
                    act_seed = act_seed.clone()
                    ramp = self._tensor(_splice_ramp(inst.action_horizon))
                    if act_seed.ndim == 4:
                        goal_q = act_seed[:, 0, -1:, :]  # (n_seeds, 1, dof)
                        act_seed[:, 0, :, :] = seed_t + ramp * (goal_q - seed_t[-1:])
                    elif act_seed.ndim == 3:
                        goal_q = act_seed[:, -1:, :]
                        act_seed[:, :, :] = seed_t + ramp * (goal_q - seed_t[-1:])
            return orig(
                goal,
                solve_state,
                act_seed=act_seed,
                use_nn_seed=use_nn_seed,
                return_all_solutions=return_all_solutions,
                seed_success=seed_success,
                newton_iters=newton_iters,
                trajopt_instance=trajopt_instance,
                num_seeds_override=num_seeds_override,
            )

        mg._solve_trajopt_from_solve_state = solve_trajopt
        try:
            yield
        finally:
            del mg._solve_trajopt_from_solve_state

    def _reset_pose_cost_metric(self):
        from curobo.rollout.cost.pose_cost import PoseCostMetric

        self._motion_gen.update_pose_cost_metric(PoseCostMetric.reset_metric())

    def _verify_hold(self, traj, goal_wxyz, constraint):
        """None if the trajectory honoured the hold, else why it did not.

        Measures the held deviation from the goal orientation with the SAME
        metric the start check uses, so one tolerance means one thing.

        Then checks that the plan ENDS at the goal's full orientation, yaw
        included. LEVEL frees yaw along the way, never at the goal: cuRobo's
        terminal cost keeps full weights, but its own success test allows
        sin(err/2) < 0.05 (about 5.7 deg), so a plan it calls successful can
        still miss the requested yaw by more than this tolerance.

        ONE kinematics call for the whole trajectory, then numpy: the joint
        reorder is a precomputed index permutation and the quaternion maths is
        vectorised. A per-waypoint Python loop would put ~100 GPU round trips
        on the planning path, which is not an acceptable cost for a check that
        runs on every constrained plan.
        """
        if traj is None or traj.n_points == 0:
            return None
        # controller order -> cuRobo cspace order, as an index permutation
        # rather than _to_curobo_order's per-row dict rebuild.
        idx = [self.joint_names.index(n) for n in self._curobo_joint_names]
        # ascontiguousarray is REQUIRED, not defensive. cuRobo's fused
        # kinematics kernel asserts joint_vec.is_contiguous(), and the tensor
        # built from this column selection arrives non-contiguous, so the
        # batched call dies with an INTERNAL ASSERT FAILED from
        # kinematics_fused_kernel.cu. The single-row fk() path never hit it.
        # Measured in the container: as-is contiguous=False -> assert;
        # ascontiguousarray -> (N, 4) quaternions back.
        rows = np.ascontiguousarray(np.asarray(traj.positions, dtype=float)[:, idx])
        state = self._motion_gen.kinematics.get_state(self._tensor(rows))
        wxyz = state.ee_quaternion.detach().cpu().numpy().astype(float)
        dev = self._hold_deviation_batch(
            wxyz, geometry.wxyz_to_xyzw(goal_wxyz), constraint
        )
        worst_k = int(np.argmax(dev))
        worst = float(dev[worst_k])
        tol = self.constraint_tolerance_rad
        if worst <= tol:
            end = float(
                self._hold_deviation_batch(
                    wxyz[-1:],
                    geometry.wxyz_to_xyzw(goal_wxyz),
                    PoseConstraint(hold=constraints.HOLD_FIXED),
                )[0]
            )
            if end <= tol:
                return None
            return (
                "the plan ends %.2f deg from the goal orientation (limit "
                "%.2f). The '%s' hold frees nothing at the goal: every "
                "component of the goal orientation, yaw included, must be "
                "reached." % (math.degrees(end), math.degrees(tol), constraint.name())
            )
        what = (
            "tilt (roll/pitch)"
            if constraint.hold == constraints.HOLD_LEVEL
            else "orientation"
        )
        return (
            "the plan does not honour the '%s' hold: worst %s deviation "
            "%.2f deg at waypoint %d of %d (limit %.2f). cuRobo's hold is a "
            "cost, not a clamp, so a plan can come back having bent it; this "
            "refuses rather than executing it."
            % (
                constraint.name(),
                what,
                math.degrees(worst),
                worst_k,
                traj.n_points,
                math.degrees(tol),
            )
        )

    def plan_to_joints(self, q_goal, start, method=None, hold=None, seed_traj=None):
        """Plan a collision-free trajectory to a joint configuration.

        method 'auto' (default): try native plan_single_js — exact joint
        goal, no elbow-family surprises (verified working on the Jetson's
        torch 2.10 jp6/cu126 wheel; the graph fallback that killed it on
        older wheels stays hard-disabled either way) — and on any failure
        fall back to 'fk_pose'. method 'fk_pose': plan in POSE space to the
        FK of q_goal; reaches the same tool pose but redundancy may land a
        DIFFERENT joint vector — goal_mismatch_rad records the gap, check
        it before executing anything that assumes specific joints. method
        'js': force native plan_single_js with no fallback (what 'auto'
        tries first).

        hold: None or constraints.HOLD_NONE plans as above. HOLD_LEVEL
        carries a held object to the preset q_goal without changing its
        tilt: the tool goes to q_goal's tool position, keeping the start's
        tilt and turned about vertical to q_goal's heading, with the arm
        (joints 1-4) in q_goal's shape and the wrist rolled to fit, so the
        END IS NOT q_goal (`method` does not apply). goal_mismatch_rad is
        then the gap to the configuration it planned to, and `note` says how
        far the end is from q_goal. Refused as PRESET_SHAPE when the arm would end more
        than max_preset_shape_deg from q_goal's shape, IK_FAIL when the
        position is out of reach at the start's tilt. Any other hold
        (HOLD_FIXED included: a preset cannot keep the whole orientation)
        is BAD_CONSTRAINT.

        seed_traj: as plan_to_pose's — a nominal joint-space path warm-starting
        every trajopt seed slot, anchored to `start`, shaping the path without
        deciding the configuration it ends in (so a HOLD_LEVEL preset, which
        plans with preferred_exact, still ends in the preset's shape).
        """
        if not self._world_ready:
            return PlanResult.failure("WORLD_UNAVAILABLE", _WORLD_UNAVAILABLE)
        if hold not in (None, constraints.HOLD_NONE, constraints.HOLD_LEVEL):
            return PlanResult.failure(
                "BAD_CONSTRAINT",
                "a joint goal's hold must be HOLD_NONE (0) or HOLD_LEVEL (1), "
                "got %r" % (hold,),
            )
        t0 = time.monotonic()
        q_goal = [float(v) for v in q_goal]
        if len(q_goal) != len(self.joint_names):
            raise ValueError(
                "q_goal has %d values for %d joints"
                % (len(q_goal), len(self.joint_names))
            )
        q_goal = self._nearest_branch(q_goal, [float(v) for v in start])
        q_goal, err = self._clamp_to_limits(q_goal, "goal")
        if err is not None:
            return PlanResult.failure(*err)
        start, err = self._clamp_to_limits(start, "start")
        if err is not None:
            return PlanResult.failure(*err)
        seed_ctrl, seed_curobo, err = self._prepare_seed_traj(seed_traj, start)
        if err is not None:
            return PlanResult.failure(*err)
        if hold == constraints.HOLD_LEVEL:
            return (
                self._plan_held_preset(q_goal, start, t0)
                if seed_traj is None
                else self._plan_held_preset(q_goal, start, t0, seed_traj=seed_traj)
            )
        method = method or self.joint_space_method
        seed_kw = {} if seed_traj is None else {"seed_traj": seed_traj}

        if method == "auto":
            res = self.plan_to_joints(q_goal, start=start, method="js", **seed_kw)
            if res.success or res.status == "HOMOTOPY_VIOLATED":
                return res
            # the error too: it names the boxes the joint goal reaches into,
            # which the fallback's result, about a pose, cannot
            log.warning(
                "plan_single_js failed (%s: %s) — falling back to FK-pose planning",
                res.status,
                res.error,
            )
            res = self.plan_to_joints(q_goal, start=start, method="fk_pose", **seed_kw)
            res.timing = time.monotonic() - t0
            return res
        if method == "js":
            goal = self._curobo_state(q_goal)
            seed_fallback = False
            try:
                if self.reseed_each_plan:
                    self._motion_gen.reset(reset_seed=True)
                with self._seed_trajopt(seed_curobo):
                    result = self._motion_gen.plan_single_js(
                        self._start_state(start), goal, self._plan_config()
                    )
                if (
                    seed_curobo is not None
                    and not bool(result.success.item())
                    and self._seed_fallback_worthwhile(result.status)
                ):
                    log.warning(
                        "seeded plan_single_js failed (%s) — falling back to default seeds",
                        result.status,
                    )
                    if self.reseed_each_plan:
                        self._motion_gen.reset(reset_seed=True)
                    result = self._motion_gen.plan_single_js(
                        self._start_state(start), goal, self._plan_config()
                    )
                    seed_fallback = bool(result.success.item())
            except Exception as exc:
                return PlanResult.failure(
                    "EXCEPTION",
                    "cuRobo plan_single_js raised: %s" % exc,
                    timing=time.monotonic() - t0,
                )
            res = self._finish(result, t0, q_goal=q_goal)
            if res.success and seed_ctrl is not None and res.joint_traj is not None:
                bad, skipped = self._verify_seed_homotopy(
                    res.joint_traj.positions, seed_ctrl
                )
                if bad is not None:
                    return PlanResult.failure(
                        "HOMOTOPY_VIOLATED", bad, timing=time.monotonic() - t0
                    )
                if skipped is not None:
                    log.warning("%s", skipped)
                res.seed_homotopy_skipped = skipped
                res.seed_deviation_rad = self._seed_deviation(
                    res.joint_traj.positions, seed_ctrl
                )
                res.seed_fallback = seed_fallback
            return self._with_failure_note(res, result, start, q_goal=q_goal)
        if method == "fk_pose":
            pos, wxyz = self.fk(q_goal, quat_order="wxyz")
            res = self.plan_to_pose(
                pos,
                wxyz,
                start=start,
                quat_order="wxyz",
                apply_tool_correction=False,
                **seed_kw,
            )
            res.timing = time.monotonic() - t0
            if res.joint_traj is not None:
                res.goal_mismatch_rad = float(
                    np.abs(res.final_joints - np.asarray(q_goal)).max()
                )
            return res
        raise ValueError(
            "joint-space method must be 'auto', 'js', or 'fk_pose', got %r" % method
        )

    def _plan_held_preset(self, preset, start, t0, seed_traj=None):
        """plan_to_joints(preset, start, hold=HOLD_LEVEL), both checked."""
        from curobo.types.math import Pose

        lo, hi = self.joint_limits()["position"]
        continuous = hi - lo >= 2 * math.pi
        dof = len(self.joint_names)
        # the raw ee_link pose, as FK gives it: no tool correction
        pos, preset_xyzw = self.fk(preset)
        xyzw = held_preset.level_target_quat(self.fk(start)[1], preset_xyzw)
        # IK's answers nearest the preset: it is their null-space target and
        # seed. cuRobo returns at most one answer per seed.
        seed = self._to_curobo_order(preset)
        try:
            if self.reseed_each_plan:
                self._motion_gen.reset(reset_seed=True)
            ik = self._motion_gen.ik_solver.solve_single(
                Pose(
                    position=self._tensor([pos]),
                    quaternion=self._tensor([geometry.xyzw_to_wxyz(xyzw)]),
                ),
                retract_config=self._tensor([seed]),
                seed_config=self._tensor([[seed]]),
                return_seeds=min(self.held_preset_ik_answers, self.num_ik_seeds or 32),
            )
        except Exception as exc:
            return PlanResult.failure(
                "EXCEPTION",
                "cuRobo IK raised: %s" % exc,
                timing=time.monotonic() - t0,
            )
        sols = ik.solution.detach().cpu().numpy().reshape(-1, dof)
        ok = ik.success.detach().cpu().numpy().reshape(-1).astype(bool)
        # shape maths in cuRobo's cspace order (the robot file's, base to tip):
        # joint_names may reorder the joints, but "joints 1-4" are the chain's
        to_controller = [self._curobo_joint_names.index(n) for n in self.joint_names]
        to_curobo = [self.joint_names.index(n) for n in self._curobo_joint_names]
        sols = sols[ok]
        preset_c, continuous_c = np.asarray(seed, dtype=float), continuous[to_curobo]
        if not len(sols):
            return PlanResult.failure(
                "IK_FAIL",
                "no collision-free IK answer for the preset's tool position at the "
                "start's tilt",
                timing=time.monotonic() - t0,
            )
        goal, arm_deg = held_preset.choose_goal_config(
            sols, preset_c, continuous_c, max_deg=self.max_preset_shape_deg
        )
        goal = goal[to_controller]
        if arm_deg > self.max_preset_shape_deg:
            return PlanResult.failure(
                "PRESET_SHAPE",
                "at the start's tilt the preset's tool position is at best "
                "%.1f deg from the preset's arm shape (joints 1-4; "
                "max_preset_shape_deg %.1f)" % (arm_deg, self.max_preset_shape_deg),
                timing=time.monotonic() - t0,
            )
        held_kw = {} if seed_traj is None else {"seed_traj": seed_traj}
        res = self.plan_to_pose(
            pos,
            xyzw,
            start,
            apply_tool_correction=False,
            constraint=PoseConstraint(hold=constraints.HOLD_LEVEL),
            preferred=goal.tolist(),
            preferred_exact=True,
            **held_kw,
        )
        res.timing = time.monotonic() - t0
        if not res.success or res.final_joints is None:
            return res
        # plan_to_pose measured the end to `goal`: that is this goal's gap,
        # and the caller sent no preferred configuration
        res.goal_mismatch_rad, res.preferred_mismatch_rad = (
            res.preferred_mismatch_rad,
            None,
        )
        end = np.asarray(res.final_joints, dtype=float)[to_curobo]
        end_arm_deg = held_preset.arm_distance_deg(end, preset_c, continuous_c)
        if end_arm_deg > self.max_preset_shape_deg:
            # the guard above checked the IK goal; this is where the plan ends
            return PlanResult.failure(
                "PRESET_SHAPE",
                "the held plan ends %.1f deg from the preset's arm shape "
                "(joints 1-4; max_preset_shape_deg %.1f)"
                % (end_arm_deg, self.max_preset_shape_deg),
                timing=res.timing,
            )
        res.note = "arm (joints 1-4) %.1f deg and wrist %.1f deg from the preset" % (
            end_arm_deg,
            held_preset.arm_distance_deg(
                end[4:], preset_c[4:], continuous_c[4:], arm_joints=dof - 4
            ),
        )
        return res

    def blend_legs(
        self, legs, blend_radii, speed_scales=None, holds=None, hold_orientations=None
    ):
        """ONE trajectory through `legs` (types.Trajectory, each from rest to
        rest, leg k+1 planned from where leg k ends: plans from plan_to_pose /
        plan_to_joints), the arm passing junction k (the end of leg k) still
        moving where blend_radii[k] (m) > 0, and stopping on it where it is 0.

        speed_scales: per leg, (0, 1] of its planned speed (retime.py),
        default all 1; a leg not on this planner's dt is resampled onto it.
        holds: per leg, the PoseConstraint it was planned under, or None
        (the default); a held leg keeps its hold through its overlaps too.
        hold_orientations: per leg, the orientation (xyzw) its hold keeps,
        its goal's as plan_to_pose was given it (normalised and tool-spun as
        plan_to_pose does), or None; read only for held legs. Default for a
        held leg, its planned end (within constraint tolerance of its goal).

        Legs are overlapped in time (blend.py). Each junction's overlap is the
        longest (bisected) whose window:
          - keeps the joint velocity and acceleration limits;
          - keeps the tool within blend_radii[k] of the junction's waypoint
            (the end of leg k) and of the planned path;
          - keeps the hold of each held leg in it, measured as plan_to_pose
            measures it, against that leg's hold orientation;
          - passes cuRobo's constraint check (collision, self-collision,
            position limits) at every state.
        The whole trajectory is then validated and re-checked like any plan.
        corners_m on the result: per junction, how close the tool comes to
        the waypoint (0 where it stops).
        """
        if not self._world_ready:
            return PlanResult.failure("WORLD_UNAVAILABLE", _WORLD_UNAVAILABLE)
        t0 = time.monotonic()
        n = len(legs)
        if not legs:
            return PlanResult.failure("BAD_LEG", "no legs")
        scales = [1.0] * n if speed_scales is None else [float(s) for s in speed_scales]
        holds = [None] * n if holds is None else list(holds)
        refs = [None] * n if hold_orientations is None else list(hold_orientations)
        if (
            len(blend_radii) != n - 1
            or len(scales) != n
            or len(holds) != n
            or len(refs) != n
        ):
            return PlanResult.failure(
                "BAD_LEG",
                "%d legs need %d blend radii, and %d speed scales, holds and hold "
                "orientations, got %d, %d, %d and %d"
                % (n, n - 1, n, len(blend_radii), len(scales), len(holds), len(refs)),
            )
        radii = [float(r) for r in blend_radii]
        for k, r in enumerate(radii):
            if not (math.isfinite(r) and r >= 0.0):
                return PlanResult.failure(
                    "BAD_LEG",
                    "junction %d: blend radius %r must be finite and >= 0" % (k + 1, r),
                )
        sampled = []
        for k, (leg, s) in enumerate(zip(legs, scales)):
            what = "leg %d/%d" % (k + 1, n)
            if (
                list(leg.joint_names) != list(self.joint_names)
                or leg.velocities is None
            ):
                return PlanResult.failure(
                    "BAD_LEG",
                    "%s: velocities for joints [%s] expected"
                    % (what, ", ".join(self.joint_names)),
                )
            if not (
                np.isfinite(leg.positions).all() and np.isfinite(leg.velocities).all()
            ):
                return PlanResult.failure(
                    "BAD_LEG", "%s: non-finite positions or velocities" % what
                )
            if leg.n_points < 2:
                return PlanResult.failure(
                    "BAD_LEG",
                    "%s: %d point(s), a leg needs at least 2" % (what, leg.n_points),
                )
            held = holds[k] is not None and holds[k].hold != constraints.HOLD_NONE
            if not held:
                refs[k] = None  # read only for a held leg
            elif refs[k] is not None:
                # as plan_to_pose takes a goal: normalised, then the tool spin
                wxyz = geometry.xyzw_to_wxyz(refs[k])
                norm = float(np.linalg.norm(wxyz))
                if not norm >= 1e-6:
                    return PlanResult.failure(
                        "BAD_LEG",
                        "%s: hold orientation %r has no length" % (what, refs[k]),
                    )
                wxyz = [v / norm for v in wxyz]
                if self.tool_spin_deg:
                    wxyz = geometry.spin_about_tool(wxyz, self.tool_spin_deg)
                refs[k] = geometry.wxyz_to_xyzw(wxyz)
            if not 0.0 < s <= 1.0:
                return PlanResult.failure(
                    "BAD_LEG", "%s: speed scale %g is outside (0, 1]" % (what, s)
                )
            rest = np.abs(leg.velocities[[0, -1]]).max()
            if rest > LEG_REST_RAD_S:
                return PlanResult.failure(
                    "BAD_LEG",
                    "%s: starts or ends moving (%.3f rad/s): legs must be rest to rest"
                    % (what, rest),
                )
            gap = (
                np.abs(leg.positions[0] - legs[k - 1].positions[-1]).max() if k else 0.0
            )
            if gap > LEG_JOIN_RAD:
                return PlanResult.failure(
                    "BAD_LEG",
                    "%s: starts %.4f rad from where leg %d ends: plan each leg from "
                    "the one before's last point" % (what, gap, k),
                )
            leg = leg.scaled(s)
            if abs(leg.dt - self.interpolation_dt) > 1e-9:
                sampled.append(
                    blend.resample(
                        leg.positions, leg.velocities, leg.dt, self.interpolation_dt
                    )
                )
            elif leg.accelerations is not None:
                sampled.append((leg.positions, leg.velocities, leg.accelerations))
            else:  # derived, so the acceleration limits are still checked
                a = np.gradient(leg.velocities, leg.dt, axis=0)  # >= 2 points
                sampled.append((leg.positions, leg.velocities, a))
        legs = sampled

        lim = self.joint_limits()
        tol = self.constraint_tolerance_rad
        lengths = [len(p) for p, _, _ in legs]
        tool = [self._tool_poses(p) for p, _, _ in legs]  # per leg: (positions, wxyz)

        def window_poses(k, overlaps, p):
            """(states' indices, tool positions, tool wxyz) in junction k's window."""
            w = blend.window(lengths, overlaps, k)
            pos, wxyz = self._tool_poses(p[w])
            return np.arange(w.start, w.stop), pos, wxyz

        def corner(pos, k):
            """How close the tool comes to junction k's waypoint."""
            return float(np.linalg.norm(pos - tool[k][0][-1], axis=1).min())

        def accept(k, overlaps):
            p, v, a = blend.blend(legs, overlaps)
            w = blend.window(lengths, overlaps, k)
            if (np.abs(v[w]) > lim["velocity"]).any():
                return False
            if (np.abs(a[w]) > lim["acceleration"]).any():
                return False
            i, pos, wxyz = window_poses(k, overlaps, p)
            if corner(pos, k) > radii[k]:
                return False
            # off the path: at each state, from the nearer of the two planned
            # states it was summed from (each is on the path, so this bounds it)
            o = blend.offsets(lengths, overlaps)
            gap_a = np.linalg.norm(pos - tool[k][0][i - o[k]], axis=1)
            gap_b = np.linalg.norm(pos - tool[k + 1][0][i - o[k + 1]], axis=1)
            if np.minimum(gap_a, gap_b).max() > radii[k]:
                return False
            for j in (k, k + 1):
                if holds[j] is not None and holds[j].hold != constraints.HOLD_NONE:
                    goal = refs[j]
                    if goal is None:
                        goal = geometry.wxyz_to_xyzw(tool[j][1][-1])
                    if self._hold_deviation_batch(wxyz, goal, holds[j]).max() > tol:
                        return False
            return bool(self._feasible(p[w]).all())

        caps = blend.max_overlaps(lengths, [r > 0.0 for r in radii])
        overlaps = blend.choose_overlaps(caps, accept)
        p, v, a = blend.blend(legs, overlaps)
        traj = Trajectory(
            joint_names=list(self.joint_names),
            positions=p,
            velocities=v,
            accelerations=a,
            dt=self.interpolation_dt,
            frame_id=self.base_frame,
        )
        problems = validate_trajectory(
            traj,
            lim["position"],
            lim["velocity"],
            acceleration_limits=lim["acceleration"],
        )
        feasible = self._feasible(p)
        if not feasible.all():
            problems.append(
                "constraint re-check flagged %d/%d states infeasible"
                % ((~feasible).sum(), feasible.size)
            )
        if problems:
            return PlanResult.failure(
                "LIBRARY_VALIDATION_FAILED",
                "plan rejected by post-validation: " + "; ".join(problems),
                timing=time.monotonic() - t0,
            )
        corners = [
            corner(window_poses(k, overlaps, p)[1], k) if m else 0.0
            for k, m in enumerate(overlaps)
        ]
        return PlanResult(
            success=True,
            joint_traj=traj,
            timing=time.monotonic() - t0,
            error=None,
            status="OK",
            validated=True,
            final_joints=p[-1].copy(),
            corners_m=corners,
        )

    def update_world(self, world, ignore=()):
        """Replace the scene of the collision world. The layers the planner
        config lists stay. A successful push clears all added boxes.

        world: a scene YAML path/name, a Scene, or a list of obstacle dicts
        ({'name', 'position', and 'dims' | 'type'+'radius'(+'height')}).
        ignore: names to leave out of this world only: props (the object
        being reached for) and excludable layers ({'person'}). A bare
        string is one name.
        Refused before cuRobo sees it, so the world installed before stays:
        whatever compose_cuboids refuses (empty worlds and cache overflow
        among it — both silent or cryptic failures inside cuRobo v0.7.8),
        and a layer box that reaches into the arm's fixed spheres.
        """
        if isinstance(world, Scene):
            scene = world
            if scene.base_frame != self.base_frame:
                raise ValueError(
                    "scene base_frame is %r, expected %r (the planning frame)"
                    % (scene.base_frame, self.base_frame)
                )
        elif isinstance(world, (list, tuple)):
            scene = scene_from_obstacles(world, base_frame=self.base_frame)
        else:
            scene = load_scene(
                resolve_config(world, relative_to=self._config_dir, search_cwd=False),
                frame=self.base_frame,
            )
        names = (ignore,) if isinstance(ignore, str) else tuple(sorted(ignore))
        cuboids, sources = self._compose(scene, ignore=names)
        self._install(scene, cuboids, sources, ignore=names)
        log.info(
            "Collision world: %s%s",
            self.world_summary(),
            " (ignoring: %s)" % ", ".join(names) if names else "",
        )

    def _install(self, scene, cuboids, sources, *, added=(), ignore=()):
        self._check_fixed_spheres(cuboids, sources, scene)
        world = to_world_config(cuboids) if cuboids else None
        try:
            self._write_world(world)
        except Exception:
            # cuRobo can raise after changing part or all of the cache.
            self._world_ready = False
            try:
                previous = self._world_cuboids
                self._write_world(to_world_config(previous) if previous else None)
            except Exception as recovery:
                raise RuntimeError(
                    "%s: could not restore the previous world: %s"
                    % (_WORLD_UNAVAILABLE, recovery)
                ) from recovery
            self._world_ready = True
            raise
        self._scene = scene
        self._added = added
        self._world_ignore = ignore
        self._world_cuboids, self._world_sources = cuboids, sources
        self._world_ready = True

    def _write_world(self, world):
        if world is None:
            # An empty load would leave stale boxes enabled. Clearing the
            # cache alone would leave the roadmap from the old world.
            self._motion_gen.clear_world_cache()
            self._motion_gen.reset(reset_seed=False)
        else:
            self._motion_gen.update_world(world)

    def add_obstacles(self, obstacles):
        """Add boxes to the current scene: the world keeps everything it
        had and gains these. reset() drops them, as does any update_world,
        which replaces the scene they joined.

        obstacles: dicts in the scene YAML's obstacle schema ({'name',
        'position', 'dims', optional 'rpy_deg'}), in the planning frame.
        Validation failures, including a name already in the world,
        leave the collision cache untouched.
        Composed without `ignore`: a layer the last update_world left out
        is back. A dim of 0 is refused here, though a scene file may hold
        one: padded, it would be a 4 cm box, where a box without a size is
        a caller's bug.
        """
        self._install_added(self._added + self._parse_added(obstacles))

    def update_scene(self, boxes=(), remove=(), replace=False):
        """Edit the added boxes shared with add_obstacles, by name.

        With replace=True, boxes are the entire pool and remove must be empty.
        Otherwise, each name in boxes or remove must already be in the pool.
        The base scene and its active exclusions stay as installed.
        """
        boxes = self._parse_added(boxes)
        remove = tuple(remove)
        names = [box.name for box in boxes] + list(remove)
        if len(names) != len(set(names)):
            raise ValueError("a box name appears more than once in the request")
        if replace:
            if remove:
                raise ValueError("'remove' requires replace=False")
            added = boxes
        else:
            if not names:
                if not self._world_ready:
                    raise RuntimeError(_WORLD_UNAVAILABLE)
                return
            added_by_name = {box.name: box for box in self._added}
            unknown = sorted(set(names) - added_by_name.keys())
            if unknown:
                raise ValueError("not an added box: %s" % ", ".join(map(repr, unknown)))
            added_by_name.update((box.name, box) for box in boxes)
            for name in remove:
                del added_by_name[name]
            added = tuple(added_by_name.values())
        self._install_added(added, ignore=self._world_ignore, allow_empty=True)

    @staticmethod
    def _parse_added(obstacles):
        boxes = tuple(Obstacle(dict(o)) for o in obstacles)
        for box in boxes:
            if not all(d > 0 for d in box.dims):
                raise ValueError(
                    "box %r: 'dims' must be greater than 0, got %r"
                    % (box.name, box.dims)
                )
        return boxes

    def _scene_with_added(self, added):
        scene = self._scene
        if not added:
            return scene
        return Scene(
            scene.base_frame,
            list(scene.obstacles) + list(added),
            scene.targets,
            scene.objects,
            scene.layers,
        )

    def _install_added(self, added, *, ignore=(), allow_empty=False):
        # An excluded prop or layer still belongs to the base scene.
        if ignore:
            excluded = {
                "obj_" + obj.name for obj in self._scene.objects if obj.name in ignore
            }
            excluded.update(
                "%s/%s" % (layer.name, box.name)
                for layer in select_layers([*self._layers, *self._scene.layers])
                if layer.name in ignore
                for box in layer.obstacles
            )
            conflicts = excluded.intersection(box.name for box in added)
            if conflicts:
                raise ValueError(
                    "added boxes collide with excluded names: %s" % sorted(conflicts)
                )
        scene = self._scene_with_added(added)
        cuboids, sources = self._compose(scene, ignore=ignore, allow_empty=allow_empty)
        self._install(self._scene, cuboids, sources, added=added, ignore=ignore)
        log.info("Collision world: %s", self.world_summary())

    def reset(self):
        """Back to the world loaded at boot: its scene layers and the
        config's layers as loaded then (no file is re-read, so an edit since
        boot does not leak in, and a layer an `ignore=` push left out is
        back) and clears all added boxes. After the world commits, clearing
        the pose cost metric and reseeding cuRobo are best-effort. Plans
        are only repeatable in practice: after a reset a request usually plans the
        same trajectory again, but cuRobo v0.7.8's finetune solvers keep the
        last plan's dt (no public call restores it) and its GPU solve is not
        bit-for-bit repeatable, so plans can differ by ~1e-3 rad. The robot
        model and the warmed-up kernels stay.
        """
        # Not update_world: it refuses a scene with no boxes of its own,
        # which the boot scene of world_empty.yaml + config layers is. It
        # was accepted at boot.
        cuboids, sources = self._compose(self._boot_scene, allow_empty=True)
        self._install(self._boot_scene, cuboids, sources)
        log.info("Collision world: %s", self.world_summary())
        try:
            self._reset_pose_cost_metric()
        except Exception:
            log.exception("Boot world installed, but pose cost metric cleanup failed")
        try:
            self._motion_gen.reset_seed()
        except Exception:
            log.exception("Boot world installed, but reseeding cuRobo failed")

    # ----------------------------------------------------------------- queries
    @property
    def scene(self):
        """Scene and added boxes from the last committed snapshot."""
        return self._scene_with_added(self._added)

    @property
    def world_name(self):
        """The world reference the planner was configured with (a name or
        path string; informational — update_world does not change it)."""
        return str(self._cfg.get("world", ""))

    @property
    def world_boxes(self):
        """The last committed collision world, box by box: [{'name', 'layer',
        'dims', 'pose'}]. 'name' is the box's key in the world ('table',
        'obj_mug', 'person/lap'), 'layer' is 'scene' or the layer the box
        comes from, 'dims' are padded, and 'pose' is [x, y, z, qw, qx, qy,
        qz] in the base frame. If a backend write and its rollback both
        fail, the snapshot is retained for diagnostics and collision
        planning is unavailable until the world is restored."""
        return [
            {
                "name": key,
                "layer": self._world_sources[key],
                "dims": list(box["dims"]),
                "pose": list(box["pose"]),
            }
            for key, box in self._world_cuboids.items()
        ]

    def world_summary(self):
        """Sources of the last committed snapshot (see world_boxes), e.g.
        "25 boxes: scene 0 | config layers: platform 16, person 8 | scene
        layers: floor 1"."""
        return summarize(self._world_sources, [layer.name for layer in self._layers])

    def fk(self, q, quat_order="xyzw"):
        """Forward kinematics of a controller-order joint vector ->
        (position [x,y,z], quaternion in `quat_order`) of the ee_link."""
        state = self._motion_gen.kinematics.get_state(
            self._tensor([self._to_curobo_order(q)])
        )
        pos = [float(v) for v in state.ee_position[0].tolist()]
        wxyz = [float(v) for v in state.ee_quaternion[0].tolist()]
        return pos, (wxyz if quat_order == "wxyz" else geometry.wxyz_to_xyzw(wxyz))

    # The old HOLD_TOL_RAD / HOLD_TOL_M constants are gone: the rotational
    # one became the configurable constraint_tolerance_deg, and the linear one
    # has nothing left to gate now that position is never held.

    def constraint_satisfied_at_start(
        self, start, position, quaternion, constraint, quat_order="xyzw"
    ):
        """Can this constrained plan even be attempted from `start`?

        A hold keeps the held components AT THE GOAL'S VALUE, so a start
        that disagrees with the goal on them asks for two orientations at
        once; 'keep the tool level' is two-phase: level it with an
        unconstrained move, then transport under the hold. cuRobo does not
        check this itself for a base-frame hold (its start check in
        update_pose_cost_metric only runs the orientation test when
        projecting to the goal frame), so this is the only gate.

        `quat_order` describes only the caller's own `quaternion` argument
        (the goal) — the start pose is always read from `fk` in xyzw, so a
        `quat_order="wxyz"` caller never mixes conventions between the two
        operands fed to `rotvec_between`.


        Returns (ok, reason). reason is None when clean, a 'marginal: ...'
        string when inside tolerance but close to it, and an explanation
        when not. There is no longer an out-of-scope case: holds are always
        base-frame, and a via is not judged here at all.
        """
        constraint = constraint or PoseConstraint()
        if not constraint.is_active():
            return True, None
        # No frame branch any more: holds are always base-frame, so there is no
        # "cannot pre-check this mode" case left to decline. And no via branch:
        # a via's hold engages at tstep_fraction, NOT at the start, so folding
        # it in here refused plans that cuRobo accepts happily — a false
        # refusal this check used to emit through the hold-check service.
        try:
            constraint.validate()
        except ValueError as exc:
            return False, str(exc)

        pos = [float(v) for v in position]
        if not all(math.isfinite(v) for v in pos):
            return False, "goal position is non-finite"

        if quat_order == "wxyz":
            goal_quat = geometry.wxyz_to_xyzw(quaternion)
        else:
            goal_quat = [float(v) for v in quaternion]
        if not all(math.isfinite(v) for v in goal_quat):
            return False, "goal quaternion is non-finite"
        quat_norm = math.sqrt(sum(v * v for v in goal_quat))
        if quat_norm < 1e-6:
            # mirrors plan_to_pose's own BAD_GOAL guard on a zero-length
            # quaternion — this pre-check must refuse the same malformed
            # goal, not report a confident "satisfied".
            return False, "goal quaternion is zero-length"

        _cur_pos, cur_quat = self.fk(start, quat_order="xyzw")
        # Via the CLASS, not self: it is a staticmethod, and this method is
        # also called unbound with a stub as `self` in the offline tests.
        err, what = CuRoboPlanner._hold_deviation(cur_quat, goal_quat, constraint)
        tol = self.constraint_tolerance_rad
        ratio = err / tol if tol > 0.0 else 0.0

        if ratio > 1.0:
            return False, (
                "the goal's %s differs from the start by %.2f deg (limit "
                "%.2f): a hold keeps the orientation AT THE GOAL'S VALUE, so "
                "a goal that disagrees with the start is asking for two "
                "different orientations at once. Either pass the start's "
                "orientation as the goal's, or move there with an "
                "unconstrained plan first."
                % (what, math.degrees(err), math.degrees(tol))
            )
        if ratio > 0.8:
            return True, (
                "marginal: the goal's %s is %.2f deg from the start (limit "
                "%.2f, %.0f%% of it)"
                % (what, math.degrees(err), math.degrees(tol), 100.0 * ratio)
            )
        return True, None

    @staticmethod
    def _hold_deviation_batch(a_wxyz, b_xyzw, constraint):
        """Vectorised _hold_deviation: (N,) radians for (N,4) wxyz against one
        xyzw goal.

        Same closed forms as the scalar version, so the two cannot drift apart
        in convention; see _hold_deviation for the derivation. Both measures
        are invariant under conjugating e, which is why `a` may be the
        waypoints here and the current pose in the scalar version.
        """
        ax, ay, az, aw = a_wxyz[:, 1], a_wxyz[:, 2], a_wxyz[:, 3], a_wxyz[:, 0]
        bx, by, bz, bw = [float(v) for v in b_xyzw]
        ew = bw * aw + bx * ax + by * ay + bz * az
        ez = bz * aw - bw * az - bx * ay + by * ax
        if constraint.hold == constraints.HOLD_LEVEL:
            return 2.0 * np.arccos(np.minimum(1.0, np.hypot(ew, ez)))
        return 2.0 * np.arccos(np.minimum(1.0, np.abs(ew)))

    @staticmethod
    def _hold_deviation(quat_a, quat_b, constraint):
        """(radians, what) — how far apart two orientations are, counting only
        what the hold actually holds.

        LEVEL zeroes rz in hold_vec_weight, so cuRobo is indifferent to rotation
        about base Z: it treats the whole ORBIT {Rz(psi) * goal} as satisfying
        the hold. The honest deviation is therefore the geodesic distance from
        the orientation to that orbit,

            d = min over psi of angle(q, Rz(psi) * goal)
              = 2 * acos( sqrt(e_w^2 + e_z^2) )     for e = q (x) conj(goal)

        which has a closed form because maximising |w| of e (x) Rz(-psi) over
        the unit circle (c, s) gives sqrt(e_w^2 + e_z^2) directly.

        It replaces hypot(rx, ry), which was WRONG in exactly the case LEVEL is
        for. That over-reported the true tilt by (psi/2)/sin(psi/2) where psi is
        the yaw difference -- up to 1.571x at psi = 180 deg. Since LEVEL frees
        yaw without bound, large yaw is the normal case, not an edge: a plan
        honouring the hold to a genuine 1.3 deg while yawing 180 deg measured
        2.04 deg and was refused as CONSTRAINT_VIOLATED. Verified against a
        full-circle brute-force minimisation over 200 random orientation pairs,
        agreeing to the brute force's own grid resolution.

        Note the earlier evidence for hypot could not have caught this: a pure
        yaw reads exactly 0 under BOTH formulas (it is the one case where hypot
        is exact), and batch-vs-scalar agreement proves implementation
        consistency, not that the quantity is the right one.

        FIXED holds all three, so it is the full angle, 2 * acos(|e_w|).

        The same measure serves the start check and the trajectory verification,
        so "within tolerance" means one thing.
        """
        ax, ay, az, aw = [float(v) for v in quat_a]
        bx, by, bz, bw = [float(v) for v in quat_b]
        # e = b (x) conj(a), components in the BASE frame -- same convention as
        # geometry.rotvec_between. Only e_w and e_z are needed; both measures
        # below are invariant under conjugating e, so the a/b order is free.
        ew = bw * aw + bx * ax + by * ay + bz * az
        ez = bz * aw - bw * az - bx * ay + by * ax
        if constraint.hold == constraints.HOLD_LEVEL:
            return 2.0 * math.acos(min(1.0, math.hypot(ew, ez))), "tilt"
        return 2.0 * math.acos(min(1.0, abs(ew))), "orientation"

    def joint_limits(self):
        """{'position': (2, dof) [lower; upper], 'velocity': (dof,),
        'acceleration': (dof,)} in CONTROLLER joint order (numpy, radians).
        Positions are the URDF's: cuRobo's own are narrowed by
        joint_limit_margin_rad, which is widened back here."""
        lim = self._motion_gen.kinematics.get_joint_limits()
        order = [self._curobo_joint_names.index(n) for n in self.joint_names]
        pos = lim.position.detach().cpu().numpy()[:, order].astype(float)
        pos += np.array([[-1.0], [1.0]]) * self.joint_limit_margin_rad
        vel = lim.velocity.detach().cpu().numpy().astype(float)
        vmax = (np.abs(vel).max(axis=0) if vel.ndim == 2 else np.abs(vel))[order]
        acc = np.abs(lim.acceleration.detach().cpu().numpy().astype(float))
        amax = (acc.max(axis=0) if acc.ndim == 2 else acc)[order]
        return {"position": pos, "velocity": vmax, "acceleration": amax}

    def check_state_valid(self, q):
        """(feasible, detail) for one controller-order joint vector against
        joint limits, self-collision, and the CURRENT collision world. The
        detail of an infeasible state names the world boxes it reaches
        into, deepest first."""
        if not self._world_ready:
            return False, _WORLD_UNAVAILABLE
        state = self._curobo_state(q)
        try:
            metrics = self._motion_gen.check_constraints(state)
            ok = bool(metrics.feasible.all().item())
        except Exception as exc:
            return False, "check_constraints failed: %s" % exc
        if ok:
            return True, ""
        try:
            hits = self._colliding_boxes(q)
        except Exception as exc:
            # it only explains: the state is infeasible all the same
            return False, (
                "constraint violation at state (attribution unavailable: %s)" % exc
            )
        return False, "constraint violation at state" + (
            "; collides with " + _boxes(hits) if hits else ""
        )

    # ---------------------------------------------------------------- plumbing
    def _tensor(self, data):
        return self._torch.tensor(
            data, device=self._tensor_args.device, dtype=self._tensor_args.dtype
        )

    def _to_curobo_order(self, q):
        """Controller-order joint vector -> cuRobo cspace order (by name —
        cuRobo consumes states in ITS order and never reorders)."""
        by_name = dict(zip(self.joint_names, [float(v) for v in q]))
        return [by_name[n] for n in self._curobo_joint_names]

    def _curobo_state(self, q):
        """Controller-order joint vector -> single-state CuJointState."""
        from curobo.types.robot import JointState as CuJointState

        return CuJointState.from_position(
            self._tensor([self._to_curobo_order(q)]),
            joint_names=list(self._curobo_joint_names),
        )

    def _feasible(self, qs):
        """cuRobo's constraint check (limits, self-collision, the current
        world) of every controller-order state in `qs`, in one batch: (N,)
        bool. A checker failure is every state infeasible (fail closed)."""
        from curobo.types.robot import JointState as CuJointState

        state = CuJointState.from_position(
            self._tensor([self._to_curobo_order(q) for q in qs]),
            joint_names=list(self._curobo_joint_names),
        )
        try:
            metrics = self._motion_gen.check_constraints(state)
        except Exception as exc:
            log.error("check_constraints failed: %s", exc)
            return np.zeros(len(qs), dtype=bool)
        return metrics.feasible.detach().cpu().numpy().reshape(-1).astype(bool)

    def _tool_poses(self, qs):
        """The ee_link's positions (N, 3) and wxyz quaternions (N, 4) at every
        controller-order state in `qs`, in one FK batch."""
        state = self._motion_gen.kinematics.get_state(
            self._tensor([self._to_curobo_order(q) for q in qs])
        )
        return (
            state.ee_position.detach().cpu().numpy().astype(float),
            state.ee_quaternion.detach().cpu().numpy().astype(float),
        )

    def _spheres(self, q):
        """cuRobo's collision spheres at one controller-order joint vector,
        (n, 4) in the base frame: x, y, z and the radius with the robot
        config's buffer. A sphere cuRobo leaves out has a radius <= 0."""
        state = self._motion_gen.kinematics.get_state(
            self._tensor([self._to_curobo_order(q)])
        )
        return state.link_spheres_tensor[0].detach().cpu().numpy().astype(float)

    def _colliding_boxes(self, q):
        """The boxes of the installed world that state `q` reaches into,
        deepest first: [(key, layer, depth_m)].

        The test cuRobo's feasibility check makes, on the CPU against the
        composed boxes. Switching boxes off in cuRobo to find the culprit
        would change the live world, and a state that hits two layers stays
        infeasible with either one off, so neither would be named.
        """
        spheres = self._spheres(q)
        hits = sphere_box_penetration(spheres[spheres[:, 3] > 0], self._world_cuboids)
        return sorted(
            ((key, self._world_sources[key], depth) for key, depth in hits.items()),
            key=lambda hit: -hit[2],
        )

    def _nearest_branch(self, q_goal, q_ref):
        """Shift continuous joints' goals by 2*pi onto the branch nearest
        the start.

        The kortex driver reports continuous joints wrapped to (-pi, pi];
        at home, joint_3 sits exactly on that boundary, so the same
        physical angle can read +pi or -pi between boots (observed live).
        A goal authored as +pi with the arm reading -pi would otherwise
        plan a full winding revolution. Only joints whose model range
        spans more than 2*pi are shifted, and never outside the limits.
        """
        lim = self.joint_limits()["position"]
        out = []
        for j, (g, r) in enumerate(zip(q_goal, q_ref)):
            lo, hi = float(lim[0][j]), float(lim[1][j])
            if hi - lo > 2 * math.pi + 1e-6:
                cand = g + 2 * math.pi * round((r - g) / (2 * math.pi))
                if lo <= cand <= hi and abs(cand - g) > 1e-9:
                    log.info(
                        "goal %s shifted %+.3f rad to the 2*pi branch "
                        "nearest the start",
                        self.joint_names[j],
                        cand - g,
                    )
                    g = cand
            out.append(float(g))
        return out

    def _clamp_to_limits(self, q, what):
        """Clamp a controller-order joint vector into the model's position
        limits, or explain why that's not okay.

        cuRobo hard-refuses a start outside its limits, so small
        model-vs-arm disagreements, up to `limit_clamp_rad`, are clamped
        inward; anything larger is refused with the joint named. The Gen3's
        park pose (arm_joint_4 ~ -2.674) is 0.10 rad past the URDF's +-2.57
        and is refused (tracked in kinova-gen3-ros2#49).

        cuRobo plans inside joint_limit_margin_rad of every limit, so a
        joint within the margin is refused too, never moved: shifting a
        start would put the plan's first point off the arm's measured q.

        Returns (clamped_q or None, (status, error) or None). q may be None
        (nothing to clamp).
        """
        if q is None:
            return None, None
        lim = self.joint_limits()["position"]
        arr = np.asarray([float(v) for v in q], dtype=float)
        clamped = np.clip(arr, lim[0], lim[1])
        deltas = np.abs(clamped - arr)
        j = int(np.argmax(deltas))
        worst = float(deltas[j])
        if worst > self.limit_clamp_rad:
            return None, (
                "%s_OUTSIDE_LIMITS" % what.upper(),
                "%s: %s is %.3f rad outside the model position limits "
                "[%.3f, %.3f] (max clamp %.3f) — jog the arm inside its "
                "planning limits or fix the request"
                % (
                    what,
                    self.joint_names[j],
                    worst,
                    lim[0][j],
                    lim[1][j],
                    self.limit_clamp_rad,
                ),
            )
        room = np.minimum(clamped - lim[0], lim[1] - clamped)
        k = int(np.argmin(room))
        if room[k] < self.joint_limit_margin_rad:
            return None, (
                "%s_IN_LIMIT_MARGIN" % what.upper(),
                "%s: %s is %.3f rad from its position limit [%.3f, %.3f], "
                "inside joint_limit_margin_rad %.3f — jog it away from the "
                "limit first"
                % (
                    what,
                    self.joint_names[k],
                    max(float(room[k]), 0.0),
                    lim[0][k],
                    lim[1][k],
                    self.joint_limit_margin_rad,
                ),
            )
        if worst > 1e-9:
            log.info(
                "%s: %s clamped %.4f rad inward to the model position limit",
                what,
                self.joint_names[j],
                worst,
            )
            return clamped.tolist(), None
        return arr.tolist(), None

    def _start_state(self, q):
        q = [float(v) for v in q]
        if len(q) != len(self.joint_names):
            raise ValueError(
                "start has %d values for %d joints" % (len(q), len(self.joint_names))
            )
        return self._curobo_state(q)

    @staticmethod
    def _effective_hold_vec_weight(constraint, via):
        """The 6-vector [rx, ry, rz, x, y, z] cuRobo will actually apply
        once `via` is folded in.

        An INACTIVE via point changes nothing: the effective hold is just
        `constraint.hold_vec_weight()`. An ACTIVE via point replaces it with
        cuRobo's grasp-approach metric, which holds every component except
        its own `linear_axis` -- but only from tstep_fraction on, because
        update_offset_waypoint zeroes the per-step weights before that.
        A hold combined with a via would therefore not be applied for most
        of the path, so the combination raises ValueError rather than
        quietly dropping the hold.
        """
        constraint = constraint or PoseConstraint()
        via = via or ViaPoint()
        if not via.is_active():
            return constraint.hold_vec_weight()
        if constraint.is_active():
            raise ValueError(
                "an orientation hold cannot be combined with a via point: "
                "cuRobo's approach metric zeroes the path cost before "
                "tstep_fraction=%.2f, so the '%s' hold would not be applied "
                "for that part of the path" % (via.tstep_fraction, constraint.name())
            )
        hold = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        hold[3 + via.linear_axis] = 0.0
        return hold

    @staticmethod
    def _pose_cost_kwargs(constraint, via):
        """Plain-value kwargs describing the PoseCostMetric to build, or
        None if unconstrained.

        Deliberately tensor-free so the mapping is testable without a GPU;
        _plan_config does the tensor / PoseCostMetric(-subclass) work.

        Verified against real cuRobo v0.7.8 by introspection on the Jetson:
        `PoseCostMetric.__init__` takes NO `linear_axis` kwarg, and
        `offset_position` is a 3-vector, not a scalar — passing them as
        plain values straight to `PoseCostMetric(...)` (an earlier version
        of this function did) raises `PoseCostMetric.__init__() got an
        unexpected keyword argument 'linear_axis'`. So this function hands
        back only PLAIN values; `_plan_config` builds the via-point case
        through cuRobo's own supported entry point for it,
        `PoseCostMetric.create_grasp_approach_metric(...)`, using
        `offset_position` / `linear_axis` / `offset_tstep_fraction` from
        here as that classmethod's own (scalar) arguments.
        """
        constraint = constraint or PoseConstraint()
        via = via or ViaPoint()
        constraint.validate()
        via.validate()
        if not constraint.is_active() and not via.is_active():
            return None

        kw = {
            "hold_partial_pose": True,
            "hold_vec_weight": CuRoboPlanner._effective_hold_vec_weight(
                constraint, via
            ),
            # The BASE frame for a hold: "level" means level with the world,
            # and only the base frame can express that. Not used on the via
            # path -- create_grasp_approach_metric ignores the argument and
            # projects to the goal frame (see ViaPoint).
            "project_to_goal_frame": False,
        }
        if via.is_active():
            kw["offset_position"] = float(via.offset_m)
            kw["linear_axis"] = int(via.linear_axis)
            kw["offset_tstep_fraction"] = float(via.tstep_fraction)
        return kw

    def _plan_config(self, constraint=None, via=None):
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        kw = {}
        if not self.enable_graph:
            # cuRobo silently ENABLES the graph planner after 3 failed
            # attempts unless this is None. It was never warmed up then, and
            # on a Jetson image without the Dockerfile's cuSOLVER it cannot
            # run at all. Never let it engage, unless graph_fallback asks for
            # it after the first failure.
            kw["enable_graph_attempt"] = 1 if self.graph_fallback else None

        metric_kw = self._pose_cost_kwargs(constraint, via)
        if metric_kw is not None:
            from curobo.rollout.cost.pose_cost import PoseCostMetric

            if (via or ViaPoint()).is_active():
                # The supported path for an approach — it is what cuRobo's
                # own tests use, and it builds the 3-vector offset_position
                # PoseCostMetric.__init__ actually requires internally.
                kw["pose_cost_metric"] = PoseCostMetric.create_grasp_approach_metric(
                    offset_position=metric_kw["offset_position"],
                    linear_axis=metric_kw["linear_axis"],
                    tstep_fraction=metric_kw["offset_tstep_fraction"],
                    tensor_args=self._tensor_args,
                )
            else:
                metric_kw = dict(metric_kw)
                metric_kw["hold_vec_weight"] = self._tensor(
                    metric_kw["hold_vec_weight"]
                )
                kw["pose_cost_metric"] = PoseCostMetric(**metric_kw)

        return MotionGenPlanConfig(
            max_attempts=self.max_attempts,
            enable_graph=self.enable_graph,
            enable_finetune_trajopt=self.enable_finetune,
            finetune_attempts=self.finetune_attempts,
            **kw,
        )

    def _finish(self, result, t0, q_goal=None):
        """cuRobo MotionGenResult -> validated PlanResult.

        Subclasses override it with this signature, v1.0.0's, and call
        super()._finish(result, t0, q_goal=q_goal) (RAMMP-generalized's
        StationaryPlanner), so it takes no new argument: what a failure's
        error says about the world is added after it, by
        _with_failure_note."""
        if result is None or not bool(result.success.item()):
            status = (
                "no result"
                if result is None
                else str(getattr(result, "status", None) or "unknown")
            )
            return PlanResult.failure(
                status, self._explain(status), timing=time.monotonic() - t0
            )

        # ONLY the trimmed interpolated plan: result buffers are padded and
        # the untrimmed tail can be stale garbage from a previous plan.
        linear = result.get_interpolated_plan()
        plan, consistent = self._resample(linear, result)
        recheck = self._recheck_constraints(plan)
        if recheck and consistent:
            # The spline can leave the hull of cuRobo's knots: a goal its IK
            # put ON a (margin-narrowed) limit is passed by up to ~0.7 mrad,
            # which the re-check rejects. cuRobo's chords never leave the
            # hull, so ship its own plan (no accelerations) through the same
            # gate instead; it still keeps the margin from the URDF limit.
            log.warning(
                "quintic resample failed the constraint re-check (%s); "
                "using cuRobo's linear plan, without accelerations",
                recheck[0],
            )
            plan, consistent = linear, False
            recheck = self._recheck_constraints(plan)
        ordered = plan.get_ordered_joint_state(self.joint_names)
        pos = ordered.position.detach().cpu().numpy().astype(float).copy()
        vel = (
            ordered.velocity.detach().cpu().numpy().astype(float).copy()
            if ordered.velocity is not None
            else None
        )
        # Unresampled, cuRobo's accelerations disagree with its positions
        # (#15): ship none, so a consumer stays on cubic rather than trust them.
        acc = (
            ordered.acceleration.detach().cpu().numpy().astype(float).copy()
            if consistent and ordered.acceleration is not None
            else None
        )
        traj = Trajectory(
            joint_names=list(self.joint_names),
            positions=pos,
            velocities=vel,
            accelerations=acc,
            dt=float(result.interpolation_dt),
            frame_id=self.base_frame,
        )

        lim = self.joint_limits()
        problems = validate_trajectory(
            traj,
            lim["position"],
            lim["velocity"],
            acceleration_limits=lim.get("acceleration"),
        )
        problems += recheck
        if problems:
            return PlanResult.failure(
                "LIBRARY_VALIDATION_FAILED",
                "plan rejected by post-validation: " + "; ".join(problems),
                timing=time.monotonic() - t0,
            )

        res = PlanResult(
            success=True,
            joint_traj=traj,
            timing=time.monotonic() - t0,
            error=None,
            status="OK",
            validated=True,
            final_joints=pos[-1].copy(),
        )
        if q_goal is not None:
            res.goal_mismatch_rad = float(
                np.abs(pos[-1] - np.asarray(q_goal, dtype=float)).max()
            )
        return res

    def _resample(self, plan, result):
        """Replace cuRobo's LINEAR_CUDA resample with a quintic-spline one
        through the same knots (#15) — BEFORE validation, so the re-check
        sees exactly the states that ship. Returns (plan, consistent):
        cuRobo's own plan and False when there are no knots or they do not
        reproduce it."""

        def arr(x):
            return x.detach().cpu().numpy().astype(float).reshape(-1, x.shape[-1])

        knots = getattr(result, "optimized_plan", None)
        out = None
        if knots is not None:
            out = resample_quintic(
                arr(knots.position),
                arr(plan.position),
                float(result.interpolation_dt),
            )
        if out is None:
            log.warning(
                "dense plan is not a linear resample of its knots; kept as-is, "
                "without accelerations"
            )
            return plan, False
        plan = plan.clone()
        for dst, src in zip((plan.position, plan.velocity, plan.acceleration), out):
            dst.copy_(self._torch.as_tensor(src, dtype=dst.dtype, device=dst.device))
        return plan, True

    def _recheck_constraints(self, plan_curobo_order):
        """Independent belt-and-braces: re-check every interpolated state
        against limits/self-collision/world via cuRobo's constraint checker.
        A checker failure is reported as a problem (fail closed) — this
        gate exists for the real arm."""
        try:
            metrics = self._motion_gen.check_constraints(plan_curobo_order)
            if bool(metrics.feasible.all().item()):
                return []
            feas = metrics.feasible.detach().cpu().numpy().reshape(-1)
            bad = int((~feas.astype(bool)).sum())
            return [
                "constraint re-check flagged %d/%d states infeasible" % (bad, feas.size)
            ]
        except Exception as exc:
            return ["constraint re-check unavailable: %s" % exc]

    def _with_failure_note(self, res, result, start, q_goal=None, goal_point=None):
        """`res`, which _finish made of cuRobo's `result`, with a failure's
        error, _explain(status), followed by what the world has to do with
        it: the boxes the `start` state or the joint goal `q_goal` reach
        into, the boxes around the tool point `goal_point` of a pose goal,
        and where the world's boxes come from. Added after _finish, so an
        override of _finish cannot leave it out."""
        if res.success or (result is not None and bool(result.success.item())):
            # nothing failed, or post-validation or an override refused a
            # plan cuRobo found and its error says why
            return res
        # cuRobo's status, read as _finish reads it: an override may report
        # the failure under a status of its own, which names neither the
        # start cuRobo refused nor the goal point no arm could hold
        status = (
            "no result"
            if result is None
            else str(getattr(result, "status", None) or "unknown")
        )
        try:
            note = self._failure_note(status, start, q_goal, goal_point)
        except Exception as exc:
            # it only explains: the failure is reported all the same
            note = " (attribution unavailable: %s)" % exc
        # where the world's boxes come from needs no FK, so it is said
        # whatever the attribution came to. An override's failure may have
        # no error (PlanResult allows None): then the note is the error
        try:
            world = " [world: %s]" % self.world_summary()
        except Exception as exc:
            world = " [world summary unavailable: %s]" % exc
        res.error = (res.error or "") + note + world
        return res

    def _failure_note(self, status, start, q_goal, goal_point):
        """Which boxes of the installed world a failed plan's start or joint
        goal reach into, or its tool point lies in or near, as text to follow
        _explain(status)."""
        s = str(status).upper().replace(" ", "_")
        note = ""
        if "INVALID_START" in s and start is not None:
            hits = self._colliding_boxes(start)
            note += (
                " [start collides with %s]" % _boxes(hits)
                if hits
                else " [start: no world box penetrated — self-collision or "
                "joint limits]"
            )
        if q_goal is not None:
            hits = self._colliding_boxes(q_goal)
            if hits:
                note += " [goal collides with %s]" % _boxes(hits)
        if "IK" in s and goal_point is not None:
            # a pose goal fixes the tool point, not the arm that would hold
            # it: boxes around that point are only a lead
            distance = sorted(
                point_box_distance(goal_point, self._world_cuboids).items(),
                key=lambda item: item[1],
            )
            inside = [key for key, d in distance if d < 0]
            near = [key for key, d in distance if 0 <= d < 0.05]
            where = (["inside " + ", ".join(inside)] if inside else []) + (
                ["within 5 cm of " + ", ".join(near)] if near else []
            )
            if where:
                note += " [goal point %s] (heuristic: tool point only)" % "; ".join(
                    where
                )
        return note

    @staticmethod
    def _explain(status):
        s = str(status).upper().replace(" ", "_")
        if "IK" in s:
            return (
                "no collision-free joint solution AT the goal — move it "
                "away from obstacles or relax the orientation. The goal "
                "is arm_tool_frame (fingertip midpoint) in arm_mount; the "
                "flange sits 12 cm behind it along the tool axis."
            )
        if "INVALID_START" in s:
            return (
                "the start state collides with the world (or exceeds "
                "limits) — check the world config against where the arm "
                "actually is."
            )
        if "FINETUNE" in s:
            return (
                "a collision-free path WAS found but retiming failed "
                "(goal near a kinematic limit) — raise finetune_attempts "
                "or move the goal slightly."
            )
        if "TRAJOPT" in s:
            return (
                "the goal is reachable but no collision-free PATH was "
                "found — clear the approach corridor or plan via an "
                "intermediate goal."
            )
        return "planning failed (%s)" % status
