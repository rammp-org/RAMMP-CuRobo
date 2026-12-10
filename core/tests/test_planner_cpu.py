"""The planner's own safety contracts, on CPU — no torch, no cuRobo.

The real __init__ runs (planner config, robot YAML, base_frame, world) with
_init_curobo stubbed out and the joint limits read from the fixture URDF, so
CI pins what the GPU suite pins only when someone runs it by hand: every
plan is stamped arm_mount, the park pose is refused by name, and an empty
world never reaches cuRobo on update. The GPU tests (test_smoke.py,
test_model_parity.py) still prove cuRobo's side; these prove ours.
"""

import contextlib
import math
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from rammp_curobo import CuRoboPlanner
from rammp_curobo.config import load_planner_config
from rammp_curobo.scene import Layer, Obstacle, Scene

DATA = Path(__file__).parent / "data"


class _T:
    """A torch-tensor stand-in: .detach().cpu().numpy() and .item()."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def item(self):
        return self.a.item()


def _urdf_limits():
    root = ET.parse(DATA / "arm_level.urdf").getroot()
    lo, hi = [], []
    for i in range(1, 8):
        lim = root.find("joint[@name='arm_joint_%d']/limit" % i)
        lo.append(float(lim.get("lower", -6.2832)))
        hi.append(float(lim.get("upper", 6.2832)))
    return np.array(lo), np.array(hi)


@pytest.fixture
def cpu_planner(monkeypatch, urdf_level):
    monkeypatch.setattr(CuRoboPlanner, "_init_curobo", lambda self, warmup: None)
    p = CuRoboPlanner.from_config("example:gen3.yaml", urdf_path=urdf_level)
    lo, hi = _urdf_limits()
    monkeypatch.setattr(
        p,
        "joint_limits",
        lambda: {"position": (lo, hi), "velocity": np.full(7, 10.0)},
    )
    monkeypatch.setattr(p, "_recheck_constraints", lambda plan: [])
    # set by the stubbed _init_curobo, from cuRobo's FK: with none, no layer
    # box is refused for reaching into the arm's fixed spheres
    p._fixed_spheres = np.empty((0, 4))
    return p


def test_finish_stamps_the_models_root(cpu_planner):
    q = np.tile(cpu_planner.retract_pose, (3, 1))
    ordered = types.SimpleNamespace(position=_T(q), velocity=None, acceleration=None)
    plan = types.SimpleNamespace(get_ordered_joint_state=lambda names: ordered)
    result = types.SimpleNamespace(
        success=_T(True), interpolation_dt=0.02, get_interpolated_plan=lambda: plan
    )
    res = cpu_planner._finish(result, 0.0)
    assert res.success, res.error
    assert cpu_planner.base_frame == "arm_mount"
    assert cpu_planner.ee_link == "arm_tool_frame"  # what the node logs
    assert res.joint_traj.frame_id == "arm_mount"
    assert res.joint_traj.scaled(0.5).frame_id == "arm_mount"


def test_joint_names_default_to_the_robot_files(cpu_planner):
    assert cpu_planner.joint_names == ["arm_joint_%d" % i for i in range(1, 8)]


def test_a_config_naming_other_joints_than_the_robot_files_is_refused(
    monkeypatch, urdf_level
):
    from rammp_curobo import planner as planner_mod

    monkeypatch.setattr(CuRoboPlanner, "_init_curobo", lambda self, warmup: None)
    cfg, cfg_dir = planner_mod.load_planner_config("example:gen3.yaml")
    cfg["joint_names"] = cfg["joint_names"][:-1] + ["j7"]
    with pytest.raises(ValueError, match="not the robot file's joints"):
        CuRoboPlanner(cfg, config_dir=cfg_dir, urdf_path=urdf_level)
    cfg["joint_names"] = [
        "arm_joint_1"
    ] * 7  # duplicates: same set, not the same joints
    with pytest.raises(ValueError, match="not the robot file's joints"):
        CuRoboPlanner(cfg, config_dir=cfg_dir, urdf_path=urdf_level)
    cfg["joint_names"] = []  # explicit, so not the robot file's order
    with pytest.raises(ValueError, match="not the robot file's joints"):
        CuRoboPlanner(cfg, config_dir=cfg_dir, urdf_path=urdf_level)
    # the same joints in another order are the config's to choose
    cfg["joint_names"] = ["arm_joint_%d" % i for i in range(7, 0, -1)]
    assert (
        CuRoboPlanner(cfg, config_dir=cfg_dir, urdf_path=urdf_level).joint_names
        == (cfg["joint_names"])
    )


def test_park_pose_is_refused_by_name_and_a_near_miss_clamped(cpu_planner):
    cpu_planner.joint_limit_margin_rad = 0.0  # the clamp alone
    park = list(cpu_planner.retract_pose)
    park[3] = -2.674  # the Gen3 park pose, 0.104 rad past the URDF's -2.57
    q, err = cpu_planner._clamp_to_limits(park, "start")
    assert q is None and err[0] == "START_OUTSIDE_LIMITS"
    assert "arm_joint_4" in err[1]
    park[3] = -2.60
    q, err = cpu_planner._clamp_to_limits(park, "start")
    assert err is None and q[3] == pytest.approx(-2.57)


def test_the_joint_limit_margin_defaults_to_a_tenth_of_a_radian(cpu_planner):
    assert cpu_planner.joint_limit_margin_rad == 0.1
    assert cpu_planner._robot_cfg["kinematics"]["cspace"]["position_limit_clip"] == 0.1


@pytest.mark.parametrize("what", ["start", "goal"])
def test_a_joint_inside_the_margin_is_refused_by_name_not_moved(cpu_planner, what):
    q = list(cpu_planner.retract_pose)
    q[3] = -2.548  # the Gen3 rest preset: 22 mrad inside the URDF's -2.57
    out, err = cpu_planner._clamp_to_limits(q, what)
    assert out is None and err[0] == "%s_IN_LIMIT_MARGIN" % what.upper()
    assert "arm_joint_4" in err[1] and "0.022" in err[1] and "0.100" in err[1]
    # Past the limit by less than the clamp: still refused, not clamped onto
    # the limit, because the limit is inside the margin.
    q[3] = -2.60
    assert cpu_planner._clamp_to_limits(q, what)[1][0].endswith("_IN_LIMIT_MARGIN")
    q[3] = -2.46  # 0.11 inside: planned from as given
    assert cpu_planner._clamp_to_limits(q, what) == (q, None)


def test_a_negative_joint_limit_margin_is_refused(monkeypatch, urdf_level):
    from rammp_curobo.config import load_planner_config

    monkeypatch.setattr(CuRoboPlanner, "_init_curobo", lambda self, warmup: None)
    cfg, cfg_dir = load_planner_config("example:gen3.yaml")
    cfg["planner"]["joint_limit_margin_rad"] = -0.01
    with pytest.raises(ValueError, match="joint_limit_margin_rad"):
        CuRoboPlanner(cfg, config_dir=cfg_dir, urdf_path=urdf_level)


def test_update_world_refuses_before_reaching_curobo(
    cpu_planner, monkeypatch, tmp_path
):
    geom = types.ModuleType("curobo.geom.types")
    # every kind is listed: to_world_config checks what the WorldConfig holds
    kinds = dict(sphere=[], cylinder=[], capsule=[], mesh=[])
    geom.WorldConfig = types.SimpleNamespace(
        from_dict=lambda d: types.SimpleNamespace(cuboid=list(d["cuboid"]), **kinds)
    )
    for name in ("curobo", "curobo.geom"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "curobo.geom.types", geom)
    sent = []
    cpu_planner._motion_gen = types.SimpleNamespace(update_world=sent.append)

    # cuRobo v0.7.8 silently keeps the old world on an empty update
    with pytest.raises(ValueError, match="empty"):
        cpu_planner.update_world([])
    with pytest.raises(ValueError, match="empty"):
        cpu_planner.update_world("example:world_empty.yaml")
    wrong = tmp_path / "world_base_link.yaml"
    wrong.write_text(
        "base_frame: base_link\nobstacles:\n"
        "  - {name: box, position: [0.5, 0, 0], dims: [0.1, 0.1, 0.1]}\n"
    )
    with pytest.raises(ValueError, match="base_link"):
        cpu_planner.update_world(str(wrong))
    assert not sent

    # a list of obstacles is in the planning frame, so it is not refused
    cpu_planner.update_world(
        [{"name": "box", "position": [0.5, 0, 0], "dims": [0.1, 0.1, 0.1]}]
    )
    assert len(sent) == 1 and cpu_planner.scene.base_frame == "arm_mount"


def _stub_world(planner, monkeypatch):
    """Stub cuRobo's world calls on `planner`: returns the list of worlds
    sent to cuRobo, each as the box keys it held."""
    geom = types.ModuleType("curobo.geom.types")
    kinds = dict(sphere=[], cylinder=[], capsule=[], mesh=[])
    geom.WorldConfig = types.SimpleNamespace(
        from_dict=lambda d: types.SimpleNamespace(cuboid=list(d["cuboid"]), **kinds)
    )
    for name in ("curobo", "curobo.geom"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "curobo.geom.types", geom)
    sent = []
    planner._motion_gen = types.SimpleNamespace(
        update_world=lambda wc: sent.append(set(wc.cuboid)),
        reset=lambda reset_seed: None,
        reset_seed=lambda: None,
    )
    planner._reset_pose_cost_metric = lambda: None
    return sent


@pytest.fixture
def world_sent(cpu_planner, monkeypatch):
    return _stub_world(cpu_planner, monkeypatch)


def _box(name, x=0.5):
    return {"name": name, "position": [x, 0, 0.3], "dims": [0.1, 0.1, 0.1]}


def test_add_obstacles_adds_to_the_world_without_replacing_it(cpu_planner, world_sent):
    before = {o.name for o in cpu_planner.scene.obstacles}
    assert before  # the kitchen: something to keep
    cpu_planner.add_obstacles([_box("mug")])
    cpu_planner.add_obstacles([_box("bowl", x=0.6), _box("jar", x=0.7)])
    assert {o.name for o in cpu_planner.scene.obstacles} == before | {
        "mug",
        "bowl",
        "jar",
    }
    assert {"mug", "bowl", "jar"} <= world_sent[-1] and before <= world_sent[-1]


def test_add_obstacles_refuses_a_name_already_in_the_world(cpu_planner, world_sent):
    cpu_planner.add_obstacles([_box("mug")])
    with pytest.raises(ValueError, match="mug"):
        cpu_planner.add_obstacles([_box("cup"), _box("mug", x=0.6)])
    # refused whole: neither box of the refused call is in the world
    assert len(world_sent) == 1
    assert "cup" not in {o.name for o in cpu_planner.scene.obstacles}


@pytest.mark.parametrize("dims", [[0, 0.1, 0.1], [0.1, -0.1, 0.1]])
def test_add_obstacles_refuses_a_box_without_size(cpu_planner, world_sent, dims):
    # padding would turn a 0 into a 4 cm box: a sizeless detection is a
    # caller's bug, not a small obstacle
    with pytest.raises(ValueError, match="dims"):
        cpu_planner.add_obstacles([dict(_box("mug"), dims=dims)])
    assert not world_sent


def test_reset_drops_added_obstacles_from_an_empty_boot_scene_with_layers(
    monkeypatch, urdf_level
):
    # A chair profile with world_empty.yaml: the boot scene has no boxes of
    # its own, only the config's layers. update_world refuses such a scene
    # on a push, but reset must still restore it -- it is the only way an
    # engine has to take added boxes out.
    monkeypatch.setattr(CuRoboPlanner, "_init_curobo", lambda self, warmup: None)
    cfg, cfg_dir = load_planner_config(str(DATA / "mebot" / "planner.yaml"))
    cfg["world"] = "example:world_empty.yaml"
    chair = CuRoboPlanner(cfg, cfg_dir, urdf_path=urdf_level)
    chair._fixed_spheres = np.empty((0, 4))
    sent = _stub_world(chair, monkeypatch)
    chair.add_obstacles([_box("mug")])
    chair.reset()
    assert chair.scene.obstacles == []
    assert "mug" not in sent[-1] and any(k.startswith("person/") for k in sent[-1])


def test_reset_drops_added_obstacles(cpu_planner, world_sent):
    boot = [o.name for o in cpu_planner.scene.obstacles]
    cpu_planner.add_obstacles([_box("mug")])
    cpu_planner.reset()
    assert [o.name for o in cpu_planner.scene.obstacles] == boot
    assert "mug" not in world_sent[-1]


@pytest.mark.parametrize("failure", ["pose cost metric", "reseed"])
def test_reset_commits_boot_world_despite_housekeeping_failure(
    cpu_planner, world_sent, monkeypatch, caplog, failure
):
    boot, _ = cpu_planner._compose(cpu_planner.scene, allow_empty=True)
    cpu_planner.update_world([_box("table")])
    cpu_planner.add_obstacles([_box("door")])
    calls = []

    def housekeeping(step):
        calls.append(step)
        if step == failure:
            raise RuntimeError("injected housekeeping failure")

    monkeypatch.setattr(
        cpu_planner, "_reset_pose_cost_metric", lambda: housekeeping("pose cost metric")
    )
    monkeypatch.setattr(
        cpu_planner._motion_gen, "reset_seed", lambda: housekeeping("reseed")
    )

    assert cpu_planner.reset() is None
    assert world_sent[-1] == set(boot)
    assert {box["name"] for box in cpu_planner.world_boxes} == set(boot)
    assert calls == ["pose cost metric", "reseed"]
    assert any(
        record.levelname == "ERROR"
        and "Boot world installed" in record.message
        and failure in record.message
        for record in caplog.records
    )
    assert cpu_planner.blend_legs([], []).status == "BAD_LEG"
    with pytest.raises(ValueError, match="not an added box.*door"):
        cpu_planner.update_scene(remove=["door"])


# ---- update_scene: the shared pool of added boxes (#53)


def test_update_scene_moves_and_removes_boxes_from_add_obstacles(
    cpu_planner, world_sent
):
    cpu_planner.update_world([_box("table")])
    cpu_planner.add_obstacles([_box("door"), _box("handle")])
    moved = dict(_box("door", x=0.7), rpy_deg=[0, 0, 90], dims=[0.1, 0.2, 0.3])
    cpu_planner.update_scene([moved], remove=["handle"])
    assert world_sent == [
        {"obj_table"},
        {"obj_table", "door", "handle"},
        {"obj_table", "door"},
    ]
    door = next(b for b in cpu_planner.world_boxes if b["name"] == "door")
    assert door["pose"] == pytest.approx([0.7, 0, 0.3, 0.5**0.5, 0, 0, 0.5**0.5])
    assert door["dims"] == pytest.approx(
        np.array([0.1, 0.2, 0.3]) + 2 * cpu_planner.world_padding
    )


def test_replace_sets_and_clears_the_pool(cpu_planner, world_sent):
    cpu_planner.update_world([_box("table")])
    cpu_planner.add_obstacles([_box("mug")])
    cpu_planner.update_scene([_box("door")], replace=True)
    assert world_sent[-1] == {"obj_table", "door"}
    cpu_planner.add_obstacles([_box("handle")])
    assert world_sent[-1] == {"obj_table", "door", "handle"}
    cpu_planner.update_scene([], replace=True)
    assert world_sent[-1] == {"obj_table"}
    assert [o.name for o in cpu_planner.scene.obstacles] == []


def test_set_world_clears_both_sources_of_added_boxes(cpu_planner, world_sent):
    cpu_planner.update_world([_box("table")])
    capacity = cpu_planner.collision_cache_obb
    cpu_planner.update_scene(
        [_box(f"box{i}") for i in range(capacity - 2)], replace=True
    )
    cpu_planner.add_obstacles([_box("mug")])
    assert len(world_sent[-1]) == capacity
    before = cpu_planner.world_boxes
    with pytest.raises(ValueError, match="collision_cache_obb"):
        cpu_planner.update_world([_box(f"prop{i}") for i in range(capacity + 1)])
    assert cpu_planner.world_boxes == before and len(world_sent) == 3
    cpu_planner.update_scene([_box("box0", x=0.7), _box("mug", x=0.8)])
    assert len(world_sent[-1]) == capacity
    cpu_planner.update_world([_box("box0")])
    assert world_sent[-1] == {"obj_box0"}
    for name in ("box0", "mug", "obj_box0"):
        with pytest.raises(ValueError, match=f"not an added box.*{name}"):
            cpu_planner.update_scene(remove=[name])


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_backend_write_failure_restores_world_or_blocks_planning(
    cpu_planner, world_sent, rollback_fails
):
    cpu_planner.update_world([_box("table")])
    cpu_planner.update_scene([_box("door")], replace=True)
    before = cpu_planner.world_boxes
    held = world_sent[-1]
    original_write = cpu_planner._motion_gen.update_world

    def write_then_fail(world):
        nonlocal held
        proposed = set(world.cuboid)
        if "new_door" in proposed:
            held = proposed
            raise RuntimeError("injected after writing")
        if rollback_fails:
            raise RuntimeError("injected before restoring")
        held = proposed
        original_write(world)

    cpu_planner._motion_gen.update_world = write_then_fail
    with pytest.raises(RuntimeError, match="injected after writing|restore"):
        cpu_planner.update_scene([_box("new_door")], replace=True)
    assert cpu_planner.world_boxes == before
    if rollback_fails:
        assert held == {"obj_table", "new_door"}
        with pytest.raises(RuntimeError, match="collision world unavailable"):
            cpu_planner.update_scene()
        assert held == {"obj_table", "new_door"}
        q = cpu_planner.retract_pose
        for result in (
            cpu_planner.plan_to_joints(q, q),
            cpu_planner.plan_to_pose([0, 0, 0], [0, 0, 0, 1], q),
            cpu_planner.blend_legs([], []),
        ):
            assert not result.success and result.status == "WORLD_UNAVAILABLE"
        assert cpu_planner.check_state_valid(q) == (
            False,
            "collision world unavailable after a backend write failure",
        )
        cpu_planner._motion_gen.update_world = original_write
        cpu_planner.reset()
        assert cpu_planner.update_scene() is None
        assert cpu_planner.blend_legs([], []).status == "BAD_LEG"
    else:
        assert held == {"obj_table", "door"}
        cpu_planner.update_scene(remove=["door"])
        assert world_sent[-1] == {"obj_table"}


def test_update_scene_preserves_exclusions_and_reserves_prop_names(
    cpu_planner, world_sent
):
    cpu_planner.update_world([_box("table"), _box("mug")], ignore=["mug"])
    cpu_planner.update_scene([_box("door")], replace=True)
    assert world_sent[-1] == {"obj_table", "door"}
    with pytest.raises(ValueError, match="excluded names.*obj_mug"):
        cpu_planner.update_scene([_box("obj_mug")], replace=True)
    assert len(world_sent) == 2


def test_excluded_layer_reserves_only_the_effective_copy(
    cpu_planner, world_sent, tmp_path
):
    path = tmp_path / "person.yaml"
    configured_box = Obstacle(_box("original"))
    cpu_planner._layers = [Layer("person", True, [configured_box], path)]
    later_copy = Layer("person", True, [Obstacle(_box("new"))], path)
    base = Scene("arm_mount", [Obstacle(_box("table"))], [], layers=[later_copy])

    cpu_planner.update_world(base, ignore=["person"])
    cpu_planner.update_scene([_box("person/new")], replace=True)
    assert world_sent[-1] == {"table", "person/new"}
    with pytest.raises(ValueError, match="excluded names.*person/original"):
        cpu_planner.update_scene([_box("person/original")], replace=True)
    assert len(world_sent) == 2


def test_reset_clears_the_pool_at_capacity(cpu_planner, world_sent):
    boot, _ = cpu_planner._compose(cpu_planner.scene, allow_empty=True)
    assert len(boot) > 1
    cpu_planner.update_world([_box("table")])
    cpu_planner.update_scene(
        [_box(f"box{i}") for i in range(cpu_planner.collision_cache_obb - 1)],
        replace=True,
    )
    assert len(world_sent[-1]) == cpu_planner.collision_cache_obb
    cpu_planner.reset()
    assert world_sent[-1] == set(boot)
    with pytest.raises(ValueError, match="not an added box"):
        cpu_planner.update_scene(remove=["box0"])


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"boxes": [_box("ghost")]}, "not an added box"),
        ({"remove": ["door", "obj_table"]}, "not an added box.*table"),
        ({"boxes": [_box("obj_table")]}, "not an added box.*table"),
        ({"boxes": [_box("obj_table")], "replace": True}, "two collision boxes"),
        ({"boxes": [_box("door")], "remove": ["door"]}, "more than once"),
        ({"boxes": [_box("door"), _box("door")], "replace": True}, "more than once"),
        ({"remove": ["door"], "replace": True}, "requires replace=False"),
        ({"boxes": [dict(_box("door"), dims=[0, 1, 1])]}, "dims"),
        (
            {"boxes": [_box(f"box{i}") for i in range(60)], "replace": True},
            "collision_cache_obb",
        ),
    ],
)
def test_invalid_scene_edit_leaves_world_and_pool_intact(
    cpu_planner, world_sent, kwargs, error
):
    cpu_planner.update_world([_box("table")])
    cpu_planner.update_scene([_box("door")], replace=True)
    before = cpu_planner.world_boxes
    with pytest.raises(ValueError, match=error):
        cpu_planner.update_scene(**kwargs)
    assert len(world_sent) == 2 and cpu_planner.world_boxes == before
    cpu_planner.update_scene(remove=["door"])
    assert world_sent[-1] == {"obj_table"}


def _chair(monkeypatch, urdf_level, layers=True):
    monkeypatch.setattr(CuRoboPlanner, "_init_curobo", lambda self, warmup: None)
    cfg, cfg_dir = load_planner_config(str(DATA / "mebot" / "planner.yaml"))
    cfg["world"] = "example:world_empty.yaml"
    if not layers:
        cfg["layers"] = []
    chair = CuRoboPlanner(cfg, cfg_dir, urdf_path=urdf_level)
    chair._fixed_spheres = np.empty((0, 4))
    chair._world_cuboids, chair._world_sources = chair._compose(
        chair.scene, allow_empty=True
    )
    return chair, _stub_world(chair, monkeypatch)


def test_scene_edit_preserves_layers_and_refuses_their_box_names(
    monkeypatch, urdf_level
):
    chair, sent = _chair(monkeypatch, urdf_level)
    layers = {b["name"] for b in chair.world_boxes}
    layer_box = next(iter(layers))
    with pytest.raises(ValueError, match="two collision boxes"):
        chair.update_scene([_box(layer_box)], replace=True)
    with pytest.raises(ValueError, match="not an added box"):
        chair.update_scene(remove=[layer_box])
    assert not sent
    chair.update_scene([_box("door")], replace=True)
    assert sent[-1] == layers | {"door"}
    chair.reset()
    assert sent[-1] == layers


def test_dropping_last_box_clears_cache_and_roadmap(monkeypatch, urdf_level):
    chair, sent = _chair(monkeypatch, urdf_level, layers=False)
    cleared = []
    chair._motion_gen.clear_world_cache = lambda: cleared.append("cache")
    chair._motion_gen.reset = lambda reset_seed: cleared.append(("roadmap", reset_seed))
    chair.update_scene([_box("door")], replace=True)
    assert sent == [{"door"}] and not cleared
    chair.update_scene(replace=True)
    assert len(sent) == 1 and cleared == ["cache", ("roadmap", False)]
    assert chair.world_boxes == []


@pytest.fixture
def blend_planner(cpu_planner, monkeypatch):
    """cpu_planner whose plan_to_joints legs are straight minimum-jerk moves
    at the joint limits, whose "tool" is at the first three joints, tilted
    about x by the fourth and then turned about the vertical by the fifth,
    and whose world is empty unless `feasible` says otherwise."""
    from rammp_curobo.types import PlanResult, Trajectory

    lo, hi = _urdf_limits()
    cpu_planner.lim = {
        "position": (lo, hi),
        "velocity": np.full(7, 1.2),
        "acceleration": np.full(7, 25.0),
    }
    monkeypatch.setattr(cpu_planner, "joint_limits", lambda: cpu_planner.lim)

    def leg(goal, start):
        lim = cpu_planner.lim
        q0, q1 = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        d = q1 - q0
        # minimum jerk peaks at 1.875 x the mean speed and 5.774 d / T^2
        duration = max(
            np.max(1.875 * np.abs(d) / lim["velocity"]),
            np.max(np.sqrt(5.7735 * np.abs(d) / lim["acceleration"])),
            0.02,
        )
        n = int(np.ceil(duration / 0.02))
        u = np.arange(n + 1)[:, None] / n
        T = n * 0.02
        p = q0 + (10 * u**3 - 15 * u**4 + 6 * u**5) * d
        v = (30 * u**2 - 60 * u**3 + 30 * u**4) / T * d
        a = (60 * u - 180 * u**2 + 120 * u**3) / T**2 * d
        traj = Trajectory(
            list(cpu_planner.joint_names), p, v, a, 0.02, frame_id="arm_mount"
        )
        return PlanResult(True, traj, 0.0, None, "OK", True, p[-1].copy())

    def tool_poses(qs):
        qs = np.asarray(qs, dtype=float)
        cx, sx = np.cos(qs[:, 3] / 2), np.sin(qs[:, 3] / 2)  # tilt about x
        cz, sz = np.cos(qs[:, 4] / 2), np.sin(qs[:, 4] / 2)  # then about vertical
        return qs[:, :3], np.stack([cz * cx, cz * sx, sz * sx, sz * cx], axis=1)

    monkeypatch.setattr(cpu_planner, "plan_to_joints", lambda q, start: leg(q, start))
    monkeypatch.setattr(cpu_planner, "_tool_poses", tool_poses)
    cpu_planner.feasible = lambda qs: np.ones(len(qs), dtype=bool)
    monkeypatch.setattr(cpu_planner, "_feasible", lambda qs: cpu_planner.feasible(qs))
    return cpu_planner


def _legs(planner, *points):
    """plan_to_joints legs through `points`, each from the one before's end."""
    legs, q = [], np.asarray(points[0], dtype=float)
    for b in points[1:]:
        legs.append(planner.plan_to_joints(np.asarray(b, float), q).joint_traj)
        q = legs[-1].positions[-1]
    return legs


def _q(*first):
    return np.r_[first, np.zeros(7 - len(first))]


CORNER = (_q(), _q(0.4), _q(0.4, 0.4))
SQUARE = (_q(), _q(0.4), _q(0.4, 0.4), _q(0.0, 0.4))


def test_blend_legs_stops_where_the_radius_is_zero(blend_planner):
    res = blend_planner.blend_legs(_legs(blend_planner, *SQUARE), [0.0, 0.0])
    assert res.success, res.error
    assert res.corners_m == [0.0, 0.0]
    traj = res.joint_traj
    speed = np.linalg.norm(traj.velocities, axis=1)
    rest = traj.positions[1:-1][speed[1:-1] == 0.0]
    np.testing.assert_allclose(rest, [SQUARE[1], SQUARE[2]])  # at rest on both


def test_blend_legs_cuts_the_corners_within_the_radius(blend_planner):
    legs = _legs(blend_planner, *SQUARE)
    stopped = blend_planner.blend_legs(legs, [0.0, 0.0]).joint_traj
    res = blend_planner.blend_legs(legs, [0.05, 0.05])
    assert res.success, res.error
    traj = res.joint_traj
    assert np.linalg.norm(traj.velocities, axis=1)[1:-1].min() > 0.0
    assert all(0.0 < c <= 0.05 for c in res.corners_m)
    for k, c in enumerate(res.corners_m):  # corner_m: the closest pass by the waypoint
        miss = np.linalg.norm(traj.positions[:, :3] - SQUARE[k + 1][:3], axis=1).min()
        assert miss == pytest.approx(c)
    assert traj.duration < stopped.duration - 0.2
    np.testing.assert_allclose(traj.positions[-1], SQUARE[-1], atol=1e-12)
    assert traj.frame_id == "arm_mount"


def test_a_smaller_radius_cuts_less(blend_planner):
    legs = _legs(blend_planner, *CORNER)
    wide = blend_planner.blend_legs(legs, [0.2]).corners_m[0]
    tight = blend_planner.blend_legs(legs, [0.01]).corners_m[0]
    assert 0.0 < tight <= 0.01 < wide


def test_the_tool_stays_within_the_radius_of_the_planned_states(blend_planner):
    """Nearly straight on, at different speeds, the waypoint is passed close
    but the blend runs ahead of the planned path: every state stays within
    the radius of the nearer of the two planned states it was summed from."""
    from rammp_curobo import blend

    legs = _legs(
        blend_planner, _q(), _q(-0.331, 0.157, -0.138), _q(-0.591, 0.297, -0.247)
    )
    res = blend_planner.blend_legs(legs, [0.01], [1.0, 0.5])
    assert res.success, res.error
    p = res.joint_traj.positions[:, :3]
    a = legs[0].positions[:, :3]
    b = blend.resample(legs[1].positions, legs[1].velocities, 0.04, 0.02)[0][:, :3]
    shift = len(p) - len(b)  # leg 2 starts here on the blend's grid
    gaps = [
        min(
            np.linalg.norm(p[i] - a[min(i, len(a) - 1)]),
            np.linalg.norm(p[i] - b[max(i - shift, 0)]),
        )
        for i in range(len(p))
    ]
    assert max(gaps) <= 0.01 + 1e-9
    stopped = blend_planner.blend_legs(legs, [0.0], [1.0, 0.5]).joint_traj.duration
    assert res.joint_traj.duration < stopped  # blended, within that


def test_a_reversal_still_passes_its_waypoint(blend_planner):
    """Out to 0.4 and back: overlapping the legs entirely would never go out
    at all. The radius bounds the distance from the waypoint, not only from
    the path (which the arm, standing still, never leaves)."""
    legs = _legs(blend_planner, _q(), _q(0.4), _q())
    res = blend_planner.blend_legs(legs, [0.05])
    assert res.success, res.error
    assert np.abs(res.joint_traj.positions[:, 0]).max() >= 0.4 - 0.05
    assert res.corners_m[0] <= 0.05


def test_velocities_that_add_stay_in_the_limits(blend_planner):
    legs = _legs(blend_planner, _q(), _q(0.4), _q(0.8))  # both at the limit on joint 1
    res = blend_planner.blend_legs(legs, [1.0])
    assert res.success, res.error
    assert np.abs(res.joint_traj.velocities).max() <= 1.2 + 1e-9
    stopped = blend_planner.blend_legs(legs, [0.0]).joint_traj.duration
    assert res.joint_traj.duration < stopped  # it did blend (on a line: no corner)


@pytest.mark.parametrize("accelerations", [True, False])
def test_accelerations_that_add_stay_in_the_limits(blend_planner, accelerations):
    """A reversal adds the legs' braking; without accelerations on a leg they
    are derived from its velocities, not skipped."""
    from dataclasses import replace

    blend_planner.lim["velocity"] = np.full(7, 100.0)  # only acceleration binds
    legs = _legs(blend_planner, _q(), _q(0.4), _q())
    if not accelerations:
        legs = [replace(leg, accelerations=None) for leg in legs]
    # 0.2: a full overlap (which cancels, the arm never leaving) is out of
    # the radius, so the partial overlaps, where the braking adds, decide
    res = blend_planner.blend_legs(legs, [0.2])
    assert res.success, res.error
    traj = res.joint_traj
    measured = np.gradient(traj.velocities, traj.dt, axis=0)  # not the reported field
    assert np.abs(measured).max() <= 25.0 * 1.05
    assert res.corners_m[0] > 0.0


def test_a_held_leg_keeps_its_hold_through_the_overlap(blend_planner):
    """Leg 1 holds level (joint 4, the tilt, stays 0) while joint 1 moves;
    leg 2 is free and tilts. Unheld, the tilt starts while leg 1 still runs."""
    from rammp_curobo import PoseConstraint

    legs = _legs(blend_planner, _q(), _q(0.4), _q(0.4, 0, 0, 0.5))
    tol = blend_planner.constraint_tolerance_rad

    def tilt_while_leg_1_runs(res):
        q = res.joint_traj.positions
        return np.abs(q[q[:, 0] < 0.4 - 1e-9, 3]).max()

    free = blend_planner.blend_legs(legs, [0.2])
    held = blend_planner.blend_legs(legs, [0.2], holds=[PoseConstraint(hold=1), None])
    assert free.success and held.success, held.error
    assert tilt_while_leg_1_runs(free) > tol  # not vacuous
    assert tilt_while_leg_1_runs(held) <= tol
    stopped = blend_planner.blend_legs(legs, [0.0]).joint_traj.duration
    assert held.joint_traj.duration < stopped  # still blended, less


def test_blend_legs_does_not_cut_a_corner_that_collides(blend_planner):
    # infeasible wherever joint 2 moves before joint 1 has arrived: inside
    # the corner, which the planned legs never enter
    legs = _legs(blend_planner, *CORNER)
    free = blend_planner.blend_legs(legs, [0.05], [1.0, 1.0])
    blend_planner.feasible = lambda qs: (
        ~((np.asarray(qs)[:, 0] < 0.4 - 1e-9) & (np.asarray(qs)[:, 1] > 1e-9))
    )
    res = blend_planner.blend_legs(legs, [0.05])
    assert res.success, res.error
    assert res.corners_m[0] < 1e-3 < free.corners_m[0]  # one shared step at most


def test_blend_legs_blends_a_slow_leg_into_a_fast_one(blend_planner):
    legs = _legs(blend_planner, *CORNER)
    stopped = blend_planner.blend_legs(legs, [0.0], [0.25, 1.0])
    res = blend_planner.blend_legs(legs, [0.05], [0.25, 1.0])
    assert stopped.success and res.success, res.error
    traj = res.joint_traj
    assert traj.dt == pytest.approx(0.02)
    # the first leg (joint 1) at a quarter of its speed, the second (joint 2) at full
    assert np.abs(traj.velocities[:, 0]).max() == pytest.approx(
        0.25 * np.abs(legs[0].velocities[:, 0]).max(), rel=0.02
    )
    assert np.abs(traj.velocities[:, 1]).max() == pytest.approx(
        np.abs(legs[1].velocities[:, 1]).max(), rel=0.02
    )
    assert 0.0 < res.corners_m[0] <= 0.05
    assert traj.duration < stopped.joint_traj.duration
    np.testing.assert_allclose(traj.positions[-1], CORNER[-1], atol=1e-12)


def test_blend_legs_refuses_what_it_cannot_blend(blend_planner):
    from dataclasses import replace

    from rammp_curobo import PoseConstraint

    a, b = _legs(blend_planner, *CORNER)
    far = _legs(blend_planner, np.full(7, 0.1), _q())[0]
    moving = replace(a, positions=a.positions[:-5], velocities=a.velocities[:-5])
    rolling = replace(a, positions=a.positions[5:], velocities=a.velocities[5:])
    nan = replace(
        b,
        positions=np.where(
            np.arange(len(b.positions))[:, None] == 3, np.nan, b.positions
        ),
    )
    renamed = replace(b, joint_names=list(reversed(b.joint_names)))
    point = replace(
        b, positions=b.positions[:1], velocities=b.velocities[:1], accelerations=None
    )
    for legs, radii, scales, why in [
        ([], [], None, "no legs"),
        ([a, b], [], None, "2 legs need 1 blend radii"),
        ([a, b], [0.0], [1.0, 0.0], "leg 2/2: speed scale 0 is outside (0, 1]"),
        ([a, far], [0.0], None, "leg 2/2: starts 0.3000 rad from where leg 1 ends"),
        ([moving, b], [0.0], None, "leg 1/2: starts or ends moving"),
        ([rolling, b], [0.0], None, "leg 1/2: starts or ends moving"),
        ([a, nan], [0.0], None, "leg 2/2: non-finite"),
        ([a, renamed], [0.0], None, "leg 2/2: velocities for joints"),
        ([a, b], [float("nan")], None, "junction 1: blend radius nan"),
        ([a, b], [-0.1], None, "must be finite and >= 0"),
        ([a, b], [float("inf")], None, "must be finite and >= 0"),
        ([a, point], [0.05], None, "leg 2/2: 1 point(s), a leg needs at least 2"),
    ]:
        res = blend_planner.blend_legs(legs, radii, scales)
        assert res.status == "BAD_LEG" and why in res.error, res.error
    level = [PoseConstraint(hold=1), None]
    res = blend_planner.blend_legs(
        [a, b], [0.05], holds=level, hold_orientations=[(0, 0, 0, 0), None]
    )
    assert res.status == "BAD_LEG" and "has no length" in res.error
    # read only for a held leg: an unheld leg's is ignored, a held leg's normalised
    unheld = blend_planner.blend_legs(
        [a, b], [0.05], hold_orientations=[(0, 0, 0, 0), None]
    )
    long = blend_planner.blend_legs(
        [a, b], [0.05], holds=level, hold_orientations=[(0, 0, 0, 2), None]
    )
    assert unheld.success and long.success, long.error


def _while(res, moving, joint):
    """|joint| (rad) over the states where `moving` (a predicate on the
    states) holds: a held leg's span."""
    q = res.joint_traj.positions
    return np.abs(q[moving(q), joint]).max()


def test_a_held_second_leg_keeps_its_hold_through_the_overlap(blend_planner):
    """Leg 1 is free and levels the tool (joint 4 back to 0); leg 2 holds
    level while joint 1 moves. Unheld, leg 2 starts before the tool is level."""
    from rammp_curobo import PoseConstraint

    legs = _legs(blend_planner, _q(0, 0, 0, 0.5), _q(), _q(0.4))
    tol = blend_planner.constraint_tolerance_rad
    leg_2 = lambda q: q[:, 0] > 1e-9  # noqa: E731
    free = blend_planner.blend_legs(legs, [0.2])
    held = blend_planner.blend_legs(legs, [0.2], holds=[None, PoseConstraint(hold=1)])
    assert free.success and held.success, held.error
    assert _while(free, leg_2, 3) > tol  # not vacuous
    assert _while(held, leg_2, 3) <= tol
    stopped = blend_planner.blend_legs(legs, [0.0]).joint_traj.duration
    assert held.joint_traj.duration < stopped


def test_level_frees_the_spin_about_vertical_and_fixed_does_not(blend_planner):
    """Leg 1 is held while joint 1 moves; leg 2 turns the tool about the
    vertical (joint 5). LEVEL leaves that turn free in the overlap; FIXED
    keeps it out of leg 1's span."""
    from rammp_curobo import PoseConstraint

    legs = _legs(blend_planner, _q(), _q(0.4), _q(0.4, 0, 0, 0, 0.5))
    tol = blend_planner.constraint_tolerance_rad
    leg_1 = lambda q: q[:, 0] < 0.4 - 1e-9  # noqa: E731
    free = blend_planner.blend_legs(legs, [0.2])
    level = blend_planner.blend_legs(legs, [0.2], holds=[PoseConstraint(hold=1), None])
    fixed = blend_planner.blend_legs(legs, [0.2], holds=[PoseConstraint(hold=2), None])
    assert free.success and level.success and fixed.success, fixed.error
    assert _while(level, leg_1, 4) > tol  # the spin overlaps leg 1 under LEVEL
    assert level.joint_traj.duration == pytest.approx(free.joint_traj.duration)
    assert _while(fixed, leg_1, 4) <= tol
    assert fixed.joint_traj.duration > level.joint_traj.duration


def test_a_hold_is_kept_against_the_goal_not_only_the_legs_end(blend_planner):
    """Leg 1 holds level but ends 1.5 deg tilted (within tolerance of its
    level goal); leg 2 tilts further. Against the leg's end the overlap may
    add a whole tolerance on top; against its goal it stays within one."""
    from rammp_curobo import PoseConstraint

    tilt = np.radians(1.5)
    legs = _legs(
        blend_planner, _q(0, 0, 0, tilt), _q(0.4, 0, 0, tilt), _q(0.4, 0, 0, 0.3)
    )
    tol = blend_planner.constraint_tolerance_rad
    leg_1 = lambda q: q[:, 0] < 0.4 - 1e-9  # noqa: E731
    hold = [PoseConstraint(hold=1), None]
    from_end = blend_planner.blend_legs(legs, [0.2], holds=hold)
    from_goal = blend_planner.blend_legs(
        legs, [0.2], holds=hold, hold_orientations=[(0, 0, 0, 1), None]
    )
    assert from_end.success and from_goal.success, from_goal.error
    assert _while(from_end, leg_1, 3) > tol  # not vacuous: up to tilt + tol
    assert _while(from_goal, leg_1, 3) <= tol


def test_the_final_check_still_refuses(blend_planner):
    """A world every overlap window passes but the whole trajectory does not
    (here the windows are shorter than any whole trajectory)."""
    legs = _legs(blend_planner, *CORNER)
    longest = max(len(leg.positions) for leg in legs)
    blend_planner.feasible = lambda qs: np.full(len(qs), len(qs) <= longest)
    res = blend_planner.blend_legs(legs, [0.05])
    assert res.status == "LIBRARY_VALIDATION_FAILED"
    assert "constraint re-check flagged" in res.error


def test_without_a_goal_orientation_a_hold_is_kept_against_the_legs_end(blend_planner):
    """A level leg that drifts 1.5 deg on its way (its goal, and so its end,
    at 1.5 deg), then a leg that tilts further: with no hold orientation given
    the reference is the leg's end, so the overlap may tilt up to a tolerance
    past it, not past the leg's start."""
    from rammp_curobo import PoseConstraint

    tilt = np.radians(1.5)
    legs = _legs(blend_planner, _q(), _q(0.4, 0, 0, tilt), _q(0.4, 0, 0, 0.3))
    tol = blend_planner.constraint_tolerance_rad
    res = blend_planner.blend_legs(legs, [0.2], holds=[PoseConstraint(hold=1), None])
    assert res.success, res.error
    worst = _while(res, lambda q: q[:, 0] < 0.4 - 1e-9, 3)
    assert tol < worst <= tilt + tol + 1e-9


def test_a_held_second_leg_is_kept_against_its_own_goal(blend_planner):
    """Leg 1 is free and ends 1.5 deg tilted; leg 2 holds level towards a
    level goal (its own end, and so its start, 1.5 deg tilted, within
    tolerance). Leg 2's hold orientation, not leg 1's, is what applies."""
    from rammp_curobo import PoseConstraint

    tilt = np.radians(1.5)
    legs = _legs(
        blend_planner, _q(0, 0, 0, 0.5), _q(0, 0, 0, tilt), _q(0.4, 0, 0, tilt)
    )
    tol = blend_planner.constraint_tolerance_rad
    leg_2 = lambda q: q[:, 0] > 1e-9  # noqa: E731
    hold = [None, PoseConstraint(hold=1)]
    from_end = blend_planner.blend_legs(legs, [0.2], holds=hold)
    from_goal = blend_planner.blend_legs(
        legs, [0.2], holds=hold, hold_orientations=[None, (0, 0, 0, 1)]
    )
    assert from_end.success and from_goal.success, from_goal.error
    assert _while(from_end, leg_2, 3) > tol  # not vacuous
    assert _while(from_goal, leg_2, 3) <= tol


def test_a_hold_orientation_is_read_xyzw(blend_planner):
    """A FIXED leg turned 30 deg about the vertical, its goal given as xyzw:
    read as wxyz it would be a different orientation altogether, every state
    of the leg would break it, and nothing would blend."""
    from rammp_curobo import PoseConstraint

    yaw = np.radians(30.0)
    legs = _legs(
        blend_planner,
        _q(0, 0, 0, 0, yaw),
        _q(0.4, 0, 0, 0, yaw),
        _q(0.4, 0.4, 0, 0, yaw),
    )
    goal = (0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2))
    res = blend_planner.blend_legs(
        legs,
        [0.1],
        holds=[PoseConstraint(hold=2), None],
        hold_orientations=[goal, None],
    )
    stopped = blend_planner.blend_legs(legs, [0.0]).joint_traj.duration
    assert res.success, res.error
    assert res.joint_traj.duration < stopped


def test_a_leg_beyond_the_limits_is_refused_by_the_final_check(blend_planner):
    """Legs planned at limits the planner no longer has: with every junction
    stopped there is no window to check, so only the final check sees it."""
    legs = _legs(blend_planner, *CORNER)
    blend_planner.lim["acceleration"] = np.full(7, 5.0)
    res = blend_planner.blend_legs(legs, [0.0])
    assert res.status == "LIBRARY_VALIDATION_FAILED"


def test_a_robot_dir_never_borrows_data_from_the_cwd(
    cpu_planner, monkeypatch, tmp_path, urdf_level
):
    from rammp_curobo import planner as planner_mod
    from rammp_curobo.config import EXAMPLE_DIR

    robot, cwd = tmp_path / "robot", tmp_path / "cwd"
    robot.mkdir()
    cwd.mkdir()
    (robot / "planner.yaml").write_text("robot: robot.yaml\nworld: world.yaml\n")
    for src, dst in (
        ("robot_gen3_2f85.yaml", "robot.yaml"),
        ("arm_kinematics.json", "arm_kinematics.json"),
        ("world_empty.yaml", "world.yaml"),
    ):
        (cwd / dst).write_text((EXAMPLE_DIR / src).read_text())
    monkeypatch.chdir(cwd)
    cfg, cfg_dir = planner_mod.load_planner_config(robot / "planner.yaml")
    # with and without the model check: both name the robot dir
    with pytest.raises(ValueError, match=str(robot)):
        CuRoboPlanner(cfg, config_dir=cfg_dir, urdf_path=urdf_level)
    with pytest.raises(FileNotFoundError, match=str(robot)):
        CuRoboPlanner(cfg, config_dir=cfg_dir)
    # a pushed world path is next to the config, not in the cwd
    (cwd / "pushed.yaml").write_text("base_frame: arm_mount\nobstacles: []\n")
    with pytest.raises(FileNotFoundError, match="pushed.yaml"):
        cpu_planner.update_world("pushed.yaml")


# ---------------------------------------------------- preferred joints (#81)
def test_preferred_takes_the_winding_nearest_the_start(cpu_planner):
    # gen_1_5, 2026-12-02: the arm at arm_joint_3 = -178.5 deg, home's +179
    # preferred. Unwound, IK was asked for a configuration a full turn away
    # and every plan failed (DT_EXCEPTION).
    d = np.radians
    start = d([49.7, 14.4, -178.5, -116.6, -117.3, -88.1, 144.1])
    home = d([27.0, -114.9, 179.0, -125.2, 3.5, -67.6, -16.7])
    q = cpu_planner._preferred_near(home, start)
    assert q[2] == pytest.approx(d(-181.0))  # the same angle, the start's winding
    # every other joint is already nearest the start, and stays put
    assert np.delete(q, 2) == pytest.approx(np.delete(home, 2))
    # a value given a turn away comes back too: only the angle matters
    far = home.copy()
    far[0] += 2 * np.pi
    assert cpu_planner._preferred_near(far, start)[0] == pytest.approx(home[0])


def test_preferred_is_clamped_into_the_planning_limits(cpu_planner):
    lo, hi = cpu_planner.joint_limits()["position"]
    m = cpu_planner.joint_limit_margin_rad
    start = list(cpu_planner.retract_pose)
    pref = list(start)
    pref[1] = hi[1] + 0.3  # arm_joint_2 has limits: clamped, not wound
    pref[6] = hi[6] + 0.3  # continuous, past the limit: wound back near the start
    q = cpu_planner._preferred_near(pref, start)
    assert q[1] == pytest.approx(hi[1] - m)
    assert q[6] == pytest.approx(pref[6] - 2 * np.pi)
    # the turn nearest the start is past the limit (inside the margin, or
    # beyond): the next turn in is the same angle, exactly, where clamping
    # would land up to half a turn off
    pref[6] = start[6] = hi[6] - 0.05
    assert cpu_planner._preferred_near(pref, start)[6] == pytest.approx(
        pref[6] - 2 * np.pi
    )
    start[6], pref[6] = 6.0, 2.7  # nearest the start: 8.98, past the limit
    assert cpu_planner._preferred_near(pref, start)[6] == pytest.approx(2.7)
    start[6], pref[6] = -6.0, -2.7
    assert cpu_planner._preferred_near(pref, start)[6] == pytest.approx(-2.7)


def test_distance_to_preferred_compares_continuous_joints_mod_2pi(cpu_planner):
    d = np.radians
    pref = d([27.0, -114.9, 179.0, -125.2, 3.5, -67.6, -16.7])
    end = pref + d([1.0, -2.0, -360.0, 0.0, 0.0, 0.5, 0.0])  # j3 at -181 deg
    assert cpu_planner._wound_distance(end, pref) == pytest.approx(d(2.0))
    end[1] = pref[1] + 2 * np.pi  # a limited joint has no other winding
    assert cpu_planner._wound_distance(end, pref) == pytest.approx(2 * np.pi)


@pytest.mark.parametrize(
    "pref, why",
    [([0.0] * 6, "6 values for 7 joints"), ([float("nan")] + [0.0] * 6, "non-finite")],
)
def test_a_bad_preferred_is_refused_before_curobo(cpu_planner, pref, why):
    # cpu_planner has no cuRobo: reaching it would raise, not refuse
    res = cpu_planner.plan_to_pose(
        [0.4, 0.0, 0.3], [0, 0, 0, 1], cpu_planner.retract_pose, preferred=pref
    )
    assert not res.success and res.status == "BAD_PREFERRED"
    assert why in res.error


# ------------------------------------------- held preset (GoToPreset HOLD_LEVEL)
@pytest.fixture
def held(cpu_planner, monkeypatch):
    """cpu_planner with a stub IK and plan_to_pose: `held.ik` returns the
    configurations (controller order) put in held.answers, all successful;
    every solve_single and plan_to_pose call is recorded."""
    math_mod = types.ModuleType("curobo.types.math")
    math_mod.Pose = lambda position, quaternion: types.SimpleNamespace(
        position=position, quaternion=quaternion
    )
    for name in ("curobo", "curobo.types"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "curobo.types.math", math_mod)
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    monkeypatch.setattr(p, "_tensor", lambda data: np.asarray(data, dtype=float))
    # a sideways tool (approach along +x), wherever the arm is
    monkeypatch.setattr(
        p,
        "fk",
        lambda q, quat_order="xyzw": (
            [0.4, 0.0, 0.3],
            [0.0, 0.7071068, 0.0, 0.7071068]
            if quat_order == "xyzw"
            else [0.7071068, 0.0, 0.7071068, 0.0],
        ),
    )
    rec = types.SimpleNamespace(answers=[], ik=[], plans=[], events=[])

    def solve_single(goal, **kw):
        rec.ik.append(kw)
        rec.events.append("ik")
        k = kw["return_seeds"]
        sols = np.zeros((k, 7))
        ok = np.zeros(k, dtype=bool)
        for i, q in enumerate(rec.answers[:k]):
            sols[i], ok[i] = q, True
        return types.SimpleNamespace(solution=_T(sols[None]), success=_T(ok[None]))

    p._motion_gen = types.SimpleNamespace(
        ik_solver=types.SimpleNamespace(solve_single=solve_single),
        reset=lambda reset_seed: rec.events.append(("reset", reset_seed)),
    )

    def plan_to_pose(*a, **kw):
        rec.plans.append((a, kw))
        start = a[2] if len(a) > 2 else kw["start"]
        end = np.asarray(kw.get("preferred", start), dtype=float)
        traj = types.SimpleNamespace(positions=np.stack([start, end]))
        from rammp_curobo.types import PlanResult

        return PlanResult(
            success=True,
            joint_traj=traj,
            timing=0.1,
            error=None,
            final_joints=end,
            preferred_mismatch_rad=0.0,
        )

    monkeypatch.setattr(p, "plan_to_pose", plan_to_pose)
    rec.planner = p
    return rec


def test_hold_none_takes_todays_path(held, monkeypatch):
    p = held.planner

    def held_path(*a):
        raise AssertionError("_plan_held_preset called")

    monkeypatch.setattr(p, "_plan_held_preset", held_path)
    preset, start = list(p.retract_pose), list(p.retract_pose)
    start[0] += 0.5
    for kw in ({}, {"hold": None}, {"hold": 0}):
        p.plan_to_joints(preset, start, method="fk_pose", **kw)
    # the same plan_to_pose call each time: today's FK-pose path, no hold
    assert len(held.plans) == 3
    assert held.plans[0][1] == {
        "start": start,
        "quat_order": "wxyz",
        "apply_tool_correction": False,
    }
    assert held.plans[1] == held.plans[0] and held.plans[2] == held.plans[0]
    assert not held.ik


@pytest.mark.parametrize("hold", [2, 9])
def test_other_holds_are_refused(held, hold):
    p = held.planner
    res = p.plan_to_joints(p.retract_pose, p.retract_pose, hold=hold)
    assert not res.success and res.status == "BAD_CONSTRAINT"
    assert str(hold) in res.error
    assert not held.ik and not held.plans


def test_no_ik_answer_fails_ik_fail(held):
    from rammp_curobo.constraints import HOLD_LEVEL

    p = held.planner
    res = p.plan_to_joints(p.retract_pose, p.retract_pose, hold=HOLD_LEVEL)
    assert not res.success and res.status == "IK_FAIL"
    assert "tilt" in res.error
    assert len(held.ik) == 1 and not held.plans


def test_shape_guard_refuses_past_the_limit(held):
    from rammp_curobo.constraints import HOLD_LEVEL

    p = held.planner
    assert p.max_preset_shape_deg == 20.0
    answer = list(p.retract_pose)
    answer[1] += math.radians(25.0)
    held.answers = [answer]
    res = p.plan_to_joints(p.retract_pose, p.retract_pose, hold=HOLD_LEVEL)
    assert not res.success and res.status == "PRESET_SHAPE"
    assert "25" in res.error and "20" in res.error
    assert not held.plans


@pytest.mark.parametrize(
    "reseed, events", [(True, [("reset", True), "ik"]), (False, ["ik"])]
)
def test_held_ik_is_reseeded_like_every_plan(held, reseed, events):
    from rammp_curobo.constraints import HOLD_LEVEL

    p = held.planner
    p.reseed_each_plan = reseed
    p.plan_to_joints(p.retract_pose, p.retract_pose, hold=HOLD_LEVEL)
    # the reset comes before the IK call, so its answers do not depend on the last plan
    assert held.events == events


@pytest.mark.parametrize("seeds, k", [(None, 32), (512, 128), (16, 16)])
def test_k_is_capped_at_the_ik_seed_count(held, seeds, k):
    from rammp_curobo.constraints import HOLD_LEVEL

    p = held.planner
    p.num_ik_seeds = seeds
    p.plan_to_joints(p.retract_pose, p.retract_pose, hold=HOLD_LEVEL)
    assert held.ik[0]["return_seeds"] == k


def test_held_preset_plans_held_to_the_answer_nearest_the_preset(held):
    from rammp_curobo.constraints import HOLD_LEVEL

    p = held.planner
    preset = list(p.retract_pose)
    far, near = list(preset), list(preset)
    far[1] += math.radians(10.0)
    near[1] += math.radians(3.0)
    near[4] += math.radians(90.0)  # the wrist rolled to fit
    held.answers = [far, near]
    start = list(preset)
    start[0] += 0.5
    res = p.plan_to_joints(preset, start, hold=HOLD_LEVEL)
    assert res.success, res.error
    ((a, kw),) = held.plans
    assert a[0] == [0.4, 0.0, 0.3] and a[2] == start
    assert kw["apply_tool_correction"] is False
    assert kw["constraint"].hold == HOLD_LEVEL
    assert kw["preferred"] == pytest.approx(near) and kw["preferred_exact"] is True
    # IK was asked from the preset: its null-space target and seed
    ik = held.ik[0]
    assert ik["retract_config"] == pytest.approx(np.array([preset]))
    assert ik["seed_config"] == pytest.approx(np.array([[preset]]))
    assert res.goal_mismatch_rad == pytest.approx(0.0)
    assert res.preferred_mismatch_rad is None and res.error is None
    assert "3.0 deg" in res.note and "90.0 deg" in res.note


def test_shape_guard_checks_where_the_plan_ends(held, monkeypatch):
    from rammp_curobo.constraints import HOLD_LEVEL
    from rammp_curobo.types import PlanResult

    p = held.planner
    preset = list(p.retract_pose)
    answer, end = list(preset), list(preset)
    answer[1] += math.radians(19.9)  # passes the goal guard
    end[1] += math.radians(20.2)  # but the plan ends past the limit
    held.answers = [answer]
    traj = types.SimpleNamespace(positions=np.stack([preset, end]))
    monkeypatch.setattr(
        p,
        "plan_to_pose",
        lambda *a, **kw: PlanResult(
            success=True,
            joint_traj=traj,
            timing=0.1,
            error=None,
            final_joints=np.asarray(end),
            preferred_mismatch_rad=0.0,
        ),
    )
    res = p.plan_to_joints(preset, preset, hold=HOLD_LEVEL)
    assert not res.success and res.status == "PRESET_SHAPE"
    assert "ends 20.2 deg" in res.error


@pytest.mark.parametrize("exact, zeroed", [(True, True), (False, False)])
@pytest.mark.parametrize("raises", [False, True])
def test_an_exact_ik_override_clears_lbfgs_best_q(
    cpu_planner, monkeypatch, exact, zeroed, raises
):
    # cuRobo 0.7.8 keeps best_q across solves; an exact plan must leave none
    # of its all-seeds-equal answer behind, even when planning raises
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    monkeypatch.setattr(p, "_tensor", lambda data: np.asarray(data, dtype=float))
    p._torch = types.SimpleNamespace(cat=np.concatenate)
    best_q = types.SimpleNamespace(zeroed=False)
    best_q.zero_ = lambda: setattr(best_q, "zeroed", True)
    mg = types.SimpleNamespace(
        _dof=7,
        ik_solver=types.SimpleNamespace(
            solver=types.SimpleNamespace(
                optimizers=[types.SimpleNamespace(best_q=best_q), object()]
            )
        ),
    )
    p._motion_gen = mg
    with contextlib.suppress(RuntimeError):
        with p._ik_toward(p.retract_pose, exact=exact):
            assert hasattr(mg, "_solve_ik_from_solve_state")
            if raises:
                raise RuntimeError("plan_single raised")
    assert not hasattr(mg, "_solve_ik_from_solve_state")
    assert best_q.zeroed is zeroed


def test_held_preset_measures_the_chain_joints_under_a_reordered_config(held):
    # joint_names may reorder the joints; "joints 1-4" are still the chain's
    from rammp_curobo.constraints import HOLD_LEVEL

    p = held.planner
    names = list(p.joint_names)
    names[0], names[4] = names[4], names[0]  # both continuous on the Gen3
    p.joint_names = names
    preset = list(p.retract_pose)
    preset_c = p._to_curobo_order(preset)
    j1 = names.index(p._curobo_joint_names[0])  # arm_joint_1 in controller order

    far = list(preset_c)
    far[0] += math.radians(25.0)  # IK answers come back in cuRobo order
    held.answers = [far]
    res = p.plan_to_joints(preset, preset, hold=HOLD_LEVEL)
    assert not res.success and res.status == "PRESET_SHAPE"
    assert "25.0 deg" in res.error

    near = list(preset_c)
    near[0] += math.radians(3.0)
    held.answers = [near]
    res = p.plan_to_joints(preset, preset, hold=HOLD_LEVEL)
    assert res.success, res.error
    want = list(preset)
    want[j1] += math.radians(3.0)
    assert held.plans[-1][1]["preferred"] == pytest.approx(want)
    assert "arm (joints 1-4) 3.0 deg" in res.note


def test_held_goal_mismatch_is_the_end_to_the_chosen_goal(held, monkeypatch):
    from rammp_curobo.constraints import HOLD_LEVEL
    from rammp_curobo.types import PlanResult

    p = held.planner
    preset = list(p.retract_pose)
    answer = list(preset)
    answer[4] += math.radians(90.0)  # wrist rolled: far from target_joints
    held.answers = [answer]
    traj = types.SimpleNamespace(positions=np.stack([preset, answer]))
    monkeypatch.setattr(
        p,
        "plan_to_pose",
        lambda *a, **kw: PlanResult(
            success=True,
            joint_traj=traj,
            timing=0.1,
            error=None,
            final_joints=np.asarray(answer),
            preferred_mismatch_rad=0.01,  # plan_to_pose's gap to `preferred`
        ),
    )
    res = p.plan_to_joints(preset, preset, hold=HOLD_LEVEL)
    assert res.success, res.error
    assert res.goal_mismatch_rad == pytest.approx(0.01)
    assert res.preferred_mismatch_rad is None


# --------------------------------------------------------------- seed_traj


def test_resample_seed_traj_arc_length_and_degenerate():
    from rammp_curobo.planner import _resample_seed_traj

    wp = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 3.0]])  # lengths 1 and 3 (total 4)
    out = _resample_seed_traj(wp, 5)  # arc positions 0, 1, 2, 3, 4
    assert out.shape == (5, 2)
    assert np.allclose(out[0], [0.0, 0.0])
    assert np.allclose(out[1], [1.0, 0.0])
    assert np.allclose(out[2], [1.0, 1.0])
    assert np.allclose(out[4], [1.0, 3.0])

    # degenerate zero-length path repeats waypoint 0 without dividing by zero
    same = np.array([[0.5, -0.2], [0.5, -0.2]])
    out_same = _resample_seed_traj(same, 4)
    assert out_same.shape == (4, 2) and np.allclose(out_same, [0.5, -0.2])


def test_prepare_seed_traj_unwraps_continuously_clamps_and_reorders(cpu_planner):
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    start = list(p.retract_pose)
    start[2] = 3.10  # continuous joint 3 near +pi
    # waypoint 0 is -3.10 (+2*pi away -> should unwrap to +3.18), waypoint 1 crosses further
    wp0 = list(start)
    wp0[2] = -3.10
    wp1 = list(start)
    wp1[2] = -3.00
    seed_ctrl, seed, err = p._prepare_seed_traj([wp0, wp1], start)
    # `start` is prepended (wp0 is 0.08 rad from it after unwrapping)
    assert err is None and seed.shape == (3, 7) and seed_ctrl.shape == (3, 7)
    assert seed[0, 2] == pytest.approx(start[2], abs=1e-6)
    assert seed[1, 2] == pytest.approx(-3.10 + 2 * math.pi, abs=1e-6)
    assert seed[2, 2] == pytest.approx(-3.00 + 2 * math.pi, abs=1e-6)

    # Crossing past a continuous joint's planning limit clips without a 2*pi jump
    near_hi = list(start)
    near_hi[2] = 6.0  # near +2*pi planning limit (~6.18)
    past_hi = list(start)
    past_hi[2] = 6.5  # past +2*pi planning limit
    _, seed_clip, err_c = p._prepare_seed_traj([near_hi, past_hi], near_hi)
    assert err_c is None
    assert abs(seed_clip[1, 2] - seed_clip[0, 2]) < 0.5  # clipped, no -2*pi wrap

    # Reordered Trajectory input maps cleanly into cuRobo cspace order
    from rammp_curobo.types import Trajectory

    rev_names = list(reversed(p.joint_names))
    traj = Trajectory(
        joint_names=rev_names,
        positions=np.array([list(reversed(start)), list(reversed(start))]),
        velocities=None,
        accelerations=None,
        dt=0.02,
    )
    _, seed_t, err_t = p._prepare_seed_traj(traj, start)
    assert err_t is None and np.allclose(seed_t[0], start, atol=1e-6)


def test_prepare_seed_traj_anchors_the_seed_to_the_start(cpu_planner):
    """A seed that does not begin where the arm is gets `start` prepended:
    the plan begins at the start state whatever the seed says."""
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    start = list(p.retract_pose)
    away = list(start)
    away[0] += 0.4
    end = list(start)
    end[0] += 0.8

    seed_ctrl, _, err = p._prepare_seed_traj([away, end], start)
    assert err is None and seed_ctrl.shape == (3, 7)
    assert np.allclose(seed_ctrl[0], start, atol=1e-9)
    assert np.allclose(seed_ctrl[1], away, atol=1e-9)

    # A seed already at the start is left alone (no duplicate first point).
    at_start, _, err_s = p._prepare_seed_traj([start, end], start)
    assert err_s is None and at_start.shape == (2, 7)
    assert np.allclose(at_start[0], start, atol=1e-9)


@pytest.mark.parametrize(
    "bad, substr",
    [
        ([[0.0] * 7], "at least 2"),
        ([[0.0] * 6, [0.0] * 6], "expected (M, 7)"),
        ([0.0] * 7, "expected (M, 7)"),
        ([[math.nan] + [0.0] * 6, [0.0] * 7], "non-finite"),
    ],
)
def test_prepare_seed_traj_rejects_bad_inputs(cpu_planner, bad, substr):
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    ctrl, seed, err = p._prepare_seed_traj(bad, p.retract_pose)
    assert ctrl is None and seed is None and err[0] == "BAD_SEED" and substr in err[1]


def test_plan_to_joints_and_pose_refuse_bad_seed_before_curobo(cpu_planner):
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    r_j = p.plan_to_joints(p.retract_pose, p.retract_pose, seed_traj=[[0.0] * 7])
    assert not r_j.success and r_j.status == "BAD_SEED"
    r_p = p.plan_to_pose(
        [0.4, 0.0, 0.4], [0.0, 0.0, 0.0, 1.0], p.retract_pose, seed_traj=[[0.0] * 7]
    )
    assert not r_p.success and r_p.status == "BAD_SEED"


def test_seed_deviation_arc_length_and_continuous_wrap(cpu_planner):
    p = cpu_planner
    seed = np.zeros((3, 7))
    seed[1, 0] = 0.5
    seed[2, 0] = 1.0
    # Identical path with a 2*pi wrap on continuous joint 3 (index 2): 0 deviation
    pos = np.zeros((5, 7))
    pos[:, 0] = np.linspace(0.0, 1.0, 5)
    pos[:, 2] = 2 * math.pi
    assert p._seed_deviation(pos, seed) == pytest.approx(0.0, abs=1e-6)
    # 0.25 rad bump on joint 1 at midpoint
    pos[2, 1] = 0.25
    assert p._seed_deviation(pos, seed) == pytest.approx(0.25, abs=1e-6)


def test_splice_ramp_is_zero_until_the_tail_and_one_at_the_end():
    from rammp_curobo.planner import SEED_SPLICE_TAIL, _splice_ramp

    ramp = _splice_ramp(21).reshape(-1)
    assert ramp[0] == 0.0 and ramp[-1] == 1.0
    assert np.all(np.diff(ramp) >= 0.0)
    # zero over the first 1 - SEED_SPLICE_TAIL of the horizon: the seed's shape
    # there is untouched, only the turn onto the slot's own goal is spliced.
    n_tail = int(round(SEED_SPLICE_TAIL * 20))
    assert np.all(ramp[: 21 - 1 - n_tail] == 0.0)
    assert np.all(ramp[21 - n_tail :] > 0.0)
    # a horizon too short to carve a tail out of still ends at its own goal
    assert _splice_ramp(2).reshape(-1).tolist() == [0.0, 1.0]


def test_seed_trajopt_fills_all_slots_keeps_ik_goals_and_cleans_up(cpu_planner):
    from rammp_curobo.planner import _splice_ramp

    p = cpu_planner
    seen = []

    class _FakeTensor(np.ndarray):
        def clone(self):
            return self.copy().view(_FakeTensor)

        def view(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], type):
                return super().view(shape[0])
            return self.reshape(*shape).view(_FakeTensor)

        def repeat(self, *reps):
            return np.tile(np.asarray(self), reps).view(_FakeTensor)

        def contiguous(self):
            return np.ascontiguousarray(self).view(_FakeTensor)

    class _FakeInst:
        action_horizon = 6

    class _FakeMG:
        trajopt_solver = _FakeInst()
        finetune_trajopt_solver = _FakeInst()
        finetune_js_trajopt_solver = _FakeInst()

        def _solve_trajopt_from_solve_state(
            self, goal, solve_state, act_seed=None, **kw
        ):
            seen.append(act_seed)
            return "ok"

    p._motion_gen = _FakeMG()
    p._tensor = lambda a: np.asarray(a, dtype=float).view(_FakeTensor)
    seed = np.zeros((3, 7))
    seed[-1] = 1.0
    goal = types.SimpleNamespace(current_state="s", goal_state="g")
    ss = types.SimpleNamespace(num_trajopt_seeds=4)

    with p._seed_trajopt(seed):
        # Initial JS pass (act_seed=None): fills ALL 4 slots with seed
        p._motion_gen._solve_trajopt_from_solve_state(goal, ss, act_seed=None)
        # Initial pose pass (4D act_seed pre-built from IK): the seed goes into
        # ALL 4 slots, spliced so each slot still ENDS at its own IK goal
        pre = np.zeros((4, 1, 6, 7))
        for s in range(4):
            pre[s, 0, -1, :] = 7.0 + s  # this slot's goal IK solution
        pre = pre.view(_FakeTensor)
        p._motion_gen._solve_trajopt_from_solve_state(goal, ss, act_seed=pre)
        # Finetune pass (finetune_trajopt_solver): passed through untouched
        p._motion_gen._solve_trajopt_from_solve_state(
            goal,
            ss,
            act_seed="finetune_seed",
            trajopt_instance=p._motion_gen.finetune_trajopt_solver,
        )
    assert "_solve_trajopt_from_solve_state" not in vars(p._motion_gen)
    assert seen[0].shape == (4, 1, 6, 7)
    assert np.allclose(seen[0][:, 0, 0], 0.0) and np.allclose(seen[0][:, 0, -1], 1.0)
    assert seen[1].shape == (4, 1, 6, 7)
    # Every slot starts at the seed's start and ends at ITS OWN IK goal, with
    # the end gap spread along the slot: the seed shapes the path, the IK goal
    # decides the end branch (so preferred_joints / HOLD_LEVEL still steer it).
    seed_h = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])  # seed resampled to H=6
    ramp = _splice_ramp(6).reshape(-1)
    for s in range(4):
        goal_q = 7.0 + s
        want = seed_h + ramp * (goal_q - 1.0)
        assert np.allclose(seen[1][s, 0, :, 0], want)
        assert np.allclose(seen[1][s, 0, -1], goal_q)
    assert np.allclose(seen[1][:, 0, 0], 0.0)
    # the turn onto each slot's own goal is confined to the horizon's tail
    assert np.allclose(seen[1][:, 0, 2, 0], seed_h[2])
    assert seen[2] == "finetune_seed"

    # Exception inside block still removes the shadow
    with pytest.raises(RuntimeError), p._seed_trajopt(seed):
        raise RuntimeError("boom")
    assert "_solve_trajopt_from_solve_state" not in vars(p._motion_gen)


def test_seeded_js_falls_back_to_default_seeds_on_trajopt_fail(
    cpu_planner, monkeypatch
):
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    start = list(p.retract_pose)
    goal = list(start)
    goal[0] += 0.3
    calls = []

    def fake_plan_js(start_state, goal_state, plan_cfg):
        shadowed = "_solve_trajopt_from_solve_state" in vars(p._motion_gen)
        calls.append(shadowed)
        if shadowed:
            return types.SimpleNamespace(success=_T(False), status="TRAJOPT_FAIL")
        q = np.linspace(start, goal, 4)
        ordered = types.SimpleNamespace(
            position=_T(q), velocity=None, acceleration=None
        )
        plan = types.SimpleNamespace(get_ordered_joint_state=lambda names: ordered)
        return types.SimpleNamespace(
            success=_T(True),
            status="OK",
            interpolation_dt=0.02,
            get_interpolated_plan=lambda: plan,
        )

    resets = []

    class _MG:
        def _solve_trajopt_from_solve_state(self, *a, **kw):
            return None

        def reset(self, reset_seed=False):
            resets.append(reset_seed)

    mg = _MG()
    mg.plan_single_js = fake_plan_js
    p._motion_gen = mg
    p.reseed_each_plan = True
    monkeypatch.setattr(p, "_curobo_state", lambda q: q)
    monkeypatch.setattr(p, "_start_state", lambda q: q)
    monkeypatch.setattr(p, "_plan_config", lambda: None)
    monkeypatch.setattr(p, "_feasible", lambda qs: np.ones(len(qs), dtype=bool))

    mid = list(start)
    mid[1] += 0.2
    res = p.plan_to_joints(goal, start, method="js", seed_traj=[start, mid, goal])
    assert res.success, res.error
    assert calls == [True, False]  # first seeded, then unseeded fallback
    assert resets == [True, True]  # reseeded before seeded attempt AND before fallback
    assert res.seed_fallback is True
    assert res.seed_deviation_rad == pytest.approx(0.2, abs=0.02)


def test_verify_seed_homotopy_allows_same_side_and_refuses_obstacle_crossing(
    cpu_planner, monkeypatch
):
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    seed = np.zeros((5, 7))
    seed[:, 0] = np.linspace(0.0, 1.0, 5)
    seed[2, 1] = -0.3
    plan = np.zeros((5, 7))
    plan[:, 0] = np.linspace(0.0, 1.0, 5)
    plan[2, 1] = +0.3

    # 1. Free homotopy sheet (same homotopy class) -> passes.
    monkeypatch.setattr(p, "_feasible", lambda qs: np.ones(len(qs), dtype=bool))
    assert p._verify_seed_homotopy(plan, seed, n_arc=5, n_blend=7) == (None, None)

    # 2. Grazing seed (infeasible near lam=0) pushed monotonically out on the same side -> passes.
    def grazing_only(qs):
        # Infeasible only when joint 1 < -0.15 (at the seed side, not between).
        return np.asarray(qs)[:, 1] >= -0.15

    monkeypatch.setattr(p, "_feasible", grazing_only)
    assert p._verify_seed_homotopy(plan, seed, n_arc=5, n_blend=7) == (None, None)

    # 3. Obstacle strictly between seed (j1=-0.3) and plan (j1=+0.3) around j1=0 -> refused.
    def obstacle_between(qs):
        qs = np.asarray(qs)
        hit = (np.abs(qs[:, 0] - 0.5) < 0.2) & (np.abs(qs[:, 1]) < 0.1)
        return ~hit

    monkeypatch.setattr(p, "_feasible", obstacle_between)
    why, skipped = p._verify_seed_homotopy(plan, seed, n_arc=5, n_blend=7)
    assert skipped is None
    assert why is not None and "conservative" in why and "straight-line" in why

    # 4. All-False row (e.g. check_constraints raised) -> fails closed, never open.
    monkeypatch.setattr(p, "_feasible", lambda qs: np.zeros(len(qs), dtype=bool))
    why_fail_closed, skipped = p._verify_seed_homotopy(plan, seed, n_arc=5, n_blend=7)
    assert skipped is None
    assert why_fail_closed is not None and "feasibility check" in why_fail_closed


def test_verify_seed_homotopy_pins_the_path_ends(cpu_planner, monkeypatch):
    """An end the plan does not share with the seed cannot raise a false
    alarm: a near end is pinned onto the plan's, a far one skips the check."""
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)

    def wall(lo_j0, hi_j0):
        # Obstacle around j1 = 0 over a stretch of the path.
        return lambda qs: ~(
            (np.asarray(qs)[:, 0] >= lo_j0)
            & (np.asarray(qs)[:, 0] <= hi_j0)
            & (np.abs(np.asarray(qs)[:, 1]) < 0.05)
        )

    # Same shape, but the plan ENDS 0.3 rad off the seed's end on the far side
    # of an obstacle (two configurations of one goal pose). Blending the two
    # unrelated ends crosses the obstacle; pinning the seed's end onto the
    # plan's leaves nothing to cross, so the plan is not refused.
    seed_end = np.zeros((5, 7))
    seed_end[:, 0] = np.linspace(0.0, 1.0, 5)
    seed_end[:, 1] = np.linspace(0.0, -0.15, 5)
    plan_end = np.zeros((5, 7))
    plan_end[:, 0] = np.linspace(0.0, 1.0, 5)
    plan_end[:, 1] = np.linspace(0.0, +0.15, 5)
    monkeypatch.setattr(p, "_feasible", wall(0.5, 1.0))
    assert p._verify_seed_homotopy(plan_end, seed_end, n_arc=5, n_blend=7) == (
        None,
        None,
    )

    # The same at the START end (a seed that does not begin where the arm is).
    seed_start = np.zeros((5, 7))
    seed_start[:, 0] = np.linspace(0.0, 1.0, 5)
    seed_start[:, 1] = np.linspace(-0.15, 0.0, 5)
    plan_start = np.zeros((5, 7))
    plan_start[:, 0] = np.linspace(0.0, 1.0, 5)
    plan_start[:, 1] = np.linspace(+0.15, 0.0, 5)
    monkeypatch.setattr(p, "_feasible", wall(0.0, 0.5))
    assert p._verify_seed_homotopy(plan_start, seed_start, n_arc=5, n_blend=7) == (
        None,
        None,
    )

    # A plan that ended on a far-away IK branch: pinning would shear the seed
    # into a path nobody sent, so the check is SKIPPED, not failed.
    branch = plan_end.copy()
    branch[-1, 3] = 2.6  # wrist flip at the goal pose
    monkeypatch.setattr(p, "_feasible", lambda qs: np.zeros(len(qs), dtype=bool))
    why, skipped = p._verify_seed_homotopy(branch, seed_end, n_arc=5, n_blend=7)
    assert why is None
    assert skipped is not None and "homotopy check skipped" in skipped
    assert "149" in skipped  # 2.6 rad in degrees

    # The gap it skips at is a parameter, so a caller can tighten it.
    monkeypatch.setattr(p, "_feasible", lambda qs: np.ones(len(qs), dtype=bool))
    tight = p._verify_seed_homotopy(
        plan_end, seed_end, n_arc=5, n_blend=7, max_end_gap_rad=0.1
    )
    assert tight[0] is None and tight[1] is not None
    assert p._verify_seed_homotopy(
        plan_end, seed_end, n_arc=5, n_blend=7, max_end_gap_rad=0.5
    ) == (None, None)


def test_plan_to_joints_refuses_homotopy_violation(cpu_planner, monkeypatch):
    p = cpu_planner
    p._curobo_joint_names = list(p.joint_names)
    start = list(p.retract_pose)
    goal = list(start)
    goal[0] += 0.4
    seed_mid = list(start)
    seed_mid[0] += 0.2
    seed_mid[1] -= 0.3
    plan_mid = list(start)
    plan_mid[0] += 0.2
    plan_mid[1] += 0.3

    q = np.vstack([start, plan_mid, goal])
    ordered = types.SimpleNamespace(position=_T(q), velocity=None, acceleration=None)
    plan = types.SimpleNamespace(get_ordered_joint_state=lambda names: ordered)
    ok_res = types.SimpleNamespace(
        success=_T(True),
        status="OK",
        interpolation_dt=0.02,
        get_interpolated_plan=lambda: plan,
    )

    class _MG:
        def _solve_trajopt_from_solve_state(self, *a, **kw):
            return None

        def plan_single_js(self, *a, **kw):
            return ok_res

    p._motion_gen = _MG()
    monkeypatch.setattr(p, "_curobo_state", lambda q: q)
    monkeypatch.setattr(p, "_start_state", lambda q: q)
    monkeypatch.setattr(p, "_plan_config", lambda: None)
    # Obstacle centered at start[1] along the middle of the path
    monkeypatch.setattr(
        p,
        "_feasible",
        lambda qs: ~(
            (np.abs(np.asarray(qs)[:, 0] - (start[0] + 0.2)) < 0.15)
            & (np.abs(np.asarray(qs)[:, 1] - start[1]) < 0.1)
        ),
    )

    res = p.plan_to_joints(
        goal, start, method="auto", seed_traj=[start, seed_mid, goal]
    )
    assert not res.success and res.status == "HOMOTOPY_VIOLATED"
    assert "conservative" in res.error
