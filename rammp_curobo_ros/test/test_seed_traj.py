"""PlanToJoints and PlanToPose optional seed_traj — no ROS runtime, no GPU.

Empty (`points` empty) means no seed trajectory, so older clients plan as
before; anything else must have >= 2 finite configurations matching the
planner's joints, is forwarded to the planner, and its point count is logged
in plan_log.
"""

import json
import math
import threading
import types

import numpy as np
import pytest

try:
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    from rammp_curobo_interfaces.action import PlanToJoints, PlanToPose
    from rammp_curobo_ros.conversions import seed_traj_from_msg
    from rammp_curobo_ros.planner_node import RammpCuroboNode
except ImportError:  # pragma: no cover
    pytest.skip(
        "ROS message packages not on PYTHONPATH (source ROS 2 first)",
        allow_module_level=True,
    )

from rammp_curobo.types import PlanResult, Trajectory

JOINTS = ["arm_joint_%d" % i for i in range(1, 8)]
HOME = [0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, -0.2923]
GOAL = [0.5711, -1.9048, 3.1208, -2.0846, 0.0614, -1.1793, -0.2923]


def _seed_msg(rows, joint_names=()):
    msg = JointTrajectory()
    msg.joint_names = list(joint_names)
    for r in rows:
        pt = JointTrajectoryPoint()
        pt.positions = list(r)
        msg.points.append(pt)
    return msg


def test_empty_seed_means_none():
    assert seed_traj_from_msg(JointTrajectory(), JOINTS) == (None, None)


def test_seed_reorders_by_joint_names():
    rev = list(reversed(JOINTS))
    msg = _seed_msg([list(reversed(HOME)), list(reversed(GOAL))], joint_names=rev)
    rows, why = seed_traj_from_msg(msg, JOINTS)
    assert why is None
    assert rows == [pytest.approx(HOME), pytest.approx(GOAL)]


def test_seed_validation_errors():
    _, why1 = seed_traj_from_msg(_seed_msg([HOME]), JOINTS)
    assert "at least 2" in why1
    _, why2 = seed_traj_from_msg(_seed_msg([HOME[:6], GOAL[:6]]), JOINTS)
    assert "6 positions, expected 7" in why2
    _, why3 = seed_traj_from_msg(_seed_msg([[math.nan] + HOME[1:], GOAL]), JOINTS)
    assert "non-finite" in why3
    _, why4 = seed_traj_from_msg(
        _seed_msg([HOME, GOAL], joint_names=["wrong"] + JOINTS[1:]), JOINTS
    )
    assert "seed_traj joints" in why4


class _Planner:
    joint_names = JOINTS
    world_boxes = []

    def __init__(self, seed_fallback=False, seed_homotopy_skipped=None):
        self.pose_calls = []
        self.joint_calls = []
        self.seed_fallback = seed_fallback
        self.seed_homotopy_skipped = seed_homotopy_skipped

    def plan_to_pose(
        self,
        pos,
        quat,
        start,
        constraint=None,
        via=None,
        preferred=None,
        seed_traj=None,
    ):
        self.pose_calls.append(seed_traj)
        traj = Trajectory(JOINTS, np.zeros((3, 7)), None, None, 0.02)
        return PlanResult(
            success=True,
            joint_traj=traj,
            timing=0.1,
            error=None,
            status="OK",
            seed_deviation_rad=math.radians(3.2) if seed_traj is not None else None,
            seed_fallback=self.seed_fallback if seed_traj is not None else False,
            seed_homotopy_skipped=self.seed_homotopy_skipped
            if seed_traj is not None
            else None,
        )

    def plan_to_joints(self, target, start, hold=None, seed_traj=None):
        self.joint_calls.append(seed_traj)
        traj = Trajectory(JOINTS, np.zeros((3, 7)), None, None, 0.02)
        return PlanResult(
            success=True,
            joint_traj=traj,
            timing=0.1,
            error=None,
            status="OK",
            seed_deviation_rad=math.radians(1.5) if seed_traj is not None else None,
            seed_fallback=self.seed_fallback if seed_traj is not None else False,
            seed_homotopy_skipped=self.seed_homotopy_skipped
            if seed_traj is not None
            else None,
        )


def _node(tmp_path):
    logger = types.SimpleNamespace(
        warning=lambda _: None, info=lambda _: None, error=lambda _: None
    )
    node = types.SimpleNamespace(
        plan_log=str(tmp_path / "plan_log.jsonl"),
        planner=_Planner(),
        get_logger=lambda: logger,
        example_mode=False,
        _plan_lock=threading.Lock(),
    )
    for name in ("_plan", "_finish_plan", "_tag", "_log_result", "_log_plan"):
        method = getattr(RammpCuroboNode, name)
        setattr(node, name, lambda *a, m=method, **k: m(node, *a, **k))
    return node


def _logged_goal(tmp_path):
    (line,) = (tmp_path / "plan_log.jsonl").read_text().splitlines()
    return json.loads(line)["goal"]


def _handle(req):
    h = types.SimpleNamespace(request=req, outcome=None)
    h.succeed = lambda: setattr(h, "outcome", "succeeded")
    h.abort = lambda: setattr(h, "outcome", "aborted")
    return h


def test_seed_traj_reaches_plan_to_joints_and_log(tmp_path):
    node = _node(tmp_path)
    req = PlanToJoints.Goal(
        target_joints=GOAL, start_joints=HOME, seed_traj=_seed_msg([HOME, GOAL])
    )
    h = _handle(req)
    res = RammpCuroboNode._plan_to_joints_cb(node, h)
    assert h.outcome == "succeeded" and res.success
    assert "max 1.5 deg from seed_traj" in res.message
    assert "fallback" not in res.message
    assert node.planner.joint_calls == [[pytest.approx(HOME), pytest.approx(GOAL)]]
    assert _logged_goal(tmp_path)["seed_traj_points"] == 2


def test_seed_traj_reaches_plan_to_pose_and_log(tmp_path):
    node = _node(tmp_path)
    node.planner.seed_fallback = True
    req = PlanToPose.Goal(start_joints=HOME, seed_traj=_seed_msg([HOME, GOAL]))
    req.target.orientation.w = 1.0
    h = _handle(req)
    res = RammpCuroboNode._plan_to_pose_cb(node, h)
    assert h.outcome == "succeeded" and res.success
    assert "max 3.2 deg from seed_traj (default-seed fallback)" in res.message
    assert node.planner.pose_calls == [[pytest.approx(HOME), pytest.approx(GOAL)]]
    assert _logged_goal(tmp_path)["seed_traj_points"] == 2


def test_a_skipped_homotopy_check_is_in_the_message(tmp_path):
    """A plan whose end was too far from the seed to compare says so instead
    of claiming the seed's homotopy class was verified."""
    node = _node(tmp_path)
    node.planner.seed_homotopy_skipped = (
        "homotopy check skipped: the plan ends 149.0 deg from seed_traj"
    )
    req = PlanToPose.Goal(start_joints=HOME, seed_traj=_seed_msg([HOME, GOAL]))
    req.target.orientation.w = 1.0
    h = _handle(req)
    res = RammpCuroboNode._plan_to_pose_cb(node, h)
    assert h.outcome == "succeeded" and res.success
    assert "max 3.2 deg from seed_traj" in res.message
    assert "homotopy check skipped" in res.message


def test_bad_seed_traj_aborts_before_planning(tmp_path):
    node = _node(tmp_path)
    req = PlanToJoints.Goal(
        target_joints=GOAL, start_joints=HOME, seed_traj=_seed_msg([HOME])
    )
    h = _handle(req)
    res = RammpCuroboNode._plan_to_joints_cb(node, h)
    assert h.outcome == "aborted" and not res.success
    assert "at least 2" in res.message
    assert node.planner.joint_calls == []
