"""Message <-> library-type conversions. Pure functions, unit-testable."""

import math

import numpy as np
from builtin_interfaces.msg import Duration as DurationMsg
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from rammp_curobo import Trajectory
from rammp_curobo.geometry import quat_xyzw_to_euler_deg


def duration_msg(seconds):
    sec = int(seconds)
    return DurationMsg(sec=sec, nanosec=int(round((seconds - sec) * 1e9)))


def trajectory_to_msg(traj):
    """rammp_curobo Trajectory -> trajectory_msgs/JointTrajectory.

    Point k is stamped at (k + 1) * dt, the library's convention: point 0
    is one step in the future so the executing controller ramps from the
    current (matching) state instead of jumping. The header carries the
    planning frame (arm_mount); the consumer refuses a pose plan without it.
    """
    msg = JointTrajectory()
    msg.header.frame_id = traj.frame_id
    msg.joint_names = list(traj.joint_names)
    for k in range(traj.n_points):
        p = JointTrajectoryPoint()
        p.positions = [float(v) for v in traj.positions[k]]
        if traj.velocities is not None:
            p.velocities = [float(v) for v in traj.velocities[k]]
        if traj.accelerations is not None:
            p.accelerations = [float(v) for v in traj.accelerations[k]]
        p.time_from_start = duration_msg((k + 1) * traj.dt)
        msg.points.append(p)
    return msg


def trajectory_from_msg(msg, joint_names, frame_id=""):
    """trajectory_msgs/JointTrajectory -> (rammp_curobo Trajectory in
    `joint_names` order, None), or (None, why) when it is not a trajectory
    the planner could have produced: other joints, unevenly spaced points, or
    a point without positions and velocities. Accelerations are kept only when
    every point has them; anything non-finite is refused."""
    if sorted(msg.joint_names) != sorted(joint_names):
        return None, "joints [%s], expected [%s]" % (
            ", ".join(msg.joint_names),
            ", ".join(joint_names),
        )
    if not msg.points:
        return None, "no points"
    n = len(joint_names)
    if any(len(p.positions) != n or len(p.velocities) != n for p in msg.points):
        return None, "every point needs %d positions and %d velocities" % (n, n)
    order = [list(msg.joint_names).index(j) for j in joint_names]
    t = np.array(
        [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in msg.points]
    )
    dt = t[0] if len(t) == 1 else t[1] - t[0]
    if not dt > 0 or np.abs(np.diff(t) - dt).max(initial=0.0) > 1e-6:
        return None, "points are not evenly spaced in time"
    has_a = all(len(p.accelerations) == n for p in msg.points)
    values = [v for p in msg.points for v in (*p.positions, *p.velocities)]
    if has_a:
        values += [v for p in msg.points for v in p.accelerations]
    if not all(math.isfinite(v) for v in values):
        return None, "non-finite positions, velocities or accelerations"
    return (
        Trajectory(
            joint_names=list(joint_names),
            positions=np.array([p.positions for p in msg.points])[:, order],
            velocities=np.array([p.velocities for p in msg.points])[:, order],
            accelerations=(
                np.array([p.accelerations for p in msg.points])[:, order]
                if has_a
                else None
            ),
            dt=float(dt),
            frame_id=frame_id,
        ),
        None,
    )


def seed_traj_from_msg(msg, joint_names):
    """Optional trajectory_msgs/JointTrajectory -> (positions list in
    `joint_names` order or None, error or None).

    Empty (`msg.points` empty) means no seed trajectory (older clients omit the
    trailing field). Non-empty requires >= 2 points, finite positions matching
    `joint_names` (reordered when `msg.joint_names` is given and is a
    permutation of `joint_names`; velocities, accelerations and timestamps are
    ignored).
    """
    if msg is None or not len(msg.points):
        return None, None
    n = len(joint_names)
    if len(msg.points) < 2:
        return (
            None,
            "seed_traj has %d point(s), expected 0 or at least 2" % len(msg.points),
        )
    if len(msg.joint_names):
        if sorted(msg.joint_names) != sorted(joint_names):
            return None, "seed_traj joints [%s], expected [%s]" % (
                ", ".join(msg.joint_names),
                ", ".join(joint_names),
            )
        order = [list(msg.joint_names).index(j) for j in joint_names]
    else:
        order = list(range(n))
    rows = []
    for k, pt in enumerate(msg.points):
        if len(pt.positions) != n:
            return (
                None,
                "seed_traj point %d has %d positions, expected %d (%s)"
                % (k, len(pt.positions), n, ", ".join(joint_names)),
            )
        vals = [float(pt.positions[i]) for i in order]
        if not all(math.isfinite(v) for v in vals):
            return None, "seed_traj point %d contains a non-finite value" % k
        rows.append(vals)
    return rows, None


def obstacles_from_msg(boxes):
    """Shared CollisionBox[] -> obstacle dicts for both services (rpy_deg from the
    quaternion, which must be a unit one)."""
    out = []
    for b in boxes:
        p, q, d = b.pose.position, b.pose.orientation, b.dims
        try:
            rpy = quat_xyzw_to_euler_deg((q.x, q.y, q.z, q.w))
        except ValueError as exc:
            raise ValueError("box %r: %s" % (b.name, exc)) from None
        out.append(
            {
                "name": b.name,
                "position": [p.x, p.y, p.z],
                "rpy_deg": rpy,
                "dims": [d.x, d.y, d.z],
            }
        )
    return out
