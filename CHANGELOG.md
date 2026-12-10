# Changelog

All notable changes to this project are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project follows [semantic versioning](CONTRIBUTING.md#versioning) from 1.0.0
on. Downstream repos pin an exact tag, so **this file is how you decide whether
to move a pin** — a tag on its own does not tell you that.

Add entries under `Unreleased` as work merges into `dev`; the release PR renames
that heading to the new version and bumps the five places the number lives.

## [Unreleased]

## [2.2.0] — 2026-12-10

A minor release. `PlanToPose` and `PlanToJoints` take an optional `seed_traj`
(#89): a nominal joint-space path that warm-starts trajopt, so a capability that
already knows a clean route around a door or shelf gets a plan in that route's
homotopy class, smoothed and pushed clear of what it newly sees. The seed shapes
the path; the goal's IK, and `preferred_joints` or `hold`, still choose where it
ends. Each action gains one field appended at the end of the goal, empty meaning
today's behaviour, so `kinova_arm_ros2` needs no adoption commit
(kinova-gen3-ros2#109 moves its pin anyway, to build the same interfaces).
A caller that sends `seed_traj` needs this release on the planner side: 2.1.0
ignores the field and plans unseeded.

### Added

- Optional `seed_traj` (`trajectory_msgs/JointTrajectory`, trailing field on
  `PlanToJoints` and `PlanToPose`; `seed_traj=` keyword on
  `CuRoboPlanner.plan_to_joints` and `plan_to_pose`) to warm-start all
  parallel trajopt seed slots with a caller-supplied joint-space path, run a
  conservative straight-line homotopy check in the collision world (refusing as
  `HOMOTOPY_VIOLATED` if the straight-line blend crosses an obstacle or the
  feasibility check fails), and report `seed_deviation_rad` / `seed_fallback`
  on `PlanResult` and in the ROS result message. Empty defaults to today's
  behaviour. A seed sets the shape of the path, not the configuration it ends
  in: every seed slot keeps its own goal IK solution as its last state, so
  `preferred_joints` and `hold` still choose the end branch. The seed is
  anchored to the start state, the homotopy check pins the seed's ends onto the
  plan's, and the check is skipped (`seed_homotopy_skipped`, reported in the
  result message) when the plan ends more than 60 deg from the seed, where the
  two paths' classes are not comparable.

## [2.1.0] — 2026-12-05

A minor release. A pose goal can be steered onto the arm's preferred IK
branch with `PlanToPose.preferred_joints` (#81, #83), and a held container can
be carried to a preset's arm shape without tipping it with `PlanToJoints.hold`
(`HOLD_LEVEL`, #84). A capability engine in another container can add, move,
remove and replace collision boxes over ROS (`/rammp_curobo/add_obstacles`,
`/rammp_curobo/update_scene`; #53, #71, #80), and plans can be made repeatable
(#74). `PlanToPose` and `PlanToJoints` each gain one field appended at the end
of the goal, defaulting to today's behaviour, so `kinova_arm_ros2` needs no
adoption commit; it uses the new fields in kinova-gen3-ros2#93 and #94. The
shared types come from rammp-interfaces-ros2 v2.3.0 (`rammp.repos`, #86); a
caller of the new services needs them too, from that release or a rammp-base
built on it (2.4.0-jp6).

### Added

- **`PlanToPose.preferred_joints`: choose the IK branch a pose goal ends on**
  (#81). A pose goal used to end on whichever joint solution cuRobo's IK
  found nearest the start (on gen_1_5, a carry back to home's tool pose ended
  with joint 1 at 70 deg and joint 3 at -123 deg, home's are 27 and 179).
  cuRobo v0.7.8's `plan_single` seeds the goal IK from the start and uses it
  as the null-space target; the robot file's `retract_config` never steers
  it. A non-empty `preferred_joints` (rad, `start_joints`' order) replaces
  that target and leads the seeds (`[preferred, start]`). Continuous joints
  take the winding nearest the start, then every joint is clamped into the
  planning limits. A strong nudge, not a guarantee: the result message says
  how far the end landed from it. Appended at the end of the goal with an
  empty default: MINOR (CONTRIBUTING's carve-out). In the library,
  `plan_to_pose(..., preferred=)` and `PlanResult.preferred_mismatch_rad`.
  It overrides cuRobo's PRIVATE `MotionGen._solve_ik_from_solve_state` for
  that plan; a GPU test pins upstream's method.
- **`/rammp_curobo/add_obstacles`: boxes into the collision world over ROS, no
  file** (#53, #71). `rammp_arm_interfaces/srv/AddObstacles` carries
  `CollisionBox[]` (name, pose, dims) in `frame_id` `arm_mount`; the boxes join
  the current world. `update_scene` can remove them, and `/reset` and
  `set_world` clear them. A repeated name, another frame, a non-unit orientation or
  a dim of 0 refuses the call whole. In the library,
  `CuRoboPlanner.add_obstacles(obstacles)`, and
  `geometry.quat_xyzw_to_euler_deg`. New service: MINOR.
- **`/rammp_curobo/update_scene` edits the shared pool of added boxes** (#53).
  Moves and removals target existing added boxes by name, including boxes
  supplied by `add_obstacles`. A replacement sets the entire pool, and an
  empty replacement clears it. `set_world` and `/reset` also clear it.
  Wait for a successful reply before sending a plan goal. The reply includes
  `world_boxes` and `world_capacity`. The Python API is
  `CuRoboPlanner.update_scene(boxes, remove, replace)`. The new service uses
  the shared `rammp_arm_interfaces/msg/CollisionBox` type. New service: MINOR.
- **`rammp_curobo_ros` depends on `rammp_arm_interfaces`**, the shared contract
  in rammp-interfaces-ros2, for `AddObstacles`; it serves that service and
  calls nothing of the arm's. `rammp.repos` pins it at v2.3.0 (import into `deps/` with
  `vcs import`); CI, the image, `make colcon` and `make sim-build` build it from
  that pin. It needs `ros-humble-control-msgs`.
- **Repeatable plans: three planner keys, all off by default** (cuRobo's own
  behaviour unchanged). `num_ik_seeds` (cuRobo's 32 often miss the IK solutions
  nearest the start, so one request lands on a different goal configuration
  from call to call; 512 find them; fixed at start-up), `reseed_each_plan`
  (rewind cuRobo's generators and the graph planner's roadmap before every
  plan) and `graph_fallback` (warm up the graph planner and switch it on for
  the rest of a plan after a failed attempt). New config keys: MINOR.
- **Node parameter `plan_log`**: a JSONL file to append every plan request to,
  with the collision world it was planned in and the result. `""` (the
  default) logs nothing.
- **`bench/`**: `sweep_bench.py` measures how far and how repeatably plans swing
  the arm on the chair, and replays a `plan_log`; `Dockerfile.x86` builds
  cuRobo v0.7.8 for an Ampere desktop GPU. Not in the image.
- **`PlanToJoints.hold`: carry a held container to a preset's arm shape**
  (`HOLD_NONE=0`, `HOLD_LEVEL=1`, values as `PlanToPose`'s). `HOLD_LEVEL`
  ends at the target's tool position and arm shape (joints 1-4) with the
  start's tool tilt and the target's approach heading, the wrist free to
  roll, so the final joints are not `target_joints` and `goal_mismatch_rad` is
  measured to the configuration the planner chose. No `HOLD_FIXED`: any other
  value fails the goal ("invalid constraint"). Appended at the end of the
  goal, default 0: MINOR (CONTRIBUTING's carve-out).
  In the library, `plan_to_joints(..., hold=HOLD_LEVEL)`, with params
  `held_preset_ik_answers` (128) and `max_preset_shape_deg` (20.0) and
  statuses `IK_FAIL` and `PRESET_SHAPE`; the node forwards the field and
  appends the planner's note (distance from the preset) to the result message.
- **`plan_to_pose(..., preferred_exact=True)`** (library): every goal-IK seed
  is `preferred` (one known to solve the pose), so all IK solutions converge
  to it; needs `preferred`, else `BAD_PREFERRED`. An exact plan also clears
  cuRobo 0.7.8's stale LBFGS `best_q`, so later plans are unaffected.

### Fixed

- **The docs no longer call `retract_config` the IK seed.** cuRobo seeds a
  plan's goal IK from the start; `retract_config` is where warm-up starts.
  The start-up warning about it now says so.
- **YAML merge lists keep obstacle dimensions stable across PyYAML versions.**
  Earlier mappings take precedence over later ones, and explicit keys in the
  obstacle still override merged defaults.
- **CUDA linear algebra works in the Jetson image**, so the graph planner can
  run there. The jp6/cu126 torch wheel was built against cuSOLVER 11.7.1.2 and
  JetPack ships 11.6.4.69, so every CUDA linalg op (svd, inv, eigh, ...) died at
  first use with an undefined symbol; plain planning never calls one. The image
  installs NVIDIA's cuSOLVER 11.7.1.2 Tegra package (the build fails if the
  symbol is still missing), and the planner no longer routes linalg to MAGMA,
  which the wheel does not have. On x86, whose wheels do have MAGMA, CUDA
  linalg (only the graph planner's) now uses torch's default backend.
- **A plan request no longer slows with the goals served before it** (#78).
  The three action servers kept every finished goal for rclpy's default
  `result_timeout` of 900 s, and each request cost more the more were kept:
  about 1 ms per 100 goals on a desktop, and on the Orin a blend check went
  from 34 ms to 219 ms after 60 fridge opens in 13 minutes. They now keep a
  finished goal for 10 s. A client that asks for the result when its goal is
  accepted (rclpy's and rclcpp's clients, `ros2 action send_goal`) sees no
  difference; one that asks more than 10 s after the plan ended gets no
  result.
- **`/reset` works on a profile whose boot world is `world_empty.yaml` with
  config layers.** It restored the boot world through `update_world`, which
  refuses a scene with no boxes of its own, so the reset failed with an ERROR
  and the pushed world stayed. It now installs the boot world directly.

## [2.0.2] — 2026-11-17

A patch release: the image's Cyclone DDS config no longer lists an
autodetermined network interface, matching rammp-base 2.1.0-jp6 and later
(rammp-org/RAMMP-docker#16). No message, signature or contract changes.

### Changed

- **`docker/cyclonedds.xml` names no interface.** It drops
  `<NetworkInterface autodetermine="true" .../>`, which is already Cyclone's
  default, so on its own nothing changes: the planner still picks the first
  non-loopback, multicast-capable NIC, with `AllowMulticast spdp` and
  `ParticipantIndex none` as before. What changes is layering. A deployment
  can now pin the robot's NIC by listing a one-element file after this one,
  `CYCLONEDDS_URI=file:///etc/cyclonedds/config.xml,file:///cfg/iface.xml`.
  With the autodetermine entry present, that either fails at node creation
  (naming the NIC autodetermine picks) or silently binds two NICs (naming
  another). rammp-org/rammp-deployments#160 layers flatbot's `eno1` this way.
  With `ROS_LOCALHOST_ONLY=1`, the planner now binds `lo` only, not `lo` plus a
  real NIC.

### Added (outside the public surface)

- `scripts/generate_layers.py` builds a chair from measured boxes (`boxes_in`,
  `carve: spheres`) (#63). Tooling only; not in the image.

## [2.0.1] — 2026-11-04

A patch release: the image runs the fleet's Cyclone DDS config (#60). No message,
signature or contract changes.

### Fixed

- **The image runs the fleet's Cyclone DDS config** (#60). It set
  `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` but no `CYCLONEDDS_URI`, so it ran
  Cyclone's built-in defaults. The difference that matters is `AllowMulticast`:
  the default multicasts user data onto the selected NIC, usually the arm's
  network, where rammp-org/RAMMP-docker#12 moved the fleet to `spdp` (discovery
  multicast, user data unicast) because camera traffic there starved the
  Kinova's 1 kHz cyclic channel. The image now carries RAMMP-docker's
  `docker/cyclonedds.xml` at `/etc/cyclonedds/config.xml` and sets
  `CYCLONEDDS_URI` to it. A deployment that sets its own `CYCLONEDDS_URI` still
  wins.

  Correction: this entry, #60 and the `v2.0.1` tag message said 2.0.0 was
  capped at 10 participants per host. It was not. Cyclone's built-in default is
  already `ParticipantIndex none`; the cap came from rammp-base's old config,
  which set `auto`. Measured on abra: the effective config of 2.0.0 reads
  `ParticipantIndex none` / `AllowMulticast default`, 2.0.1 reads `none` /
  `spdp`, and both start 12 participants in one host-network container.

## [2.0.0] — 2026-11-04

The planner now plans against the arm's own model, read at start-up from
`/arm/robot_description`, in `arm_mount`, so a tilted arm mount plans correctly
(rammp-deployments `docs/superpowers/specs/2026-10-15-tilted-arm-mount-design.md`,
#38). One image now serves every arm, base and site: the robot's planner config,
robot file, world and layers come from its directory in rammp-deployments,
mounted at `/config/robot`, and the image holds code plus one worked example
(#52, contract `docs/ROBOT_DATA.md`). Also in this release: obstacle layers, the
first of them the MEBot wheelchair, its seat and a person fitted to the body
(#19, #28, #46); `/rammp_curobo/blend`, one trajectory through several plans
without stopping between them (#48); `/reset`, back to the world loaded at boot
(#54); and planner fixes for accelerations, joint limits and continuous-joint
winding (#35, #45, #36).

MAJOR because what the planner expects and returns changed without a field
changing: joint names gain `arm_`, goals and plans move to `arm_mount`, a new
topic is required, the robot's data must be mounted and bare config names no
longer resolve, the joint limits tighten, and world files are checked strictly.
`PlanToPose`, `PlanToJoints` and `SetWorld` carry the same fields as in 1.1.0;
their comments now name the new joints and frame, and the planner's own robot
file decides both. `Blend.action` is new. The core Python API changes too (see
*Upgrading*).

### Upgrading from 1.1.0

1. **Move the pin together with kinova-gen3-ros2 2.0.0, on every robot, dojo
   included.** Each refuses the other's old version: the new kinova-gen3-ros2
   refuses every plan whose joints are not `arm_joint_1`…`arm_joint_7` and every
   pose plan not stamped `arm_mount`, and this planner exits without the new
   kinova-gen3-ros2's `arm_state_publisher`.

1. **Something must publish `/arm/robot_description`** (kinova-gen3-ros2's
   `arm_state_publisher`). With no model within `robot_description_timeout_s`
   (default 30 s) the planner logs a FATAL naming `arm_state_publisher` and
   exits 1. A slow first `arm_state_publisher` start can do this, and sheppy does
   not restart the planner: fix `arm_state_publisher`, then
   `sheppy restart planner`. When the mount changes, restart the planner too: it
   reads the model once.

1. **Clients send and read `arm_joint_1..7`, poses in `arm_mount`, the tool at
   `arm_tool_frame`** (were `joint_1..7`, `base_link`, `tool_frame`). On a level
   mount the numbers do not change. On a tilted mount they differ by the tilt,
   as intended.

1. **Mount the robot's directory and name its config by path, on every robot**
   (#52, #28). The planner config, robot file, kinematics reference, world and
   layers live in rammp-deployments `december_2026/config/robots/<robot>/curobo/`,
   bind-mounted read-only at `/config/robot`; nothing robot-specific is read from
   the image. Every planner profile passes
   `config:=/config/robot/curobo/planner.yaml` and, if the manifest declares a
   `world` parameter, sets it to `""` (a non-empty `world` replaces the one the
   config names, so a world left in place plans against the wrong room). Merge
   that manifest change first: rammp-deployments' `curobo_planner_nightly`
   alternative already does all three (volume, command, params), and the
   release alternative copies it when its pin moves. `docker/README.md` has the
   manifest. The file names are fixed in every robot's `curobo/`: `planner.yaml`
   (was `gen3_mebot.yaml`), `world.yaml` (was `world_mebot.yaml`), `robot.yaml`.

   - **`gen3_real.yaml` and `world_real_bench.yaml` are gone from the image.**
     They were dojo's bench; dojo's copy is rammp-deployments
     `config/robots/dojo/curobo/` (and `core/tests/data/dojo/`, this checkout's
     fixture). Anything launching `config:=gen3_real.yaml` or pushing
     `world_real_bench.yaml` by name must use `/config/robot/curobo/planner.yaml`.
   - **The image's CMD now passes `config:=/config/robot/curobo/planner.yaml`**
     (it used to pass none), so a container started without the robot directory
     exits 1 at once, naming that file. `docker run <image> example` runs the
     example robot instead (Gen3 + 2F-85, level mount, kitchen world, a shipped
     URDF, no `arm_state_publisher`), and says so in its start-up banner and an
     `(example robot)` marker on every plan result and `SetWorld` reply. A
     profile that gives its own `command` and leaves `config` out gets the
     example, not the bench.

1. **Write `example:<name>` for a file shipped in the image** (#52). A bare
   name no longer resolves to the packaged configs: write `example:gen3.yaml`,
   `robot: example:robot_gen3_2f85.yaml`, or give a path. This covers the
   planner config (`from_config`, the node's `config`), the robot, world and
   layer files it references, `update_world` / `SetWorld` pushes, and the layer
   generator's `keep_out.robot_config`. A bare name that matches an example
   fails and names the `example:` spelling.

1. **Robot files need a `model_check` block** beside `robot_cfg` (#52):
   `arm_base_link` (where the kinematics reference starts) and
   `kinematics_reference` (the JSON of the joints below it that the spheres
   were fitted on, resolved next to the robot file or via `example:`). A file
   without it is refused, naming each missing field. In exchange, a robot file
   for another arm is accepted: the URDF check runs against its own names.

1. **Expect new refusals.** The j2/j4/j6 limits tighten to the URDF's, and
   starts and joint goals within 0.1 rad of a limit are refused: both the Gen3's
   park pose (`arm_joint_4` ≈ -2.674) and Kinova's factory Retract
   (`arm_joint_4` -2.548) are now refused. World files must say
   `base_frame: arm_mount`, have an `obstacles` key and no unknown or repeated
   keys.

1. **Delete `execution:` from planner configs.** `speed_scale` /
   `max_speed_scale` were never read. A config that keeps the block still loads,
   with a warning.

1. **Core API callers** (#38, #52):

   - pass the model as `urdf_path=` (keyword) to `CuRoboPlanner(...)` /
     `from_config(...)`;
   - `prepare_urdf(xml)` is `prepare_urdf(xml, spec)`, with a `RobotSpec` from
     `robot_config.load_robot_spec`;
   - `load_scene(path, frame)` and `scene_from_obstacles(entries, base_frame)`
     take the frame (the robot file's root link) as a required argument;
   - `PLANNER_DEFAULTS` has no `joint_names`: the planned joints are the robot
     file's `cspace.joint_names`, which an optional `joint_names` in
     `planner.yaml` may reorder, nothing else;
   - `urdf_model.py`'s URDF and Gen3 constants (`ROOT_LINK`, `EE_LINK`,
     `ARM_JOINTS`, `GRIPPER_JOINTS`, `BASE_LINK`, `KINEMATICS_REFERENCE`) are
     gone;
   - construction-time refusals raise `RobotDataError` (a `ValueError`, from
     `rammp_curobo.contract`; `.problems` lists every problem in one pass) where
     a missing layer used to raise `FileNotFoundError`. Catch `ValueError`.

### Changed (breaking)

#### The arm's own model, in `arm_mount` (#38)

- **A required topic.** The node builds its robot model from the URDF
  `arm_state_publisher` latches on `/arm/robot_description` (RELIABLE +
  TRANSIENT_LOCAL), waiting `robot_description_timeout_s` (default 30 s); no
  model in time is a FATAL naming `arm_state_publisher` and exit 1. No URDF
  ships here any more. The model is read once: a later, different model is
  never used, and the node logs an ERROR each time one arrives ("a DIFFERENT
  model was published on /arm/robot_description; ... restart the planner").
  In `core`, `CuRoboPlanner(...)` / `from_config(...)` take the model as a
  file, `urdf_path=` (keyword); the baked config refuses to load without one.
- **Joint names** `joint_1..7` → `arm_joint_1..7`, on goals, in `gen3.yaml` and
  on every returned trajectory.
- **Frame.** Goals and plans are in `arm_mount`, the URDF's root (level with the
  chair), with the tool at `arm_tool_frame` (was `base_link` / `tool_frame`).
- **Joint limits** are the URDF's, the ones the driver enforces: j2/j4/j6
  ±2.41/±2.66/±2.23 → **±2.24/±2.57/±2.09** rad (continuous j1/3/5/7 parse as
  ±6.28). `limit_clamp_rad` stays 0.05, so a plan from the Gen3's park pose
  (`arm_joint_4` ≈ -2.674) is refused, naming `arm_joint_4`
  (kinova-gen3-ros2#49).
- **A drifted model is refused.** The collision spheres sit on the link frames
  of `arm_level.urdf`; `make bake` records every joint below `arm_base_link` in
  `configs/arm_kinematics.json`. A model whose joints differ from it (an origin
  by more than 1 mm or 0.1°, an axis by more than 0.1°, a parent, child, type or
  mimic, or a joint missing or extra) is a FATAL naming the joint, and exit 1.
  The mount (`arm_base_joint`) may vary. Limit differences are logged as a
  WARNING and the model's are used. An upstream description change that moves
  a link means a re-bake and a release.
- **The container's CMD** execs the planner node directly (PID 1) instead of
  `ros2 launch`, so the container's exit code is the node's: a missing model is
  a non-zero exit, and `docker stop` exits 0 promptly.

#### World files (#38)

- **Strict.** A world file with an unknown top-level key is refused, and so is
  one without an `obstacles` key (`obstacles: null` and a missing key are both
  refused; an empty list is `obstacles: []`). Both used to load. `obstacles`,
  `objects` and `targets` must each be a list.
- **`base_frame: arm_mount` is required.** Boxes are applied in the planning
  frame whatever the file says, so a world in any other frame is refused, naming
  the file and the value, including one with no `base_frame`, which used to
  default to `base_link`. The packaged worlds already say `arm_mount`. In
  `core`, `update_world` refuses a `Scene` in another frame. (#52 then makes the
  planning frame the robot file's root link, `arm_mount` on RAMMP's robots, and
  `load_scene`'s frame a required argument.)

#### Robot data lives outside the image (#52)

- **One image for every arm, base and site.** Per-robot data comes from
  `/config/robot`; the image holds code plus one worked example, addressed as
  `example:<name>`. The contract is `docs/ROBOT_DATA.md`. What a deployment
  and a caller change is in *Upgrading* (items 4–6 and the core API list).
- **The planner config loads before the model wait**, so a missing
  `/config/robot/curobo/planner.yaml` exits 1 at once instead of waiting out a
  late bind-mount.
- **`make layers DATA=<inputs>` without `OUTDIR=` is refused**: it would
  overwrite this checkout's fixtures. The generator takes its robot file from
  next to its input.
- **The image no longer contains `core/tests`, `scripts`, `sim` or `docs`.**
  `COPY` takes code and the examples only, and `make image-contents` asserts
  it. `make verify` mounts the checkout's tests and runs them against the
  image's package.

#### Joint-limit margin (#45)

- **Starts and joint goals near a limit are refused.** One within
  `joint_limit_margin_rad` (new, default 0.1 rad) of a URDF position limit fails
  as `START_IN_LIMIT_MARGIN` / `GOAL_IN_LIMIT_MARGIN`, naming the joint, where it
  used to plan. Kinova's factory Retract (`arm_joint_4` -2.548) is one. The
  0.05 rad clamp now matters only with the margin set to 0. A pose goal
  reachable only near a limit now fails as `IK_FAIL`.

#### The MEBot chair (#28)

- **The chair ships with the robot, not in the image.** `planner.yaml`,
  `world.yaml` and the three `layer_mebot_*.yaml` describe ONE chair's geometry
  and where the arm sits on it, so they are per-robot data in rammp-deployments
  `december_2026/config/robots/<robot>/curobo/`, bind-mounted read-only at
  `/config/robot` (#19). Re-measuring the chair, and the Gen1.2 → Gen1.5 repin,
  are now a commit there rather than a release here. There is deliberately NO
  packaged fallback: Docker makes `/config/robot` an empty directory when a
  container starts before `set_robot.py` has run, and a fallback would plan the
  chair against stale geometry in the image with no warning. `core` needed no
  change: `resolve_config` already took absolute paths, and a layer resolves
  next to the config that lists it. `core/tests/data/mebot/` is this checkout's
  fixture copy, so verifying the chair needs no deployment checkout.
- **Fixed file names.** `gen3_mebot.yaml` is `planner.yaml` and
  `world_mebot.yaml` is `world.yaml`, the same in every robot's `curobo/`
  directory.
- **The chair's arm is on its left, tilted 30° on its mount.** The layers were
  generated for the RAMMS model's arm, level on the chair's right rail; flatbot's
  is on the left, with the joystick on the right, and leans 30° forward on the
  `new_adapter_plate_v3` (its `mount.yaml`). The mount's y is mirrored (and
  moved out to 0.36 m by #46, below), and the generator takes the tilt as
  `mount.arm_base_joint.rpy_deg`: it places the arm's fixed spheres, which the
  person is carved around and the platform's merges clear, while the boxes stay
  square to the chair in `arm_mount`. Neither layer models the joystick. The
  tests' chair planners and the sim's arm use the tilted model
  (`arm_tilt30.urdf`).

#### The seat, a person fitted to the body, the arm outside the seat (#46)

The person layer was far larger than a person (0.873 m³, 11–20× the ANSUR
stand-ins, reaching past the arm's base): on flatbot the arm's own rest pose
started 141 mm inside it, and nothing planned.

- **The person is fitted to the body:** hips up to the lowest elbow, a torso as
  wide as the shoulders (the upper arms) up to the chin, a head, thighs and
  lower legs at hip width, and forearms at elbow height out to the fingertips:
  hip-wide on the arm's side (no armrest there, so that forearm rests on the
  thigh, `person.arm_side`) and shoulder-wide on the armrest's. The margin is
  2 cm (was 5 cm), and the back sits at the backrest face (0.2733, a best
  guess), so the person no longer includes the backrest. Each face still takes
  the size that puts it furthest out over the 5th-percentile woman to the
  95th-percentile man; four take the small end (new `*_low` inputs: the highest
  and lowest chin, the thinnest thighs, the lowest elbow). 8 boxes, 0.399 m³.
- **A new `seat` layer** (5 boxes, not excludable): the seat's base, backrest
  and joystick-side armrest, from the bounding boxes of the RAMMS seat asset's
  collision hulls, mirrored with the mount (best guesses). It is carved 35 mm
  clear of the arm's fixed spheres (`seat.keep_out_margin_m`): any closer than
  the planner's `collision_activation_distance`, and cuRobo returned
  `DT_EXCEPTION` on nearly every plan.
- **The arm's base is 0.36 m from the seat centreline** (was the RAMMS chain's
  0.265, inside the seat's footprint and beside a large occupant's thigh): a
  best guess, just outside the seat base. The Gen3's forward home pose is now a
  valid state, straight ahead and swung out; swung toward the occupant it meets
  their legs.
- **The chair's start-up world is 30 boxes.** Of random configurations, 41.4 %
  clear the chair with the person (was 2.3 %), and 53.8 % of those have the tool
  high and in front (was 1.3 %). The bench retract is now a valid start; on
  flatbot the arm's measured rest pose is 25 mm into the torso and 5 mm into the
  backrest (was 141 mm), within the mount's unmeasured fore-aft and height.
- Every padded person box still holds the sim's stand-ins (G1) and every
  occupant of the range (`test_layergen`). The sim gives the seat solid
  geometry. S1 covers the platform and the seat together; the control planner's
  chair world includes the seat; find_pairs' near-miss filter ignores the arm's
  fixed spheres. S5 plans from `person_start`, a seeded state inside the
  person, in place of the bench retract.

### Added

- **`/reset`** (`std_msgs/Empty`, the ROS-wide convention; core
  `CuRoboPlanner.reset()`, #54): back to the world loaded at boot. A world
  pushed through `set_world` is dropped; the start-up scene's own layers (the
  floor) come back, and so does a layer an `ignore=` push left out; the config
  layers stay as loaded. Nothing is re-read from disk, so an edit to a world or
  layer file since boot does not leak in, and an empty start-up world
  (`world_empty.yaml`) is restored too. It reseeds cuRobo, so one request
  usually plans the same trajectory again (not bit for bit: ~1e-3 rad). The
  topic is global, so any node that publishes it drops your pushed world: push
  it again after a reset. A reset waits for an in-flight plan.
- **The example robot** (#52): `docker run <image> example`, or a node with no
  `config`, plans the shipped Gen3 + 2F-85 standalone, and says so (see
  *Upgrading*). `docs/ROBOT_DATA.md` is the robot-data contract.
- **`/rammp_curobo/blend`** (`Blend.action`; core `CuRoboPlanner.blend_legs`,
  `blend.py`, #48): one trajectory from plans this planner returned (pose legs
  with their own hold, joint legs), each at its own speed scale, passing the goals
  between still moving. Consecutive legs overlap in time; each overlap keeps the
  joint velocity and acceleration limits, the held legs' holds (each against its
  own goal's `hold_orientation`), the tool's closest pass within the junction's
  `blend_radius` of its goal and every state within it of the planned path, and
  is collision-checked state by state. Legs not on the planner's dt are
  resampled onto it (cubic Hermite). On abra, in position mode at full speed,
  blending cut motion time by 21–43 %. kinova-gen3-ros2's `GoToEEPoses` /
  `GoToJointConfigs` are built on it.
- **Every plan states its frame** (#38): `trajectory.header.frame_id` is
  `arm_mount` on pose and joint plans alike (core `Trajectory.frame_id`); a
  failed plan's trajectory is empty, with an empty frame.
- **`world_empty.yaml`** (#38): plan against the arm alone (flatbot). Accepted at
  construction only (the node's `world` parameter is applied before the planner
  is built); `update_world` / `set_world` still refuse an empty world. The
  start-up log reports `Collision world: N boxes (<file>)`.
- **Obstacle layers** (#28): named groups of boxes, each in a file of its own.
  - The planner config's new `layers:` key lists layers composed into every
    world, `set_world` pushes included; a world file's new `layers:` key lists
    layers that belong to that scene and are replaced with it. Layer boxes are
    named `<layer>/<box>`, are in `arm_mount` and are padded like every other
    box. `Scene(layers=)` carries a scene's layers.
  - `ignore={"person"}` on `update_world` leaves an `excludable: true` layer out
    of that one world (Python only); ignoring a layer that is not excludable is
    refused.
  - A layer box that reaches into the arm's joint-independent spheres is
    refused: every start state would be in collision.
  - A layer states the `world_padding` it was generated for
    (`meta.padding_assumed_m`), and a world composed with LESS than that is
    refused, naming the layer, its file and the shortfall. The boxes still
    circumscribe the chair; what depends on padding is the person layer's
    carve-out around the arm's base column and where platform boxes were merged.
    More padding is allowed. A layer that states no padding (built in code, or
    hand-written) composes at any padding. This is the only part of `meta`
    anything reads.
  - The MEBot layers, shipped with the robot (see above): `platform` (16 boxes)
    and `floor` (1 box, its top at the URDF's lowest point) from the drive base's
    URDF in rammp-org/Demo-Software, pinned by commit and sha256; `seat`
    (5 boxes) and `person` (8 boxes, excludable, fitted to the body from the
    ANSUR II sizes in `scripts/mebot_layers.yaml`: any occupant from the
    5th-percentile woman to the 95th-percentile man, plus 0.02 m) (#46).
  - `scripts/generate_layers.py`, its inputs `scripts/mebot_layers.yaml`, and
    `make layers`; `--outdir` / `make layers OUTDIR=<dir>` writes a robot's copy
    from the same pinned inputs. CI regenerates the committed layers on amd64 and
    arm64 and fails on any difference (the generator is deterministic; only the
    in-repo copy is diff-asserted here).
  - A consumer on `gen3.yaml` or dojo's config, which list no layers, gets the
    collision worlds it got before, box for box, except where *Fixed* says
    otherwise.
- **Which box:** a failed plan's error and `check_state_valid` name the world
  boxes the start or goal reach into, with depths, and a failed plan's error ends
  with the world's summary. New `CuRoboPlanner.world_boxes` and
  `CuRoboPlanner.world_summary()`.
- `joint_limits()` reports `acceleration` too (#35).
- The ROS 2 sim stack `sim/mebot_sim`: a MuJoCo Gen3 serving the arm driver's
  names beside the exact MEBot and a seated body, two planner nodes, and a
  paired suite; `make sim` and `make sim-test` (Jetson).
- `RAMMP_CUROBO_GPU=1` makes a GPU test that would skip fail the core suite
  instead, so it cannot pass on its offline tests alone; `make verify` sets it.

### Changed

- With config layers, cuRobo warms up in the scene's own world and the layers
  load after: warm-up plans from the retract, which on a chair can be inside a
  layer. The planner warns at start-up when the retract is not a valid
  state in its world.
- The `SetWorld` success message is `world set to <world> (<summary>)`, and the
  node logs the summary at start-up and in its ready line.
- A failed plan's error is cuRobo's reason followed by the boxes and the summary
  above. `_finish` keeps its v1.0.0 signature, so a subclass that overrides it
  keeps working: the boxes and the summary are added after it returns.
- `make_world_config`'s default `cache_obb` is 60, the planner's (was 40).
- `make bake` runs inside the image.
- The core depends on `scipy` (already in the Jetson image via cuRobo).

### Removed

- `execution.speed_scale` / `execution.max_speed_scale` from `gen3.yaml` and the
  config defaults, and `CuRoboPlanner.execution` (#22, #34). Nothing ever read
  them, so the "quarter speed" bring-up default they declared was never applied:
  the arm ran every plan at full speed. Speed scaling is the executor's job
  (`kinova-gen3-ros2#37`). A config that still carries an `execution:` block
  loads as before, with a warning that the block is ignored. Library-side
  retiming (`Trajectory.scaled()`, `retime.py`) is unchanged. Dropping the
  exported attribute would be MAJOR on its own; it is waived for this one
  attribute only, because no consumer references it.

### Unchanged on purpose

- **The collision spheres** are moved onto the upstream links through FK of both
  models, not re-tuned: same count and radii, every sphere and `arm_tool_frame`
  within 1 mm (and 0.1°) of NVIDIA's model, which stays the sphere source.
- **The gripper** is still locked open, now by its actuated joint only
  (`arm_robotiq_85_left_knuckle_joint`); cuRobo holds the five mimics with it.
  The URDF gives the mimic joints no limits, so they are filled in for cuRobo
  from the joint each follows (kinova-gen3-ros2#48 may add them upstream).
- **The retract seed**, `[0.0, 0.262, 3.142, -2.269, 0.0, 0.960, 1.571]`.
- **`HOLD_LEVEL`'s maths.** Its documented limitation is now the real one: it
  holds level relative to `arm_mount`, which is level with the chair, not with
  gravity. On a ramp it is off by the ramp angle.

### Fixed

#### Trajectories

- **Planned accelerations reach the message** (#15, #35). `trajectory_to_msg`
  copies them into each `JointTrajectoryPoint`; they were computed and then
  dropped. A consumer that picks its interpolation order from what the points
  carry (`joint_trajectory_controller`, the kinova driver) moves from cubic to
  quintic on our plans with no change on its side.
- **Positions, velocities and accelerations agree** (#15, #35). cuRobo's
  `LINEAR_CUDA` resample lerps each one independently between its optimized
  knots, so on any plan optimized coarser than `interpolation_dt` the positions
  kinked at every knot while the accelerations claimed a smooth ramp (measured
  95–368 % apart). The planner now samples all three from one quintic spline
  through the same knots, landing on the goal at rest, before validation and the
  constraint re-check, so both see exactly what ships. On the Jetson over 22
  plans: a consumer's quintic peak jerk drops from a median 7397 to 227 rad/s³,
  its peak acceleration from 4.1× to 1.02× the planned one, at 1.6 ms per plan;
  positions move by at most 6.1 mrad. If the knots do not reproduce cuRobo's
  resample, the plan ships as cuRobo returned it but without accelerations, so a
  consumer stays on cubic.
- **Shipped accelerations are validated** against the robot's acceleration
  limit, with the same 1 % slack as velocities.
- **Plans no longer reach a joint limit** (#45). cuRobo's IK put pose goals ON a
  limit (`arm_joint_4` = 2.57 for a `GoToEEPose` on the real arm on 2026-10-19);
  the quintic resample passed it by up to 0.7 mrad and the constraint re-check
  rejected the plan ("constraint re-check flagged N/M states infeasible").
  cuRobo now plans inside `joint_limit_margin_rad` of every URDF limit, and when
  the spline still leaves the narrowed limits the planner ships cuRobo's own
  plan, without accelerations, after the same re-check and validation. On a
  Jetson Orin, 159 plans per model to that day's two goals: 34 rejects on the 30°
  model and 2 on the level model before, none after, and every plan kept at
  least 0.1 rad from every limit (before: down to 0.1 mrad).
- **No full revolution on a continuous joint** (#14, #36). `plan_to_pose` could
  take joint 1/3/5/7 the long way round when IK landed it on a 2π branch away
  from the start: a full revolution for a goal at the arm's current pose with
  `arm_joint_3` parked at -π. A plan that ends off the start's branch is now
  replanned in joint space to its final configuration moved onto that branch,
  the correction `plan_to_joints` already applied. If that replan fails the
  original plan is returned with a warning in `PlanResult.error`, which the node
  appends to the result `message`. Plans with a hold or via point are not
  replanned (a joint-space replan would drop them) but are logged as a warning.
- A slowed plan's `time_from_start` never carries `nanosec` 1e9.

#### Worlds and configs

- `update_world(world, ignore="mug")` leaves out the prop `mug`: a bare string is
  one name. 1.0.0 read it as the set of its letters, so it kept `mug` and left
  out any prop named `m`, `u` or `g`.
- Two boxes of one name are refused, naming both, instead of collapsing into one.
- A box with a non-finite position or rpy, a negative or non-finite dim, or a
  dim of 0 that no padding grows (a `no_pad_names` box, or any box at
  `world_padding: 0`) is refused: cuRobo loaded it as a box that never collides.
  A padded 0 is a slab, as in 1.0.0. A `world_padding` below 0 or not finite is
  refused too.
- A key written twice in a planner config or a world file is refused, naming the
  file, the key and its line, instead of the last one silently winning (a second
  `layers:` would have dropped the first's layers). A top-level `layer:` or a
  `layers:` under `planner:` is refused too: either would have left the chair
  out.
- A malformed world entry is a `ValueError` naming the file and the entry
  (`obstacles[3] (table): missing 'dims'`), not a bare `KeyError`.
- World files, planner configs and the robot config are read as UTF-8 whatever
  the locale.
- The world guards (empty world, cache overflow and the above) run before cuRobo
  is imported, so they hold without it.
- A failed plan whose world summary cannot be made is still reported, with
  `[world summary unavailable: ...]` in its error.

#### Sim

- The sim arm watches the ROS graph for 5 s, not one look after 1 s, before it
  decides no driver already serves its names (an action server, by its status
  publisher: a client lists the action's name too). `make sim` and
  `make sim-test` export `ROS_LOCALHOST_ONLY=1`, but leave it to a
  `CYCLONEDDS_URI` when one is set.

## [1.1.0] — 2026-10-02

### Added

- Plan while holding the tool's orientation (carry an object without tipping
  it, #16) and approach a goal through one blended via point the arm does not
  stop at (#17). New core types `PoseConstraint` and `ViaPoint`; `PlanToPose`
  gains `hold` (`HOLD_NONE`, `HOLD_LEVEL` or `HOLD_FIXED`, constants on the
  goal) and `approach_via` (new message `ApproachVia`). Both are appended at
  the end and default to off, so a client that sets neither plans exactly as
  before.
- A held plan is checked, not trusted: refused before planning
  (`CONSTRAINT_UNSATISFIABLE`) if the start disagrees with the goal on the
  held components, and after planning (`CONSTRAINT_VIOLATED`) if any waypoint
  breaks the hold or the plan does not end at the goal's full orientation —
  yaw included, since `HOLD_LEVEL` frees yaw only in transit. One tolerance,
  `constraint_tolerance_deg` (default 2 deg), for all three.
- A hold and a via point together are refused (`BAD_CONSTRAINT`): cuRobo's
  approach metric applies no per-step pose cost before `at_fraction`, so the
  hold would silently lapse for most of the path.
- Verified on the Jetson against real cuRobo (`ghcr.io/rammp-org/rammp-curobo:1.0.0`):
  on a goal the unconstrained plan reaches with ~20 deg of tilt, `HOLD_LEVEL`
  stays under 2 deg at every waypoint and ends on the goal's 1.2 rad of yaw.

### Fixed

- A plan that raised inside cuRobo left its hold installed, silently
  constraining the next, unconstrained plan (cuRobo resets the metric only on
  a normal return). The planner now resets it on the exception path.

## [1.0.0] — 2026-09-08

First tagged release, and the first published container. The planner has been in
bench use for weeks; this release does not add planning behaviour, it declares
the interface stable and gives `kinova_arm_ros2` something to pin other than a
moving branch.

### The promise

The public surface — the `rammp_curobo_interfaces` action and service
definitions, the `rammp_curobo` core API, and the container's ROS surface — is
now covered by semantic versioning. See
[Versioning](CONTRIBUTING.md#versioning), including the rule that in ROS 2
**adding a field to an existing message is a MAJOR change**, not an additive one.

### Added

- Container publishing. A `v*` tag builds and pushes
  `ghcr.io/rammp-org/rammp-curobo` (semver tags plus `latest`), so consumers pull
  a tag instead of building the ~1 h JetPack image themselves.
- CI. Three workflows split by cost: pre-commit over all files, core tests plus
  colcon on amd64 **and** arm64 on every PR, and the JetPack container build on
  the promotion PR into `main`, on merges, and on tags. A failed build on a merge
  or tag files one deduplicated `ci-failure` issue and closes it on recovery.
- The `main`/`dev`/`feature` branching model, with both branches protected and
  the gates above required.
- `CONTRIBUTING.md`, this changelog, a `Makefile`, and the sibling repos' hook
  set — hadolint over the Dockerfile, actionlint over the workflows, shellcheck
  over `entrypoint.sh`, plus Ruff, mdformat and general hygiene.

### Changed

- Version is `1.0.0` across `core/pyproject.toml`, `core/rammp_curobo/__init__.py`,
  both `package.xml` files, and `rammp_curobo_ros/setup.py`.

### The state this release declares stable

Carried in from earlier work, unchanged here and listed because a 1.0.0 is a
claim about all of it:

- **This repo never touches the arm** (issue #6). No executor, no `/joint_states`
  subscription, no controller client, no `execute` parameter. `start_joints` is
  required on both plan actions — the caller owns the robot and its state. That
  is the safety model: one execution authority, not two with different rules.
- Plan-only ROS surface: `/rammp_curobo/plan_to_pose`,
  `/rammp_curobo/plan_to_joints`, `/rammp_curobo/set_world`.
- cuRobo pinned to **v0.7.8** by tag *and* commit hash; torch 2.10.0 /
  torchvision 0.25.0 from the jp6/cu126 index; warp 1.5.1; numpy 1.26.4.
- Cyclone DDS, matching the rest of the fleet.

### Known limits

- The container is **arm64/JetPack only** — `nvcr.io/nvidia/l4t-jetpack` has no
  x86 variant. An x86-64 CUDA image is issue #8.
- CI's container job is a **build-and-link gate, not a functional one**: hosted
  runners have no GPU, so `core/tests/test_smoke.py` skips there and the CUDA
  kernel JIT never runs. The functional gate is the Jetson, via `.hil.yml`.

[1.0.0]: https://github.com/rammp-org/RAMMP-CuRobo/releases/tag/v1.0.0
[1.1.0]: https://github.com/rammp-org/RAMMP-CuRobo/compare/v1.0.0...v1.1.0
[2.0.0]: https://github.com/rammp-org/RAMMP-CuRobo/compare/v1.1.0...v2.0.0
[2.0.1]: https://github.com/rammp-org/RAMMP-CuRobo/compare/v2.0.0...v2.0.1
[2.0.2]: https://github.com/rammp-org/RAMMP-CuRobo/compare/v2.0.1...v2.0.2
[2.1.0]: https://github.com/rammp-org/RAMMP-CuRobo/compare/v2.0.2...v2.1.0
[2.2.0]: https://github.com/rammp-org/RAMMP-CuRobo/compare/v2.1.0...v2.2.0
[unreleased]: https://github.com/rammp-org/RAMMP-CuRobo/compare/v2.2.0...HEAD
