"""Exercise successful and rejected goals on the released scene geometry."""

import itertools

import mujoco
import numpy as np
import pytest

from eval.sync_eval_mujoco.dataset import profiles, task_directory
from eval.sync_eval_mujoco.paths import DEFAULT_EVAL_ROOT
from eval.sync_eval_mujoco.task_ids import normalize_task, task_source
from eval.sync_eval_mujoco_gr00t.task_goals import (
    checker_for,
    PLACEMENT_REVISION,
    PERSISTENT_SUCCESS,
    SUPPORTED,
    PICKUP_STAND,
    CROSSING,
    LONG_HORIZON,
    BottleOutOfDrawer,
)
from eval.sync_eval_mujoco.tasks._primitives import (
    AirborneThrow,
    AnyOf,
    AtStart,
    Joint,
    Lift,
    NotYet,
    Pedal,
    Placement,
    Pushed,
    Removed,
)


LOCAL_TASKS = {task_source(name)[1] for name in profiles() if task_source(name)[0] == "sonic_1_1"}


def load_model(task):
    directory = task_directory(DEFAULT_EVAL_ROOT, normalize_task(task))
    return mujoco.MjModel.from_xml_path(str(directory / "scene_00/scene_43dof.xml"))


def free_q(model, body):
    while body:
        for j in range(
            model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body]
        ):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                return int(model.jnt_qposadr[j])
        body = int(model.body_parentid[body])
    raise AssertionError("Object has no free-joint ancestor")


def inject(model, data, a, b):
    c = mujoco.MjContact()
    c.geom1, c.geom2, c.dist, c.dim, c.efc_address = a, b, -0.0005, 3, 0
    c.frame[:] = np.eye(3).ravel()
    assert mujoco.mj_addContact(model, data, c) == 0


def relocate(model, data, shape, delta):
    q = free_q(model, shape.body)
    data.qpos[q : q + 3] += delta
    mujoco.mj_forward(model, data)


def place_goal(model, data, p):
    q = free_q(model, p.object.body)
    original = data.qpos[q + 3 : q + 7].copy()
    start_rotation = np.empty(9)
    mujoco.mju_quat2Mat(start_rotation, original)
    _, frame = p.region.frame(data)
    # Try proper axis permutations. This also covers the sideways green box
    # in task57 and tall bottles that must lie down to fit a drawer.
    rotations = [np.eye(3)]
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            r = np.eye(3)[:, permutation] * signs
            if np.linalg.det(r) > 0.5:
                rotations.append(r)
    candidates = [frame @ r @ start_rotation.reshape(3, 3) for r in rotations]
    candidates += [frame @ r for r in rotations]
    for candidate in candidates:
        mujoco.mju_mat2Quat(data.qpos[q + 3 : q + 7], candidate.ravel())
        mujoco.mj_forward(model, data)
        points = p.region.local(data, p.shape)
        low, high = points.min(0), points.max(0)
        delta = np.r_[
            p.region.center - (low[:2] + high[:2]) / 2,
            p.region.height - 0.0005 - low[2],
        ]
        data.qpos[q : q + 3] += frame @ delta
        mujoco.mj_forward(model, data)
        if p.evaluate(data, 0)[0]:
            return
        # Imported support meshes can be bevelled/sloped. Find actual contact
        # within the board's vertical extent, with no deep penetration.
        for _ in range(int((p.region.height - p.region.bottom_lower) / 0.001) + 2):
            data.qpos[q : q + 3] -= frame[:, 2] * 0.001
            mujoco.mj_forward(model, data)
            if p.evaluate(data, 0)[0]:
                return
    raise AssertionError(p.evaluate(data, 0))


def satisfy(model, data, predicate, elapsed=1.0):
    if isinstance(predicate, Placement):
        place_goal(model, data, predicate)
    elif isinstance(predicate, AnyOf):
        errors = []
        for option in predicate.predicates:
            saved = data.qpos.copy()
            try:
                satisfy(model, data, option, elapsed)
                return
            except AssertionError as error:
                errors.append(str(error))
                data.qpos[:] = saved
                mujoco.mj_forward(model, data)
        raise AssertionError(errors)
    elif isinstance(predicate, Joint):
        data.qpos[predicate.q] = (
            0 if predicate.closed else predicate.direction * predicate.threshold * 1.1
        )
        mujoco.mj_forward(model, data)
        if predicate.hand:
            inject(
                model,
                data,
                next(iter(predicate.geoms)),
                next(iter(predicate.ctx.hands)),
            )
    elif isinstance(predicate, NotYet):
        if not predicate.evaluate(data, elapsed)[0]:
            target = predicate.predicate
            if isinstance(target, Joint):
                data.qpos[target.q] = (
                    target.direction * target.threshold * 2 if target.closed else 0.0
                )
                mujoco.mj_forward(model, data)
            else:
                assert isinstance(target, (Placement, AnyOf))
                p = target.predicates[0] if isinstance(target, AnyOf) else target
                relocate(model, data, p.object, np.array([-2.0, 0.0, 1.0]))
        assert predicate.evaluate(data, elapsed)[0]
    elif isinstance(predicate, Lift):
        delta = np.array(
            [
                0.0,
                0.0,
                predicate.start_bottom
                + 0.15
                - predicate.object.world(data)[:, 2].min(),
            ]
        )
        relocate(model, data, predicate.object, delta)
        # Carry the already inserted payload along with its container.
        moved = set()
        for g in predicate.allowed:
            q = free_q(model, int(model.geom_bodyid[g]))
            if q not in moved:
                data.qpos[q : q + 3] += delta
                moved.add(q)
        mujoco.mj_forward(model, data)
        inject(
            model,
            data,
            next(iter(predicate.object.geoms)),
            next(iter(predicate.ctx.hands)),
        )
    elif isinstance(predicate, Pedal):
        data.qpos[predicate.pedal], data.qpos[predicate.lid] = -0.05, 0.6
        mujoco.mj_forward(model, data)
        inject(model, data, next(iter(predicate.geoms)), next(iter(predicate.ctx.feet)))
        predicate.evaluate(data, elapsed)
    elif isinstance(predicate, AtStart):
        assert predicate.evaluate(data, elapsed)[0]
    elif isinstance(predicate, Removed):
        relocate(model, data, predicate.object, np.array([-2.0, 0.0, 0.5]))
        inject(
            model,
            data,
            next(iter(predicate.object.geoms)),
            next(iter(predicate.ctx.hands)),
        )
    elif isinstance(predicate, Pushed):
        relocate(model, data, predicate.object, np.array([0.2, 0.0, 0.0]))
        inject(
            model,
            data,
            next(iter(predicate.object.geoms)),
            next(iter(predicate.ctx.hands)),
        )
        predicate.evaluate(data, elapsed)
    elif isinstance(predicate, AirborneThrow):
        inject(
            model,
            data,
            next(iter(predicate.object.geoms)),
            next(iter(predicate.ctx.hands)),
        )
        predicate.evaluate(data, elapsed - 0.2)
        relocate(model, data, predicate.object, np.array([-1.0, 0.0, 1.0]))
        predicate.evaluate(data, elapsed - 0.1)
        relocate(model, data, predicate.object, np.array([0.15, 0.0, 0.0]))
        predicate.evaluate(data, elapsed)
        assert predicate.thrown
    else:
        raise AssertionError(type(predicate))


@pytest.mark.parametrize("task", sorted(LOCAL_TASKS & (SUPPORTED - PICKUP_STAND - CROSSING - LONG_HORIZON - {51, 98})))
def test_every_manipulation_goal_can_be_completed_on_its_actual_asset(task):
    model = load_model(task)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    checker = checker_for(task)(model)
    assert not checker.evaluate(data, 0.0)["success"]
    assert not checker.evaluate(data, 2.0)["success"]
    # Isolate task mechanics from robot IK with explicit contact fixtures.
    q = free_q(model, model.body("pelvis").id)
    data.qpos[q : q + 2] = [-5.0, -5.0]
    mujoco.mj_forward(model, data)
    elapsed = 3.0
    for predicate in reversed(checker.final):
        satisfy(model, data, predicate, elapsed)
    for predicate in checker.final:
        if isinstance(predicate, Lift):
            inject(
                model,
                data,
                next(iter(predicate.object.geoms)),
                next(iter(checker.ctx.hands)),
            )
    if task in PERSISTENT_SUCCESS:
        for tick in range(9):
            assert not checker.evaluate(data, elapsed + tick * .02)["success"]
        elapsed += 9 * .02
    result = checker.evaluate(data, elapsed)
    assert result["success"], result
    assert result["success_frame_seconds"] == elapsed


@pytest.mark.parametrize("task", sorted(PERSISTENT_SUCCESS))
def test_placement_can_leave_and_recover_for_both_policies(task):
    from eval.sync_eval_mujoco_gr00t.scoring import checker_for as groot_checker, validate_progress
    from eval.sync_eval_mujoco_wbwam.progress import checker_for as wbwam_checker, scoring_revision

    model, data, checker = scene(task)
    gr = groot_checker(task)(model)
    wb = wbwam_checker("sonic_1_1", task)(model)
    assert gr.persistent_success and wb.persistent_success
    assert scoring_revision(task) == PLACEMENT_REVISION

    def check(tick, success, hits):
        elapsed = tick * .02
        g, w = gr.evaluate(data, elapsed), wb.evaluate(data, elapsed)
        assert validate_progress(g) == w["completed_atomic_steps"]
        assert g["normalized_score"] == w["score"]
        assert (w["score"] == 1.) is success
        for result in (g, w):
            assert result["success"] is success and not result["failure"]
            assert not result["success_latched"]
            assert result["placement_matches"] == hits
            assert result["scoring_revision"] == PLACEMENT_REVISION
        return g

    check(0, False, 0)
    placement = checker.final[0]
    satisfy(model, data, placement)
    for tick in range(1, 10):
        check(tick, False, tick)
    first = check(10, True, 10)
    assert first["step_results"][-1]["elapsed"] == first["success_frame_seconds"] == .2

    # The last frame is mandatory, even with ten matches still in the window.
    relocate(model, data, placement.object, [0., 0., 5.])
    assert not check(11, False, 10)["on_target"]
    relocate(model, data, placement.object, [0., 0., -5.])
    check(12, True, 11)

    # After a long adjustment, old matches have expired and a new window can qualify.
    relocate(model, data, placement.object, [0., 0., 5.])
    check(13, False, 11)
    check(500, False, 0)
    relocate(model, data, placement.object, [0., 0., -5.])
    for tick in range(1, 11):
        check(500 + tick, tick == 10, tick)


@pytest.mark.parametrize("task", [15, 16, 18, 40, 60])
def test_placement_window_counts_distinct_ticks_and_tolerates_adjustments(task):
    model, data, checker = scene(task)
    placement = checker.final[0]
    satisfy(model, data, placement)
    q = free_q(model, placement.object.body)
    z = data.qpos[q + 2]

    def check(tick, lifted):
        data.qpos[q + 2] = z + (.031 if lifted else 0.)
        mujoco.mj_forward(model, data)
        inject(model, data, next(iter(placement.object.geoms)), next(iter(checker.ctx.hands)))
        result = checker.evaluate(data, tick * .02)
        assert result["on_target"] is (not lifted)
        assert not result["failure"]
        return result

    # Neither the initial pose nor a duplicate query adds an extra frame.
    assert check(0, False)["placement_matches"] == 0
    for _ in range(12):
        assert check(1, False)["placement_matches"] == 1
    # Five non-consecutive misses are allowed, even when the robot is touching the object.
    for tick in range(2, 16):
        result = check(tick, tick in (2, 4, 6, 8, 10))
        assert result["success"] is (tick == 15)
    assert result["placement_matches"] == 10
    assert check(16, True)["placement_matches"] == 9  # Tick 1 is now outside the window.
    assert check(17, False)["success"]
    assert not check(50, False)["success"]  # A lone match at the deadline is insufficient.


@pytest.mark.parametrize(("task", "total"), [(13, 2), (38, 3), (44, 2), (70, 2), (71, 3), (75, 2)])
def test_long_horizon_scores_observed_prompt_subtasks_for_both_models(task, total):
    from eval.sync_eval_mujoco_gr00t.scoring import checker_for as groot_checker, validate_progress
    from eval.sync_eval_mujoco_wbwam.progress import checker_for as wbwam_checker

    model = load_model(task)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gr, wb = groot_checker(task)(model), wbwam_checker("sonic_1_1", task)(model)

    def check(elapsed, count):
        g, w = gr.evaluate(data, elapsed), wb.evaluate(data, elapsed)
        assert validate_progress(g) == w["completed_atomic_steps"] == count
        assert g["normalized_score"] == w["score"] == count / total
        assert g["success"] == w["success"] == (count == total)

    check(0., 0)
    if task in (70, 71):
        # Open the door/drawer so closing it can be observed later.
        joint = gr.subtasks[-1][1][0]
        data.qpos[joint.q] = joint.direction * joint.threshold * 2
        mujoco.mj_forward(model, data)
        check(.1, 0)
    for i, (_, predicates) in enumerate(gr.subtasks, 1):
        for p in predicates:
            if isinstance(p, BottleOutOfDrawer):
                relocate(model, data, p.bottle, np.array([0., 0., .4]))
            else:
                satisfy(model, data, p)
        check(float(i), i)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    check(10., total)


def test_long_horizon_does_not_infer_drawer_opening_from_can_placement():
    model, data, checker = scene(75)
    satisfy(model, data, checker.final[0])
    assert checker.evaluate(data, .1)["score"] == 0
    satisfy(model, data, checker.stages[0][0])
    # Keep the out-of-order object in the moving drawer.
    satisfy(model, data, checker.final[0])
    assert checker.evaluate(data, .2)["score"] == 1
    assert checker.evaluate(data, .3)["score"] == 1


@pytest.mark.parametrize("task", sorted(LOCAL_TASKS & PICKUP_STAND) + ["sonic_real_task1"])
def test_floor_pickup_needs_hand_support_and_standing(task):
    model = load_model(task)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    checker = checker_for(task)(model, hold_seconds=0)
    predicate = checker.final[0]
    relocate(model, data, predicate.lift.object, np.array([0.0, 0.0, 0.3]))
    assert not checker.evaluate(data, 0.0)["success"]
    for foot in predicate.stand.feet:
        inject(model, data, next(iter(foot.geoms)), predicate.stand.floor)
    inject(
        model,
        data,
        next(iter(predicate.lift.object.geoms)),
        next(iter(checker.ctx.hands)),
    )
    assert checker.evaluate(data, 1.0)["success"]
    root = free_q(model, model.body("pelvis").id)
    data.qpos[root + 2] = 0.4
    mujoco.mj_forward(model, data)
    inject(
        model,
        data,
        next(iter(predicate.lift.object.geoms)),
        next(iter(checker.ctx.hands)),
    )
    assert not predicate.evaluate(data, 2.0)[0]
    assert checker.evaluate(data, 2.0)["success"]


@pytest.mark.parametrize("task", sorted(LOCAL_TASKS & CROSSING))
@pytest.mark.parametrize("detour", [False, True])
def test_crossing_recognizes_the_far_side_within_the_obstacle_corridor(task, detour):
    model = load_model(task)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    checker = checker_for(task)(model, hold_seconds=0)
    q = free_q(model, model.body("pelvis").id)
    assert not checker.evaluate(data, 0.0)["success"]
    center = checker.obstacle.world(data).mean(0)
    target = center[:2] + 1.5 * checker.forward[:2]
    data.qpos[q : q + 2] += target - data.xpos[checker.pelvis, :2]
    if detour:
        data.qpos[q : q + 2] += checker.lateral[:2] * 2.0
    mujoco.mj_forward(model, data)
    result = checker.evaluate(data, 0.02)
    assert result["success"] is (not detour), result


def scene(task):
    model = load_model(task)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    checker = checker_for(task)(model)
    assert not checker.evaluate(data, 0.0)["success"]
    q = free_q(model, model.body("pelvis").id)
    data.qpos[q : q + 2] = [-5.0, -5.0]
    mujoco.mj_forward(model, data)
    return model, data, checker


@pytest.mark.parametrize("task", sorted(LOCAL_TASKS & {51, 98}))
@pytest.mark.parametrize("mode", ["inside", "outside_posts", "in_front", "far_behind"])
def test_soccer_accepts_one_frame_in_goal_without_kick_or_crossing_history(task, mode):
    model, data, checker = scene(task)
    q = model.jnt_qposadr[model.joint("football_free").id]
    center_y = float((checker.low[0] + checker.high[0]) / 2)
    center_z = float(checker.low[1] + checker.radius + 0.02)
    if mode == "outside_posts":
        center_y = checker.high[0] + 0.5
    position = checker.line + 0.01
    if mode == "in_front":
        position = checker.line - 0.2
    elif mode == "far_behind":
        position = checker.back + 2.0

    def ball_at(x):
        world = data.xpos[checker.goal] + data.xmat[checker.goal].reshape(3, 3) @ [
            x,
            center_y,
            center_z,
        ]
        data.qpos[q : q + 3] += world - data.geom_xpos[checker.ball]
        mujoco.mj_forward(model, data)

    ball_at(position)
    result = checker.evaluate(data, 0.02)
    assert result["success"] is (mode == "inside"), result
    if result["success"]:
        assert not result["whole_ball_past_goal_line"]
        ball_at(checker.line - 1.0)
        assert checker.evaluate(data, 0.04)["success"]
        assert checker.evaluate(data, 0.04)["success_frame_seconds"] == 0.02
