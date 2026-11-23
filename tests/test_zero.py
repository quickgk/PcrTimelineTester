"""0 押轴（TP 满帧判据 + 逐刀退火）的单元测试。"""

import math
import random
from dataclasses import replace

import pytest

from conftest import UNIT_IDS, make_save

from PcrTimelineTester import modes
from PcrTimelineTester.zero import (
    STATS_BITS,
    TEAM_SIZE,
    ZeroJob,
    ZeroScore,
    ZeroSettings,
    build_lanes,
    full_plan,
    mutate,
    neighbourhood_plans,
    normalise,
    plan_rows,
    plan_text,
    temperatures,
    tp_ready_frames,
    zero_acceptance_probability,
    zero_top,
)


def payload(rows):
    """造一个只带 TpChangeEvents 的回包。"""
    events = []
    for lane, frames in enumerate(rows):
        for frame in frames:
            events.append({
                "Frame": frame,
                "TargetLaneIndex": lane,
                "TargetUnitId": UNIT_IDS[lane],
                "EnergyBefore": 900,
                "EnergyAfter": 1000,
                "EnergyCap": 1000,
                "CrossedReady": True,
            })
    return {"Stats": {"TpChangeEvents": events}}


def test_tp_ready_frames_are_grouped_by_lane():
    got = tp_ready_frames(payload([[10, 20], [30], [], [40], [50, 60]]))
    assert got == ((10, 20), (30,), (), (40,), (50, 60))


def test_tp_ready_frames_fall_back_to_the_energy_crossing():
    events = [
        {"Frame": 5, "TargetLaneIndex": 0, "EnergyBefore": 800, "EnergyAfter": 1000, "EnergyCap": 1000},
        {"Frame": 9, "TargetLaneIndex": 0, "EnergyBefore": 100, "EnergyAfter": 200, "EnergyCap": 1000},
        {"Frame": 7, "TargetLaneIndex": 9, "EnergyBefore": 900, "EnergyAfter": 1000, "EnergyCap": 1000},
    ]
    got = tp_ready_frames({"Stats": {"TpChangeEvents": events}})
    assert got[0] == (5,)
    assert all(row == () for row in got[1:])


def test_build_lanes_only_writes_the_frames_that_are_pressed():
    opportunities = ((100, 200, 300), (110, 210), (120,), (130,), (140, 240))
    plan = (
        (True, False, True),
        (False, True),
        (),
        (True,),
        (True, True),
    )
    lanes = build_lanes(plan, opportunities)
    assert lanes == [[100.0, 300.0], [210.0], [], [130.0], [140.0, 240.0]]


def test_build_lanes_skips_depths_past_the_last_tp_full_frame():
    lanes = build_lanes(((True, True, True),) + ((),) * 4, ((10, 20), (), (), (), ()))
    assert lanes[0] == [10.0, 20.0]
    assert all(not lane for lane in lanes[1:])


def test_extra_tp_windows_inherit_the_last_action():
    windows = ((10, 20, 30), (11, 21, 31), (), (), ())
    plan = ((False, True), (True, False), (), (), ())
    assert build_lanes(plan, windows) == [[20, 30], [11], [], [], []]


def test_settle_rebuilds_a_candidate_after_its_tp_window_moves(tmp_path):
    job, fake = job_for(tmp_path)
    plan = ((True,),) + ((),) * 4
    score = fake.evaluate([plan], ((100,),) + ((),) * 4)[0]
    settled = job._settle(score)
    assert settled.lanes[0] == (533, 889, 1285)
    assert settled.damage == 1003


def test_export_replays_scored_lanes_with_auto_and_set_disabled(tmp_path):
    from PcrTimelineTester.savefile import read_save
    from PcrTimelineTester.session import ZeroSession
    from PcrTimelineTester.zero import ZeroEvaluator

    job, fake = job_for(tmp_path, to_max_attr=True, samples=2)
    session = ZeroSession(job.save, job.settings, tmp_path / "result", evaluator=fake, log=lambda _: None)
    requests = []
    with ZeroEvaluator(job.save, job.settings) as evaluator:
        def fetch(batch):
            body, = batch
            requests.append(body)
            return [dict(Success=True, CurrentSeed=job.settings.seed, BattleFrames=5399,
                         Result=2, Stats={"TotalDamage": 54321},
                         OnceResult={"exceptDamage": 78901})]

        evaluator._fetch = fetch
        fake.replay_for_export = evaluator.replay_for_export
        session.run()
    saved = read_save(session.workbook)
    assert saved.frames == session.summary["export"]["lanes"]
    assert saved.frames != job.save.frames
    assert requests[0]["UBExecTimeList"] == saved.frames
    assert requests[0]["IsAutoMode"] is False
    assert requests[0]["IsSetMode"] is False
    assert requests[0]["SetToggles"] == [False] * 5
    assert saved.unit_ids == job.save.unit_ids
    assert saved.players == job.save.players
    assert saved.raw["totalDamage"] == 54321
    assert saved.raw["exceptDamage"] == 7
    assert session.summary["best"]["actual_damage"] == 54321
    assert session.summary["best"]["expected_damage"] == 78901
    report = (session.run_dir / "报告.md").read_text(encoding="utf-8")
    assert "存档种子实伤：54,321" in report
    assert "首种子期望伤害：78,901" in report
    assert saved.group["useAutoMode"] is False
    assert saved.group["useSetMode"] is False


def test_ga_exports_reduced_axis_with_its_own_first_seed_damage(tmp_path):
    from PcrTimelineTester.savefile import read_save
    from PcrTimelineTester.session import ZeroSession

    job, fake = job_for(tmp_path, algorithm="ga", iterations=1, samples=2)
    session = ZeroSession(job.save, job.settings, tmp_path / "result", evaluator=fake, log=lambda _: None)
    run = session.job.run
    reduced_lanes = [[333], [], [], [], []]

    def run_with_reduced():
        summary = run()
        summary["baseline"].update(reference_damage=80000, reference_ub_count=1)
        summary["reduced"] = {
            "lanes": reduced_lanes, "damage": 83900, "ub_count": 1, "steps": ["333 帧切 SET"],
            "presses": 0, "reference_presses": 1, "tested": 1,
        }
        return summary

    def replay(lanes, *, auto_mode=False):
        assert not auto_mode
        if lanes == reduced_lanes:
            return job.save, replace(session.job.best, ub_count=1, first_damage=56000, first_expected=80000)
        return job.save, replace(session.job.best, first_damage=61000, first_expected=85000)

    session.job.run = run_with_reduced
    fake.replay_for_export = replay
    assert session.run() == 0
    reduced = read_save(session.run_dir / session.reduced_workbook_name)
    assert reduced.frames == reduced_lanes
    assert reduced.raw["totalDamage"] == 56000
    assert reduced.raw["exceptDamage"] == 8
    assert reduced.group["useAutoMode"] is False
    assert reduced.group["useSetMode"] is False
    assert "GA 1 代" in session.report_path.read_text(encoding="utf-8")


def test_full_plan_presses_every_tp_full_frame_up_to_the_limit():
    plan = full_plan(((1, 2, 3), (4, 5), (), (6,), (7,) * 20), limit=12)
    assert [len(row) for row in plan] == [12] * 5
    assert all(flag for row in plan for flag in row)
    assert plan[4] == (True,) * 12


def test_random_plan_keeps_the_same_tp_window_shape():
    from PcrTimelineTester.zero import random_plan

    plan = random_plan(((1, 2), (3,), (), (4, 5, 6), (7,)), random.Random(2),
                       limit=2, press_probability=0.5)
    assert [len(row) for row in plan] == [2] * 5
    assert all(isinstance(flag, bool) for row in plan for flag in row)


def test_normalise_pads_and_trims_rows():
    plan = normalise(((True,), (False, False), (True, True, True)), depth=(2, 1, 3, 0, 0))
    assert len(plan) == TEAM_SIZE
    assert plan[0] == (True,)
    assert plan[1] == (False,)
    assert plan[4] == ()


def test_mutate_keeps_the_plan_inside_the_tp_windows():
    import random

    rng = random.Random(7)
    opportunities = ((10, 20, 30), (11,), (12, 22), (13,), (14,))
    plan = full_plan(opportunities, limit=3)
    for _ in range(300):
        plan = mutate(plan, rng, opportunities=opportunities, limit=3)
        assert len(plan) == TEAM_SIZE
        for index, row in enumerate(plan):
            assert len(row) == 3
            assert all(isinstance(flag, bool) for flag in row)


def test_plan_text_and_rows_describe_the_tail():
    plan = ((True, False, True), (False,), (), (True, True), (False, False))
    assert plan_text(plan).split("、")[0] == "1 OXO（之后一律 O）"
    assert plan_rows(plan)[1] == "2: X（之后一律 X）"
    assert plan_rows(plan)[2] == "3: -（之后一律 X）"


def test_temperatures_cool_down_geometrically():
    settings = ZeroSettings(initial_temperature=0.5, final_temperature=0.01)
    values = temperatures(settings, 5)
    assert values[0] == pytest.approx(0.5)
    assert values[-1] == pytest.approx(0.01)
    assert all(a > b for a, b in zip(values, values[1:]))


def test_zero_annealing_preserves_win_tier_before_damage():
    won = ZeroScore(900, 5000, 0, ())
    lost = ZeroScore(1000, 5400, 1, ())
    improved_loss = ZeroScore(1100, 5400, 1, ())
    assert zero_acceptance_probability(won, lost, 1000) == 0
    assert zero_acceptance_probability(lost, won, 1000) == 1
    assert zero_acceptance_probability(lost, improved_loss, 1000) == 1
    assert zero_acceptance_probability(improved_loss, lost, 1000) == pytest.approx(math.exp(-0.1))


def test_settings_round_trip_and_validation():
    settings = ZeroSettings(seed=666, samples=3, iterations=10, batch=2, ub_limit=8)
    assert settings.seeds() == (666, 667, 668)
    again = ZeroSettings.from_dict(settings.to_dict())
    assert again == settings
    assert ZeroSettings(to_max_attr=True).to_max_attr is False
    assert ZeroSettings(max_presses=2).max_presses == 2
    assert ZeroSettings(algorithm="anchor_beam", beam_width=8).beam_width == 8
    with pytest.raises(ValueError):
        ZeroSettings(battle_time=0)
    with pytest.raises(ValueError):
        ZeroSettings(batch=0)
    with pytest.raises(ValueError):
        ZeroSettings(algorithm="unknown")
    with pytest.raises(ValueError):
        ZeroSettings(algorithm="anchor_beam", beam_width=0)
    with pytest.raises(ValueError):
        ZeroSettings(population=2, islands=3)
    with pytest.raises(ValueError):
        ZeroSettings(ub_limit=0)
    with pytest.raises(ValueError):
        ZeroSettings(max_presses=161)
    with pytest.raises(ValueError):
        ZeroSettings.from_dict({"nope": 1})


def test_request_for_uses_only_explicit_frames_and_disables_auto_and_set(tmp_path):
    save = make_save(tmp_path, [[100, 200], [110], [120], [130], [140]])
    settings = ZeroSettings(seed=666, to_max_attr=True)
    from PcrTimelineTester.zero import ZeroEvaluator

    evaluator = ZeroEvaluator(save, settings, log=lambda _message: None)
    try:
        body = evaluator.request_for([[100.0, 200.0], [], [120.0], [130.0], []])
    finally:
        evaluator.close()
    assert body["UBExecTimeList"] == [[100.0, 200.0], [], [120.0], [130.0], []]
    assert body["SetToggles"] == [False] * TEAM_SIZE
    assert body["IsAutoMode"] is False
    assert body["IsSetMode"] is False
    assert body["NeedOnceResult"] is True
    assert body["ToMaxUnitAttr"] is False
    assert body["CalcStats"] & 256 == 256
    assert body["UBExecTimeList"] != [list(row) for row in save.frames] or save.frames == []
    assert body["Settings"]["RandomSeed"] == 666


def test_cache_uses_actual_frames_and_verification_replays_all_seeds(tmp_path):
    from PcrTimelineTester.zero import ZeroEvaluator
    save = make_save(tmp_path, [[100]] * 5)
    seeds = []
    with ZeroEvaluator(save, ZeroSettings(samples=2)) as evaluator:
        def fetch(requests):
            replies = []
            for body in requests:
                seed = body["Settings"]["RandomSeed"]
                seeds.append(seed)
                replies.append({"Success": True, "CurrentSeed": seed, "Stats": {"TotalDamage": seed}})
            return replies

        evaluator._fetch = fetch
        class Expander:
            def evaluate_plans(self, candidates):
                return [ZeroScore(666.5, 5399, 2, plan, tuple(map(tuple, windows)),
                                  lanes=((100.0,), (), (), (), ()),
                                  actual=((100.0,), (), (), (), ()))
                        for plan, windows in candidates]

        evaluator._anchor_search = Expander()
        plan = ((True,),) + ((),) * 4
        windows = ((100,),) + ((),) * 4
        longer = ((True, True),) + ((),) * 4
        scores = evaluator.evaluate([plan, longer], windows)
        assert [s.plan for s in scores] == [plan, longer]
        assert all(s.damage == 666.5 for s in scores)
        assert evaluator.evaluate([plan], windows)[0] == scores[0]
        assert seeds == []
        evaluator.evaluate([plan], ((110,),) + ((),) * 4)
        evaluator.evaluate_lanes([scores[0].lanes])
        assert seeds == [666, 667]


def test_evaluate_candidates_accepts_different_tp_windows(tmp_path):
    from PcrTimelineTester.zero import ZeroEvaluator

    save = make_save(tmp_path, [[100], [110], [120], [130], [140]])
    with ZeroEvaluator(save, ZeroSettings()) as evaluator:
        class Expander:
            def evaluate_plans(self, candidates):
                return [ZeroScore(100, 5399, 2, plan, tuple(map(tuple, windows)),
                                  lanes=((100.0 + index,), (), (), (), ()),
                                  actual=((100.0 + index,), (), (), (), ()))
                        for index, (plan, windows) in enumerate(candidates)]

        evaluator._anchor_search = Expander()
        first = ((True,), (), (), (), ())
        second = ((False, True), (), (), (), ())
        scores = evaluator.evaluate_candidates([
            (first, ((100,), (), (), (), ())),
            (second, ((100, 200), (), (), (), ())),
        ])
        assert len(scores) == 2
        assert scores[0].lanes[0] == (100.0,)
        assert scores[1].lanes[0] == (101.0,)


def test_request_pure_is_also_explicit_with_all_modes_disabled(tmp_path):
    save = make_save(tmp_path, [[100, 200], [110], [120], [130], [140]])
    from PcrTimelineTester.zero import ZeroEvaluator

    evaluator = ZeroEvaluator(save, ZeroSettings(), log=lambda _message: None)
    try:
        pure_set = evaluator.request_pure(set_mode=True)
        pure_auto = evaluator.request_pure(set_mode=False)
    finally:
        evaluator.close()
    assert pure_set["SetToggles"] == [False] * TEAM_SIZE
    assert pure_auto["SetToggles"] == [False] * TEAM_SIZE
    assert pure_set["IsAutoMode"] is False
    assert pure_set["IsSetMode"] is False
    assert pure_set["UBExecTimeList"] == []


class FakeZero:
    def anchor_search(self):
        return None

    """假评估器：伤害随「按了几刀」线性上升。"""

    def __init__(self, save):
        self.save = save
        self.units = tuple(int(unit) for unit in save.unit_ids)
        self.battles = 0
        self.batches = 0

    def baseline(self):
        self.battles += 2
        return {
            "set_damage": 1000.0,
            "set_frames": ((533, 889), (554,), (562,), (575,), (588,)),
            "auto_damage": 800.0,
            "auto_frames": ((539,), (554,), (562,), (575,), (588,)),
            "opportunities": ((533, 889, 1285), (554, 1259), (562,), (575,), (588, 1139)),
        }

    def evaluate(self, plans, opportunities):
        self.batches += 1
        lanes = [build_lanes(plan, opportunities) for plan in plans]
        return self.evaluate_lanes(lanes, plans=plans)

    def evaluate_lanes(self, lanes, *, plans=None):
        out = []
        for index, lane in enumerate(lanes):
            plan = plans[index] if plans is not None else ()
            pressed = sum(len(row) for row in lane)
            out.append(ZeroScore(damage=1000.0 + pressed, frames=5399, result=2, plan=plan,
                                 opportunities=((533, 889, 1285), (554, 1259), (562,), (575,), (588, 1139)),
                                 lanes=tuple(tuple(float(frame) for frame in row) for row in lane)))
        self.battles += len(lanes)
        return out

    def evaluate_one(self, plan, opportunities):
        return self.evaluate([plan], opportunities)[0]

    def evaluate_candidates(self, candidates):
        return [self.evaluate_one(plan, windows) for plan, windows in candidates]

    def close(self):
        pass


def job_for(tmp_path, **kwargs):
    save = make_save(tmp_path, [[100, 200], [110], [120], [130], [140]])
    options = {"iterations": 6, "batch": 3, "verify": False, **kwargs}
    settings = ZeroSettings(**options)
    fake = FakeZero(save)
    job = ZeroJob(save, settings, log=lambda _message: None, evaluator=fake)
    return job, fake


def test_job_anneals_from_the_full_set_plan(tmp_path):
    job, fake = job_for(tmp_path)
    summary = job.run()
    assert summary["rounds_total"] == 7
    assert summary["rounds_done"] == 7
    assert summary["battles"] == fake.battles
    assert summary["best"]["damage"] >= 1000.0
    assert summary["baseline"]["set_damage"] == 1000.0
    assert summary["opportunities"][0] == [533, 889, 1285]
    assert summary["export"] is not None
    lanes = summary["export"]["lanes"]
    plan = summary["best"]["plan"]
    assert len(lanes) == TEAM_SIZE
    assert all(len(lane) <= job.settings.ub_limit for lane in lanes)
    assert lanes[0][:1] == [533.0]
    assert fake.batches >= 1


def test_initial_annealing_state_uses_the_best_mixed_opening(tmp_path):
    class MixedOpeningEvaluator(FakeZero):
        def evaluate(self, plans, opportunities):
            scores = super().evaluate(plans, opportunities)
            return [
                ZeroScore(
                    damage=2000.0 if sum(any(row) for row in plan) == 1 else 1000.0,
                    frames=score.frames,
                    result=score.result,
                    plan=plan,
                    opportunities=score.opportunities,
                    lanes=score.lanes,
                )
                for plan, score in zip(plans, scores)
            ]

    save = make_save(tmp_path, [[100, 200], [110], [120], [130], [140]])
    evaluator = MixedOpeningEvaluator(save)
    job = ZeroJob(save, ZeroSettings(iterations=0, batch=1, verify=False),
                  log=lambda _message: None, evaluator=evaluator)
    job.run()
    assert sum(any(row) for row in job.current.plan) == 1


def test_reduced_reference_route_becomes_the_annealing_current_state(tmp_path):
    save = make_save(tmp_path, [[100, 200], [110], [120], [130], [140]])
    evaluator = FakeZero(save)
    baseline = evaluator.baseline()
    reference_lanes = ((533.0,), (554.0,), (562.0,), (575.0,), (588.0,))
    baseline.update(
        reference_damage=1000.0,
        reference_ub_count=5,
        reference_casts=reference_lanes,
    )
    evaluator.baseline = lambda: baseline

    class AnchorSearch:
        def __init__(self):
            self.evaluations = 0

        def validate(self, casts, seed, *, allow_manual=False):
            return [(False, "等待收招") for _ in casts]

        def evaluate(self, _variants, **_kwargs):
            self.evaluations += 1
            damage = 1100.0 if self.evaluations == 1 else 1200.0
            return ZeroScore(
                damage=damage,
                frames=5399,
                result=2,
                plan=((),) * TEAM_SIZE,
                opportunities=tuple(tuple(row) for row in baseline["opportunities"]),
                lanes=reference_lanes,
                steps=("按 UB 锚点操作",),
                ub_count=5,
                presses=0,
            )

        def reduce_reference(self, _baseline, _cancelled, _previous=None):
            return {
                "reference_presses": 0,
                "presses": 0,
                "ub_count": 5,
                "damage": 1150.0,
                "tested": 1,
                "lanes": reference_lanes,
                "steps": ["按 UB 锚点操作"],
                "complete": True,
            }

    anchor_search = AnchorSearch()
    evaluator.anchor_search = lambda: anchor_search
    job = ZeroJob(
        save,
        ZeroSettings(iterations=0, batch=1, verify=False),
        log=lambda _message: None,
        evaluator=evaluator,
    )

    job.run()

    assert job.current.damage == 1200.0
    assert job.best.damage == 1200.0


def test_anchor_search_generates_manual_press_neighbors(tmp_path):
    from PcrTimelineTester.zero_anchor import AnchorSearch

    save = make_save(tmp_path, [[100], [], [], [], []])
    settings = ZeroSettings(max_presses=1, anchor_window=10)

    class Evaluator:
        units = UNIT_IDS

        def __init__(self):
            self.settings = settings

    search = AnchorSearch(Evaluator(), save)
    search.cache[settings.seed, ()] = {(100.0, 0): (True, "100 帧 TP 满")}
    search.warm = lambda _prefixes, _seed: None
    search.validate = lambda casts, _seed, allow_manual=False: [
        (False, "TP 满 SET") if int(frame) == 100 else (None, "手动目押")
        for frame, _role in casts
    ]
    score = ZeroScore(
        damage=1000,
        frames=5399,
        result=2,
        plan=((True,), (), (), (), ()),
        lanes=((100.0,), (), (), (), ()),
        steps=("100 帧 TP 满 SET",),
        presses=0,
    )

    neighbors = search._manual_neighbors(((100.0, 0),))

    assert {path[0][0] for path in neighbors} == set(range(90, 111)) - {100}


def test_anchor_search_prioritizes_cycle_event_loci_before_uniform_scan(tmp_path):
    from PcrTimelineTester.zero_anchor import AnchorSearch

    save = make_save(tmp_path, [[100], [], [], [], []])
    settings = ZeroSettings(max_presses=1, anchor_window=10)

    class Evaluator:
        units = UNIT_IDS

        def __init__(self):
            self.settings = settings

    search = AnchorSearch(Evaluator(), save)
    search.cache[settings.seed, ()] = {(100.0, 0): (True, "100 帧 TP 满")}
    search.skill_boundaries[settings.seed, ()] = ((105,), (), (), (), ())
    search.party_boundaries[settings.seed, ()] = (105,)
    search.warm = lambda _prefixes, _seed: None
    search.validate = lambda casts, _seed, allow_manual=False: [
        (False, "SET") if int(frame) == 100 else (None, "手动押")
        for frame, _role in casts
    ]

    neighbors = search._manual_neighbors(((100.0, 0),))
    position = {path[0][0]: index for index, path in enumerate(neighbors)}

    assert position[105] < position[103]


def test_anchor_search_uses_event_loci_for_set_operations_without_manual_press_budget(tmp_path):
    from PcrTimelineTester.zero_anchor import AnchorSearch

    save = make_save(tmp_path, [[100], [], [], [], []])
    settings = ZeroSettings(max_presses=0, anchor_window=5)

    class Evaluator:
        units = UNIT_IDS

        def __init__(self):
            self.settings = settings

    search = AnchorSearch(Evaluator(), save)
    search.cache[settings.seed, ()] = {(100.0, 0): (False, "等待收招")}
    search.skill_boundaries[settings.seed, ()] = ((102,), (), (), (), ())
    search.party_boundaries[settings.seed, ()] = (102,)
    search.warm = lambda _prefixes, _seed: None
    search.validate = lambda casts, _seed, allow_manual=False: [
        (False, "SET") for _frame, _role in casts
    ]

    neighbors = search._manual_neighbors(((100.0, 0),))

    assert {path[0][0] for path in neighbors} == set(range(95, 106)) - {100}


def test_anchor_search_borrows_ally_ub_window_for_a_manual_cast(tmp_path):
    from PcrTimelineTester.zero_anchor import AnchorSearch

    save = make_save(tmp_path, [[100], [110], [], [], []])
    settings = ZeroSettings(max_presses=1, anchor_window=20)

    class Evaluator:
        units = UNIT_IDS

        def __init__(self):
            self.settings = settings

    search = AnchorSearch(Evaluator(), save)
    casts = ((100.0, 0), (110.0, 1), (115.0, 2))
    search.validate = lambda _casts, _seed, allow_manual=False: [
        (False, "TP 满 SET"), (None, "手动目押"), (False, "TP 满 SET"),
    ]

    borrowed = search._borrow_ally_windows(casts)

    assert borrowed == [
        ((100.0, 0), (100.001, 1), (115.0, 2)),
        ((100.0, 0), (115.0, 2), (115.001, 1)),
    ]


def test_anchor_search_can_add_manual_ub_at_a_new_ready_window(tmp_path):
    from PcrTimelineTester.zero_anchor import AnchorSearch

    save = make_save(tmp_path, [[100], [], [], [], []])
    settings = ZeroSettings(max_presses=1, ub_limit=2, anchor_window=5)

    class Evaluator:
        units = UNIT_IDS

        def __init__(self):
            self.settings = settings

    search = AnchorSearch(Evaluator(), save)
    casts = ((100.0, 0),)
    search.ready_frames[settings.seed, ()] = ((), (200,), (), (), ())
    search.cache[settings.seed, ()] = {}
    search.validate = lambda path, _seed, allow_manual=False: [
        (False, "TP 满 SET") if int(frame) == 100 else (None, "手动目押")
        for frame, _role in path
    ]
    search.warm = lambda _prefixes, _seed: None

    neighbors = search._manual_neighbors(casts)

    assert ((100.0, 0), (200.0, 1)) in neighbors
    assert ((100.0, 0), (201.0, 1)) in neighbors


def test_anchor_search_swaps_which_ub_uses_the_manual_press(tmp_path):
    from PcrTimelineTester.zero_anchor import AnchorSearch

    save = make_save(tmp_path, [[100], [110], [120], [], []])
    settings = ZeroSettings(max_presses=2)

    class Evaluator:
        units = UNIT_IDS

        def __init__(self):
            self.settings = settings

    search = AnchorSearch(Evaluator(), save)
    casts = ((100.0, 0), (110.0, 1), (120.0, 2))
    operations = [(None, "1 号位手动"), (None, "2 号位手动"), (False, "3 号位 SET")]
    borrowed = [((101.0, 0), (110.0, 1), (120.0, 2))]
    manual = [((100.0, 0), (110.0, 1), (121.0, 2))]

    swaps = search._pressure_swap_neighbors(casts, operations, borrowed, manual, [])

    assert swaps == [((101.0, 0), (110.0, 1), (121.0, 2))]

    extra_manual = [((100.0, 0), (110.0, 1), (120.0, 2), (130.0, 3))]
    assert search._pressure_swap_neighbors(casts, operations, borrowed, extra_manual, []) == [
        ((101.0, 0), (110.0, 1), (120.0, 2), (130.0, 3))
    ]


def test_anchor_frontier_keeps_lower_damage_routes_to_reach_more_presses(tmp_path):
    job, _fake = job_for(tmp_path, max_presses=2)
    base = ZeroScore(1000, 5399, 2, ((),) * TEAM_SIZE,
                     lanes=((100.0,), (), (), (), ()), steps=("SET",), presses=0)
    one_press = ZeroScore(900, 5399, 2, ((),) * TEAM_SIZE,
                          lanes=((101.0,), (), (), (), ()), steps=("手动押",), presses=1)
    two_presses = ZeroScore(1100, 5399, 2, ((),) * TEAM_SIZE,
                            lanes=((102.0,), (), (), (), ()), steps=("两押",), presses=2)
    job.anchor_best = base
    job.best = base
    job._remember_anchor(base)

    class Search:
        def __init__(self):
            self.parents = []
            self.scores = [one_press, two_presses]

        def neighbors(self, parent, _rng, _limit, _count, *, add_press=False):
            self.parents.append((parent.presses, add_press))
            return [((100 + len(self.parents), 0),)]

        def evaluate(self, _variants, *, max_presses, min_presses, parent):
            score = self.scores.pop(0)
            assert score.presses <= max_presses
            assert score.presses >= min_presses
            assert parent.presses + 1 == min_presses
            return score

    search = Search()
    assert job._improve_anchor(search) is None
    improved = job._improve_anchor(search)

    assert search.parents == [(0, True), (1, True)]
    assert improved == two_presses
    assert job.anchor_best == two_presses


def test_anchor_beam_keeps_one_high_damage_route_per_press_tier(tmp_path):
    job, _fake = job_for(tmp_path, algorithm="anchor_beam", max_presses=2, beam_width=1)
    scores = [
        ZeroScore(1000, 5399, 2, ((),) * TEAM_SIZE, lanes=((100.0 + i,), (), (), (), ()),
                  steps=("操作",), presses=i)
        for i in range(4)
    ]

    beam = job._select_anchor_beam([*scores, replace(scores[0], damage=900)])

    assert [score.presses for score in beam] == [0, 1, 2]
    assert [score.damage for score in beam] == [1000, 1000, 1000]


def test_anchor_beam_resumes_and_crosses_a_lower_damage_press_tier(tmp_path):
    from PcrTimelineTester.zero_anchor import cast_order

    options = dict(algorithm="anchor_beam", max_presses=2, beam_width=1, batch=1)
    job, _fake = job_for(tmp_path, iterations=1, **options)
    base = ZeroScore(1000, 5399, 2, ((True, True), (), (), (), ()),
                     lanes=((100.0, 200.0), (), (), (), ()), steps=("SET",), presses=0)
    bridge = replace(base, damage=900, lanes=((101.0, 200.0), (), (), (), ()), presses=1)
    winner = replace(bridge, damage=1300, lanes=((101.0, 201.0), (), (), (), ()), presses=2)

    class Search:
        def __init__(self, fake):
            self.fake = fake
            self.parents = []

        def beam_neighbors(self, parent, _limit):
            return {base.lanes: [cast_order(bridge.lanes)],
                    bridge.lanes: [cast_order(winner.lanes)]}.get(parent.lanes, [])

        def evaluate(self, variants, *, max_presses, parent, return_all):
            self.parents.append(parent)
            self.fake.battles += len(variants)
            assert max_presses == 2 and return_all
            return [bridge if parent == base else winner]

    job.current = job.best = job.anchor_best = base
    job.rounds_done = 1
    job._run_anchor_beam_search(Search(_fake))
    assert job.best == base
    assert job.anchor_beam == [base, bridge]

    resumed, fake = job_for(tmp_path, iterations=3, **options)
    resumed.apply_state(job.state_dict())
    search = Search(fake)
    resumed._run_anchor_beam_search(search)

    assert search.parents == [bridge]
    assert resumed.best == winner
    assert resumed.anchor_beam == [base, bridge, winner]
    assert resumed.battles_done == 2


def test_manual_input_axis_can_seed_zero_press_search(tmp_path):
    source = [[533, 889], [554], [562], [575], [588]]
    save = make_save(tmp_path, source)
    save.group["useAutoMode"] = False

    class ManualAxisEvaluator(FakeZero):
        def evaluate_lanes(self, lanes, *, plans=None):
            scores = super().evaluate_lanes(lanes, plans=plans)
            return [
                replace(score, damage=2000.0)
                if tuple(tuple(row) for row in lane[:TEAM_SIZE]) == tuple(tuple(row) for row in source)
                else score
                for lane, score in zip(lanes, scores, strict=True)
            ]

    from dataclasses import replace

    evaluator = ManualAxisEvaluator(save)
    logs = []
    job = ZeroJob(save, ZeroSettings(iterations=0, batch=1, verify=False),
                  log=logs.append, evaluator=evaluator)
    job.run()
    assert job.best.damage == 2000
    assert job.current.damage == 2000
    assert job.current.lanes[:TEAM_SIZE] == tuple(tuple(row) for row in source)
    assert "导入轴逐刀映射为 O/X 起点" in "\n".join(logs)


def test_imported_axis_over_press_limit_remains_the_search_state(tmp_path):
    source = [[533, 889], [554], [562], [575], [588]]
    save = make_save(tmp_path, source)
    save.group["useAutoMode"] = False

    class ManualAxisEvaluator(FakeZero):
        def anchor_search(self):
            class Search:
                def validate(self, casts, seed, *, allow_manual=False):
                    return [(None, "server 事件中无自动时机")] * len(casts)

                def evaluate(self, _variants, **_kwargs):
                    return None

            return Search()

        def evaluate_lanes(self, lanes, *, plans=None):
            scores = super().evaluate_lanes(lanes, plans=plans)
            return [
                replace(score, damage=2000.0)
                if tuple(tuple(row) for row in lane[:TEAM_SIZE]) == tuple(tuple(row) for row in source)
                else score
                for lane, score in zip(lanes, scores, strict=True)
            ]

    logs = []
    job = ZeroJob(
        save, ZeroSettings(iterations=0, batch=1, max_presses=0, verify=False),
        log=logs.append, evaluator=ManualAxisEvaluator(save),
    )
    job.run()
    assert job.current.damage == 2000
    assert job.current.presses == 6
    assert job.current.lanes[:TEAM_SIZE] == tuple(tuple(row) for row in source)
    assert (job.best.presses or 0) == 0
    assert "保留该轴作为搜索当前状态" in "\n".join(logs)


def test_verified_input_route_seeds_the_chain_even_when_its_score_is_lower(tmp_path):
    save = make_save(tmp_path, [[100], [110], [120], [130], [140]])
    anchors = ZeroScore(
        damage=900, frames=5399, result=2, plan=((True,),) * TEAM_SIZE,
        steps=("沿输入轴锚点操作",), lanes=((100,), (110,), (120,), (130,), (140,)),
    )

    class AnchorEvaluator(FakeZero):
        def anchor_search(self):
            class Search:
                def evaluate(self, _variants):
                    return anchors

            return Search()

    job = ZeroJob(save, ZeroSettings(iterations=0, batch=1, verify=False),
                  log=lambda _message: None, evaluator=AnchorEvaluator(save))
    job.run()
    assert job.current == anchors
    assert job.best.damage > anchors.damage


def test_job_state_round_trip(tmp_path):
    job, _fake = job_for(tmp_path)
    job.run()
    state = job.state_dict()
    other, _fake2 = job_for(tmp_path)
    other.apply_state(state)
    assert other.best is not None
    assert other.best.damage == job.best.damage
    assert other.opportunities == job.opportunities
    assert other.frontier
    with pytest.raises(ValueError):
        other.apply_state({"mode": "roster"})


def test_old_state_without_frontier_is_still_accepted(tmp_path):
    job, _fake = job_for(tmp_path)
    job.run()
    state = job.state_dict()
    state.pop("frontier")
    state.pop("stagnation_rounds")
    other, _fake2 = job_for(tmp_path)
    other.apply_state(state)
    assert other.frontier


def test_resumed_job_starts_at_the_next_unfinished_round(tmp_path):
    job, _ = job_for(tmp_path)
    job._cancel = lambda: job.rounds_done >= 3
    assert job.run()["cancelled"]
    resumed, evaluator = job_for(tmp_path)
    resumed.apply_state(job.state_dict())
    summary = resumed.run()
    assert summary["rounds_done"] == summary["rounds_total"]
    assert [item["round"] for item in summary["history"]] == list(range(1, 8))
    assert summary["battles"] == job.battles_done + evaluator.battles
    assert summary["export"] is not None


def test_job_cancel_does_not_export(tmp_path):
    job, _fake = job_for(tmp_path)
    job.cancel_run()
    summary = job.run()
    assert summary["cancelled"] is True
    assert summary["export"] is None


def test_zero_top_returns_the_best_distinct_entries():
    summary = {"history": [
        {"round": 1, "damage": 10, "frames": 1},
        {"round": 2, "damage": 30, "frames": 1},
        {"round": 3, "damage": 30, "frames": 1},
        {"round": 4, "damage": 20, "frames": 2},
    ]}
    assert [row["damage"] for row in zero_top(summary, 2)] == [30, 20]


def test_cli_resumes_zero_checkpoint(tmp_path, monkeypatch):
    from PcrTimelineTester import cli
    from PcrTimelineTester.session import CONFIG, STATE, write_json

    job, _fake = job_for(tmp_path, iterations=1)
    job.run()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = job.settings.to_dict()
    config["to_max_attr"] = True
    write_json(run_dir / CONFIG, {"mode": "zero", "excel": str(job.save.path), "settings": config})
    write_json(run_dir / STATE, job.state_dict())

    def run_session(spec, save, settings, folder, *, resume_state, note):
        assert spec is modes.get("zero")
        assert folder == run_dir
        assert settings == job.settings
        session = spec.open_session(save, settings, folder, log=lambda _: None,
                                    resume_state=resume_state, evaluator=FakeZero(save))
        try:
            assert session.job.rounds_done == job.rounds_done
            assert session.job.best == job.best
        finally:
            session.close()
        return 0

    monkeypatch.setattr(cli, "_run_session", run_session)
    assert cli.main(["resume", str(run_dir)]) == 0


def test_zero_mode_ga_uses_explicit_o_x_plans_and_checkpoints(tmp_path):
    job, fake = job_for(
        tmp_path, algorithm="ga", iterations=3, population=8, islands=2,
    )
    summary = job.run()
    assert summary["algorithm"] == "ga"
    assert summary["rounds_done"] == 4
    assert job.ga_state["generation"] == 3
    assert summary["best"]["damage"] >= 1000
    assert fake.battles > 0
    assert job.export["lanes"]


def test_zero_ga_checkpoint_round_trip(tmp_path):
    job, _fake = job_for(
        tmp_path, algorithm="ga", iterations=2, population=8, islands=2,
    )
    job.run()
    state = job.state_dict()
    resumed, _fake = job_for(
        tmp_path, algorithm="ga", iterations=4, population=8, islands=2,
    )
    resumed.apply_state(state)
    assert resumed.ga_state["generation"] == 2
    assert resumed.ga_best_score == job.ga_best_score


def test_stats_bits_ask_for_tp_events():
    assert STATS_BITS & 1
    assert STATS_BITS & 2
    assert STATS_BITS & 256


def test_moves_can_switch_a_suffix_and_two_nearby_teammates():
    import random
    rng = random.Random(4)
    times = tuple(tuple(range(100 + i, 601 + i, 100)) for i in range(5))
    start = full_plan(times, limit=6)
    neighbors = [mutate(start, rng, opportunities=times, limit=6) for _ in range(300)]
    assert any(row == (True, True, False, False, False, False) for plan in neighbors for row in plan)
    assert any(sum(row != orig for row, orig in zip(plan, start)) == 2 for plan in neighbors)


def test_neighbourhood_covers_single_switches_and_same_window_links():

    windows = ((100, 300), (105, 305), (700,), (), ())
    start = ((True, True), (False, False), (True,), (), ())
    candidates = neighbourhood_plans(start, windows, limit=4)
    assert any(row[0][:2] == (False, True) for row in candidates)
    assert any(row[0][:2] == (False, True) and row[1][0] for row in candidates)
    assert len(candidates) == len(set(candidates))


def test_frontier_keeps_different_actions_on_the_same_tp_windows(tmp_path):
    job, _fake = job_for(tmp_path)
    opportunities = ((100, 200), (110,), (), (), ())
    plans = [((True, False), (False,), (), (), ()),
             ((False, True), (True,), (), (), ())]
    scores = [ZeroScore(1000 + index, 5399, 2, plan, opportunities,
                        tuple(tuple(row) for row in build_lanes(plan, opportunities)),
                        steps=("服务端 TP 满 SET",) if index == 0 else (), presses=0)
              for index, plan in enumerate(plans)]
    job._update_frontier(scores)
    assert {score.plan for score in job.frontier} == set(plans)


def test_ally_ub_set_and_natural_auto_require_full_tp():
    from PcrTimelineTester.zero_anchor import next_operations
    units = (11, 22, 33, 44, 55)
    def tp(role, frame, full):
        return dict(TargetLaneIndex=role, Frame=frame, IsReadyAfter=full, CrossedReady=full)
    stats = {"TpChangeEvents": [tp(1, 90, True), tp(2, 104, True), tp(3, 90, True), tp(3, 103, False)],
             "SkillExecEvents": [dict(UnitId=u, StartFrame=95, EndFrame=110) for u in units]}
    choices = next_operations(((100, 0),), stats, units)
    assert choices[100.001, 1] == (True, "100 帧 1 号位 UB → 2 号位 立即释放（100 帧）")
    assert choices[110, 1] == (False, "100 帧 1 号位 UB → 2 号位 等待收招（110 帧）")
    assert (100.001, 2) not in choices and (110, 3) not in choices
    assert (105, 1) not in choices

    stats["SkillReadyCrossingFrames"] = [[100], [100], [108], [], []]
    choices = next_operations(((100, 0),), stats, units)
    assert (100.001, 0) not in choices
    assert choices[108, 2] == (True, "3 号位恢复可释放（108 帧）")


def test_anchored_score_round_trips_the_same_frame_order():
    from PcrTimelineTester.zero_anchor import cast_order, player_lanes
    casts = ((1234., 4), (1234.001, 1), (1250., 2))
    lanes = player_lanes(casts) + ((900.,),)
    assert cast_order(lanes) == casts
    score = ZeroScore(100, 5399, 2, (), lanes=lanes, steps=("同帧 SET", "收招 AUTO"))
    assert ZeroScore.from_dict(score.to_dict()) == score


def test_reference_replaces_manual_with_boss_ub_then_improves_zero_press(tmp_path):
    from PcrTimelineTester.zero import ZeroEvaluator
    settings = ZeroSettings(anchor_window=12, damage_drop_pct=1)
    save = make_save(tmp_path, [[106], [], [], [], [], [100]])
    with ZeroEvaluator(save, settings) as ev:
        def fetch(requests):
            replies = []
            for req in requests:
                lanes = req["UBExecTimeList"]
                at = next(iter(lanes[0]), None)
                stats = {"UBTime": lanes[:5],
                         "TotalDamage": {106: 1000, 100: 995, 90: 1020, 101: 1200}.get(at, 0),
                         "TpChangeEvents": [dict(TargetLaneIndex=0, Frame=90, CrossedReady=True, IsReadyAfter=True)],
                         "SkillExecEvents": [dict(UnitId=200, SkillId=2001, StartFrame=100),
                                             dict(UnitId=200, SkillId=2002, StartFrame=101)]}
                replies.append(dict(Success=True, Stats=stats, EnemyList=[dict(unitId=200)]))
            return replies
        ev._fetch = fetch
        result = ev.anchor_search().reduce_reference(
            dict(reference_casts=((106,), (), (), (), ()), reference_damage=1000), lambda: False)
        assert result["reference_presses"] == 1 and result["presses"] == 0
        assert result["lanes"][0] == (90,) and result["lanes"][5] == (100,)
        assert result["ub_count"] == 1 and result["damage"] == 1020
        assert result["tested"] >= 2 and result["complete"]
    strict = ZeroSettings(anchor_window=12, damage_drop_pct=0)
    ev.settings = strict
    kept = ev.anchor_search().reduce_reference(
        dict(reference_casts=((106,), (), (), (), ()), reference_damage=1000), lambda: False)
    assert kept["presses"] == 1 and kept["damage"] == 1000


def test_anchor_search_respects_manual_press_limit_and_keeps_high_damage(tmp_path):
    from PcrTimelineTester.zero import _score_key
    from PcrTimelineTester.zero_anchor import AnchorSearch

    save = make_save(tmp_path, [[100], [], [], [], []])
    settings = ZeroSettings(max_presses=1)

    class Evaluator:
        def __init__(self):
            self.settings = settings
            self.units = UNIT_IDS
            self.save = save
            self.battles = 0

        def request_for(self, lanes, *, seed):
            body = self.save.request_context(battle_time=90, battle_seed=seed)
            body["UBExecTimeList"] = [list(lane) for lane in lanes]
            return body

        def _post(self, requests):
            replies = []
            for request in requests:
                lanes = request["UBExecTimeList"]
                frame = next(iter(lanes[0]), 0)
                replies.append({
                    "Success": True,
                    "Stats": {"UBTime": lanes[:5], "TotalDamage": {100: 900, 101: 1100}.get(frame, 500)},
                })
            return replies

        def _score(self, reply, request):
            from PcrTimelineTester.zero import ZeroScore, ub_frames
            lanes = ub_frames(reply)
            return ZeroScore(reply["Stats"]["TotalDamage"], 5399, 2, (), lanes=lanes, actual=lanes)

    search = AnchorSearch(Evaluator(), save)
    search.validate = lambda casts, seed, allow_manual=False: (
        [(True, "自动"), (None, "手动押")] if casts[0][0] == 101 else [(None, "手动押")]
    )
    candidate = search.evaluate([((101, 0),), ((100, 0),)], max_presses=1)
    assert candidate.damage == 1100
    assert candidate.presses == 1
    assert candidate.plan == ((True,), (), (), (), ())
    assert search.evaluate([((101, 0),)], max_presses=0) is None
    over_limit = replace(candidate, presses=2, damage=2_000)
    within_limit = replace(candidate, presses=1, damage=1_000)
    assert _score_key(over_limit, 1) < _score_key(within_limit, 1)


def test_server_event_match_ignores_display_order_fraction_for_press_count(tmp_path):
    from PcrTimelineTester.zero_anchor import AnchorSearch

    save = make_save(tmp_path, [[100], [110], [120], [130], [140]])

    class Evaluator:
        units = tuple(save.unit_ids)
        settings = ZeroSettings(seed=666)

        def request_for(self, lanes, *, seed):
            return save.request_context(battle_time=90, battle_seed=seed)

        def _post(self, requests):
            return []

    search = AnchorSearch(Evaluator(), save)
    casts = ((100.0, 0),)
    search.cache[666, ()] = {(100.001, 0): (False, "100 帧队友 UB → 1 号位立即释放")}
    search.warm = lambda prefixes, seed: None
    steps = search.validate(casts, 666, allow_manual=True)
    assert steps == [(False, "100 帧队友 UB → 1 号位立即释放")]
    assert sum(flag is None for flag, _label in steps) == 0
    long_casts = tuple((float(frame), 0) for frame in range(100, 107))
    for prefix in (long_casts[:index] for index in range(len(long_casts))):
        search.cache[666, prefix] = {}
    assert sum(
        flag is None for flag, _label in search.validate(long_casts, 666, allow_manual=True)
    ) == 7


def test_tp_ready_frame_and_later_same_frame_ubs_are_set_operations(tmp_path):
    from PcrTimelineTester.zero_anchor import AnchorSearch, skill_ready_frames

    save = make_save(tmp_path, [[100], [110], [120], [], []])

    class Evaluator:
        units = UNIT_IDS
        settings = ZeroSettings(seed=666)

        def request_for(self, lanes, *, seed):
            return save.request_context(battle_time=90, battle_seed=seed)

        def _post(self, requests):
            return []

    search = AnchorSearch(Evaluator(), save)
    casts = ((472.0, 0), (472.001, 1), (485.0, 2))
    prefixes = [casts[:index] for index in range(len(casts))]
    for prefix in prefixes:
        search.cache[666, prefix] = {}
    search.ready_frames[666, prefixes[0]] = ((472,), (), (), (), ())
    search.ready_frames[666, prefixes[1]] = ((), (), (), (), ())
    search.ready_frames[666, prefixes[2]] = ((), (), (), (), ())
    search.warm = lambda _prefixes, _seed: None
    assert search.request((), 666, True)["CalcStats"] & 64
    assert search.request((), 666, True)["CalcStats"] & 4
    assert search.request((), 666, True)["CalcStats"] & 32
    assert search.request((), 666, True)["CalcStats"] & 16
    assert not search.request((), 666, False)["CalcStats"] & 32

    steps = search.validate(casts, 666, allow_manual=True)
    assert steps == [
        (False, "472 帧服务端 UB 可释放帧 SET"),
        (False, "472.001 帧同帧队友 UB 后 SET"),
        (None, "485 帧 3 号位手动目押"),
    ]
    silence_stats = {"SkillReadyCrossingFrames": [[485], [], [], [], []]}
    assert skill_ready_frames(silence_stats) == ((485,), (), (), (), ())
    search.ready_frames[666, ()] = skill_ready_frames(silence_stats)
    silenced = search.validate(((485.0, 0),), 666, allow_manual=True)
    assert silenced == [(False, "485 帧服务端 UB 可释放帧 SET")]


def test_boss_set_checks_tp_and_skips_opening_and_non_ub_events():
    from PcrTimelineTester.zero_anchor import boss_casts, next_operations
    stats = dict(SkillExecEvents=[dict(UnitId=200, SkillId=s, StartFrame=f)
                                  for s, f in ((2001, 0), (2001, 100), (2002, 105))],
                 TpChangeEvents=[dict(TargetLaneIndex=1, Frame=95, IsReadyAfter=True)])
    bosses = boss_casts(stats, [dict(unitId=200)])
    assert bosses == {100}
    choices = next_operations((), stats, UNIT_IDS, bosses)
    assert "Boss UB" in choices[100, 1][1]
    assert (100, 0) not in choices and (105, 1) not in choices


def test_reduced_score_requires_settled_actions_and_reference_count(tmp_path):
    job, _ = job_for(tmp_path)
    job.baseline.update(reference_damage=100, reference_ub_count=3)
    job.reduced = {"complete": True, "presses": 1, "damage": 100}
    rows = ((100,), (), (), (), ())
    score = ZeroScore(101, 5400, 2, ((True,), (), (), (), ()), rows, rows, ub_count=2)
    from dataclasses import replace
    job._consider_reduced(score)
    job._consider_reduced(replace(score, ub_count=3, opportunities=((98,), (), (), (), ())))
    assert job.reduced["presses"] == 0
    job._consider_reduced(replace(score, ub_count=3))
    assert not job.reduced["auto_mode"] and job.reduced["presses"] == 0
