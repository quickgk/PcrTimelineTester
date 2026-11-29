"""循环搜索的多步提分、实际刀数、无轴起步与断点语义。"""
from dataclasses import replace
import json

from conftest import make_save
from PcrTimelineTester.cycle import CycleSession, CycleSettings, Trace
from PcrTimelineTester.client import BattleOutcome
from PcrTimelineTester import modes

BASE = [[300], [400], [], [], [], [500]]


def test_skill_timing_uses_the_last_matching_settlement_and_keeps_order():
    from PcrTimelineTester.cycle import polish_moves, skill_timing_moves

    axis = ((300.001, 500), (400,), (), (), (), (900,))
    stats = dict(
        UBTime=((310.001, 500), *axis[1:5]),
        SkillExecEvents=[
            dict(UnitId=1, SkillId=11, StartFrame=240, EndFrame=305),
            dict(UnitId=1, SkillId=12, StartFrame=310, EndFrame=365),
            dict(UnitId=1, SkillId=11, StartFrame=410, EndFrame=502),
        ],
        HitTraceEvents=[
            dict(SourceUnitId=1, TargetUnitId=100, SkillId=11, Frame=260, Damage=10),
            dict(SourceUnitId=1, TargetUnitId=100, SkillId=11, Frame=295, Damage=15, IsSlipDamage=True),
            dict(SourceUnitId=1, TargetUnitId=100, SkillId=12, Frame=298, Damage=20),
            dict(SourceUnitId=1, TargetUnitId=100, SkillId=12, Frame=345, Damage=50),
        ],
        TpChangeEvents=[
            dict(SourceUnitId=1, TargetUnitId=2, SkillId=11, Frame=277, IsIncrease=True),
        ],
        BuffDebuffEvents=[
            dict(SourceUnitId=1, TargetUnitId=2, SkillId=11, StartFrame=283, EndFrame=450, Value=40),
        ],
    )
    trace = Trace(stats, [1, 2, 3, 4, 5])
    expected = {((284.001, 500), *axis[1:]), ((306.001, 500), *axis[1:])}
    assert {move.apply(axis, 5399) for move in skill_timing_moves(axis, trace)} == expected
    assert expected <= polish_moves(axis, trace, 5399, 8, 0).keys()


def test_skill_timing_learns_missing_late_settlement_from_another_cast():
    from PcrTimelineTester.cycle import skill_timing_moves

    axis = ((300.001, 800), (), (), (), (), (900,))
    stats = dict(
        UBTime=axis[:5], TpChangeEvents=[],
        SkillExecEvents=[
            dict(UnitId=1, SkillId=11, StartFrame=270, EndFrame=300),
            dict(UnitId=1, SkillId=11, StartFrame=450, EndFrame=520),
            dict(UnitId=1, SkillId=12, StartFrame=550, EndFrame=620),
        ],
        HitTraceEvents=[
            dict(SourceUnitId=1, TargetUnitId=100, SkillId=11, Frame=291, Damage=10),
            dict(SourceUnitId=1, TargetUnitId=100, SkillId=11, Frame=496, Damage=30),
            dict(SourceUnitId=1, TargetUnitId=100, SkillId=12, Frame=610, Damage=50),
        ],
    )
    trace = Trace(stats, [1, 2, 3, 4, 5])
    expected = ((317.001, 800), *axis[1:])
    assert any(move.apply(axis, 5399) == expected and "本场同技能" in move.reason
               for move in skill_timing_moves(axis, trace))


def test_group_charge_uses_observed_recipients_when_full_tp_omits_their_events():
    from PcrTimelineTester.cycle import group_charge_moves, moves, polish_moves

    axis = ((400,), (500.001,), (502,), (479,), (), (900,))

    def charge(frame, source, target, *, ready=False):
        return dict(Frame=frame, SourceUnitId=source, TargetUnitId=target,
                    TargetLaneIndex=target - 1, SkillId=101, IsIncrease=True, CrossedReady=ready)

    events = [
        charge(250, 1, 2), charge(250, 1, 3), charge(250, 1, 4),
        charge(450, 2, 2, ready=True), charge(460, 3, 3, ready=True),
        charge(480, 1, 4),
    ]
    trace = Trace(dict(UBTime=axis[:5], TpChangeEvents=events), [1, 2, 3, 4, 5])
    expected = ((400,), (479.001,), (479.002,), (479,), (), (900,))

    assert [move.apply(axis, 5399) for move in group_charge_moves(axis, trace)] == [expected]
    assert moves(axis, trace, 5399, 4)[expected].kind == "群充联动"
    assert polish_moves(axis, trace, 5399, 4, 0)[expected].kind == "群充联动"

    different_source = Trace(dict(UBTime=axis[:5], TpChangeEvents=events[:-1] + [charge(480, 5, 4)]),
                             [1, 2, 3, 4, 5])
    assert list(group_charge_moves(axis, different_source)) == []

    spent = Trace(dict(UBTime=(axis[0], (470,), *axis[2:5]), TpChangeEvents=events),
                  [1, 2, 3, 4, 5])
    assert list(group_charge_moves(axis, spent)) == []


def test_common_burst_replay_finds_an_offset_shared_by_two_seeds():
    from PcrTimelineTester.cycle import common_burst_moves

    units = [1, 2, 3, 4, 5]
    axis = ((300.001,), (390,), (), (), (), (900,))

    def trace(hit_frame, start, end, action=1):
        return Trace(dict(
            UBTime=axis[:5],
            TpChangeEvents=[],
            SkillExecEvents=[dict(UnitId=1, SkillId=11, StartFrame=300, EndFrame=380)],
            HitTraceEvents=[dict(SourceUnitId=1, TargetUnitId=100, SkillId=11, ActionId=action,
                                 Frame=hit_frame, DamageTypeName="MGC", Damage=1000)],
            BuffDebuffEvents=[dict(IsBuff=False, SourceUnitId=2, TargetUnitId=100, Value=-100,
                                   BuffParamKindName="MAGIC_DEF", StartFrame=start, EndFrame=end)],
        ), units)

    first = trace(350, 360, 410)
    second = trace(355, 370, 384)
    assert [move.apply(axis, 5399) for move in common_burst_moves(axis, [first, second])] == [
        ((316.001,), *axis[1:]), ((322.001,), *axis[1:])
    ]
    assert common_burst_moves(axis, [first, trace(355, 300, 340)]) == []
    assert common_burst_moves(axis, [first, trace(355, 370, 384, action=2)]) == []


def test_burst_aligns_physical_and_magic_hits_to_matching_exposure_windows():
    from PcrTimelineTester.cycle import Move, burst_moves

    units = [1, 2, 3, 4, 5]
    physical = dict(IsBuff=False, SourceUnitId=2, TargetUnitId=100, Value=-35,
                    BuffParamKindName="RECEIVE_PHYSICAL_DAMAGE_PERCENT", StartFrame=310, EndFrame=380)
    both = dict(physical, BuffParamKindName="RECEIVE_PHYSICAL_AND_MAGIC_DAMAGE_PERCENT")
    hits = [
        dict(SourceUnitId=1, TargetUnitId=100, DamageTypeName="ATK", Frame=305, Damage=40),
        dict(SourceUnitId=3, TargetUnitId=100, DamageTypeName="MGC", Frame=305, Damage=60),
    ]
    axis = ((300,), (305,), (305,), (), (), (900,))
    trace = Trace(dict(UBTime=axis[:5], TpChangeEvents=[], BuffDebuffEvents=[both],
                       HitTraceEvents=hits), units)
    proposals = [move for move in burst_moves(axis, trace) if isinstance(move, Move)]

    assert any(move.role == 0 and "进入易伤窗口" in move.reason for move in proposals)
    assert any(move.role == 2 and "进入易伤窗口" in move.reason for move in proposals)
    physical_trace = Trace(dict(UBTime=axis[:5], TpChangeEvents=[], BuffDebuffEvents=[physical],
                                HitTraceEvents=hits), units)
    physical_roles = {move.role for move in burst_moves(axis, physical_trace)
                      if isinstance(move, Move) and "进入易伤窗口" in move.reason}
    assert physical_roles == {0}


def test_common_burst_replay_aligns_a_shared_exposure_window():
    from PcrTimelineTester.cycle import common_burst_moves

    units = [1, 2, 3, 4, 5]
    axis = ((300.001,), (390,), (), (), (), (900,))

    def trace(hit_frame, start, end):
        return Trace(dict(
            UBTime=axis[:5], TpChangeEvents=[],
            SkillExecEvents=[dict(UnitId=1, SkillId=11, StartFrame=300, EndFrame=380)],
            HitTraceEvents=[dict(SourceUnitId=1, TargetUnitId=100, SkillId=11, ActionId=1,
                                 Frame=hit_frame, DamageTypeName="MGC", Damage=1000)],
            BuffDebuffEvents=[dict(IsBuff=False, SourceUnitId=2, TargetUnitId=100, Value=-35,
                                   BuffParamKindName="RECEIVE_MAGIC_DAMAGE_PERCENT",
                                   StartFrame=start, EndFrame=end)],
        ), units)

    traces = [trace(350, 360, 410), trace(355, 370, 384)]
    moves = common_burst_moves(axis, traces)

    assert moves
    assert all("共同易伤窗口" in move.reason for move in moves)


def test_burst_matches_critical_damage_and_avoids_boss_attack_suppression():
    from PcrTimelineTester.cycle import Move, burst_moves

    units = [1, 2, 3, 4, 5]
    axis = ((300,), (320,), (), (), (), (900,))
    events = [
        dict(IsBuff=True, SourceUnitId=2, TargetUnitId=1, Value=40,
             BuffParamKindName="MAGIC_CRITICAL_DAMAGE_RATE", StartFrame=330, EndFrame=380),
        dict(IsBuff=False, SourceUnitId=900, TargetUnitId=1, Value=-25,
             BuffParamKindName="MAGIC_STR", StartFrame=330, EndFrame=380),
        dict(IsBuff=False, SourceUnitId=900, TargetUnitId=1, Value=-20,
             BuffParamKindName="MAGIC_DAMAGE_UP_PERCENT", StartFrame=330, EndFrame=380),
        dict(IsBuff=False, SourceUnitId=900, TargetUnitId=1, Value=-10,
             BuffParamKindName="MAGIC_CRITICAL_DAMAGE_RATE", StartFrame=330, EndFrame=380),
    ]
    critical = dict(SourceUnitId=1, TargetUnitId=100, DamageTypeName="MGC", Frame=325,
                    Damage=100, IsCritical=True)
    suppressed_critical = dict(critical, Frame=336)
    normal = dict(critical, Frame=335, IsCritical=False)
    stats = dict(UBTime=axis[:5], TpChangeEvents=[], BuffDebuffEvents=events)
    trace = Trace(dict(stats, HitTraceEvents=[critical, normal, suppressed_critical]), units)
    singles = [move for move in burst_moves(axis, trace)
               if isinstance(move, Move)]
    assert any(move.role == 0 and "进入爆伤窗口" in move.reason for move in singles)
    assert any(move.role == 0 and "避开攻击或伤害下降" in move.reason for move in singles)
    assert any(move.role == 0 and "避开爆伤下降" in move.reason for move in singles)
    assert all("爆伤" not in move.reason
               for move in burst_moves(axis, Trace(dict(stats, HitTraceEvents=[normal]), units)))


def test_burst_candidates_include_the_intersection_of_defense_exposure_and_attack_buffs():
    from PcrTimelineTester.cycle import common_burst_moves

    axis = ((300.001,), (320,), (330,), (), (), (900,))
    stats = dict(
        UBTime=axis[:5], TpChangeEvents=[],
        SkillExecEvents=[dict(UnitId=1, SkillId=11, StartFrame=300, EndFrame=500)],
        HitTraceEvents=[dict(SourceUnitId=1, TargetUnitId=100, SkillId=11, ActionId=1,
                             Frame=350, DamageTypeName="MGC", Damage=1000)],
        BuffDebuffEvents=[
            dict(IsBuff=False, SourceUnitId=2, TargetUnitId=100, Value=-40,
                 BuffParamKindName="MAGIC_DEF", StartFrame=352, EndFrame=400),
            dict(IsBuff=False, SourceUnitId=2, TargetUnitId=100, Value=-25,
                 BuffParamKindName="RECEIVE_MAGIC_DAMAGE_PERCENT", StartFrame=360, EndFrame=410),
            dict(IsBuff=True, SourceUnitId=3, TargetUnitId=1, Value=100,
                 BuffParamKindName="MAGIC_DAMAGE_UP_PERCENT", StartFrame=355, EndFrame=405),
        ],
    )
    units = [1, 2, 3, 4, 5]
    moves = common_burst_moves(axis, [Trace(stats, units)])
    assert any(move.new == 311.001 and "重叠减防、易伤、增伤窗口" in move.reason for move in moves)
    stats["BuffDebuffEvents"][1]["StartFrame"] = 399
    assert not any("重叠减防、易伤、增伤窗口" in move.reason
                   for move in common_burst_moves(axis, [Trace(stats, units)]))


def test_readiness_recovery_and_incoming_hit_candidates_use_observed_frames():
    from PcrTimelineTester.cycle import incoming_hit_moves, readiness_moves

    axis = ((399,), (), (), (), (), (900,))
    trace = Trace({
        "UBTime": ((), (), (), (), ()),
        "TpChangeEvents": [dict(Frame=280, TargetUnitId=1, TargetLaneIndex=0, CrossedReady=True)],
        "SkillReadyCrossingFrames": [[280, 350], [], [], [], []],
        "HitTraceEvents": [
            dict(Frame=385, SourceUnitId=900, TargetUnitId=1, Damage=100, DamageTypeName="ATK"),
            dict(Frame=386, SourceUnitId=901, TargetUnitId=1, Damage=900, DamageTypeName="ATK"),
        ],
    }, [1, 2, 3, 4, 5], [{"unitId": 900}])

    assert [move.apply(axis, 5399) for move in readiness_moves(axis, trace)] == [
        ((350,), *axis[1:])
    ]
    assert [move.apply(axis, 5399) for move in incoming_hit_moves(axis, trace)] == [
        ((384,), *axis[1:])
    ]
    early_axis = ((351,), *axis[1:])
    assert [move.apply(early_axis, 5399) for move in incoming_hit_moves(early_axis, trace)] == [
        ((386,), *axis[1:])
    ]


def test_burst_avoids_only_matching_enemy_armor_windows():
    from PcrTimelineTester.cycle import burst_moves, common_burst_moves

    axis = ((300,), (), (), (), (), (900,))
    hit = dict(SourceUnitId=1, TargetUnitId=900, DamageTypeName="MGC", Damage=100,
               Frame=335, SkillId=11, ActionId=1)
    armor = dict(IsBuff=True, SourceUnitId=900, TargetUnitId=900, Value=100,
                 BuffParamKindName="MAGIC_DEF", StartFrame=330, EndFrame=350)
    stats = dict(UBTime=axis[:5], TpChangeEvents=[], HitTraceEvents=[hit], BuffDebuffEvents=[armor],
                 SkillExecEvents=[dict(UnitId=1, SkillId=11, StartFrame=300, EndFrame=340)])
    units, enemies = [1, 2, 3, 4, 5], [{"unitId": 900}]
    trace = Trace(stats, units, enemies)
    assert {move.new for move in burst_moves(axis, trace)} == {294, 316}
    assert any(move.new == 294 for move in common_burst_moves(axis, [trace, trace]))

    physical_armor = dict(armor, BuffParamKindName="DEF")
    trace = Trace(dict(stats, BuffDebuffEvents=[physical_armor]), units, enemies)
    assert burst_moves(axis, trace) == []
    assert common_burst_moves(axis, [trace, trace]) == []


def test_timing_review_requires_each_seed_to_pass_and_trims_disconnected_offsets():
    from PcrTimelineTester.cycle import CycleClient

    class Reviews:
        seeds = (666, 667)
        batch_size = 4

        def request_for(self, axis, seed):
            return axis, seed

        def _post_cached(self, requests):
            return requests

        def _outcome(self, row, seed, index):
            axis, _ = row
            score = 90 if seed == 667 and axis[0][0] in (298, 302) else 100
            return BattleOutcome(metric=score, damage=score, battle_frames=5399,
                                 result=2, seed=seed, ub_frames=(axis[0][:1], *axis[1:5]))

    results = CycleClient.timing_review(Reviews(), ((300, 500), (310,), (), (), (), (900,)),
                                        5399, 3, lambda: False)
    assert [(len(row["operations"]), row["min_offset"], row["max_offset"]) for row in results] == [
        (1, -1, 1), (1, -3, 3), (2, -1, 1), (2, -1, 1)
    ]


class Battles:
    def __init__(self, units):
        self.units = units
        self.battles = 0
        self.cut = None

    def openings(self, boss):
        return [("XXXXX", ((300,), (400,), (), (), ()))]

    def evaluate(self, axes):
        results = []
        for axis in axes:
            self.battles += 1
            shifted = tuple(axis[0]) == (301,)
            extra = shifted and 480 in axis[1]
            score = 140 if extra else 85 if shifted else 100 if tuple(axis[0]) == (300,) else 10
            results.append(BattleOutcome(metric=score, damage=score, battle_frames=5399, result=2,
                                         seed=666, ub_frames=tuple(map(tuple, axis[:5]))))
        if self.cut:
            self.cut()
        return results

    def trace(self, axis, units, duration):
        self.battles += 1
        events = []
        if tuple(axis[0]) == (301,):
            events.append(dict(Frame=480, SourceUnitId=units[0], TargetUnitId=units[1],
                               TargetLaneIndex=1, CrossedReady=True, EnergyBefore=850, EnergyAfter=1000,
                               EnergyCap=1000, IsIncrease=True, OverflowDelta=0))
        return Trace(dict(UBTime=axis[:5], TpChangeEvents=events,
                          HitTraceEvents=[dict(Frame=300, SourceUnitId=units[0], Damage=10)]), units)

    def verify_export(self, exported, settings):
        return self.evaluate([exported.frames])[0]

    def close(self):
        pass


def test_losing_first_step_then_extra_ub_wins_and_reloads(tmp_path):
    save = make_save(tmp_path, BASE)
    job = CycleSession(save, CycleSettings(depth=2,width=4), tmp_path/'run',
                       client=Battles(save.unit_ids), log=lambda _:None)
    assert job.run() == 0
    assert job.summary["baseline"] == 100 and job.summary["final"] == 140
    assert job.summary["ub_after"] == (1,2,0,0,0)
    assert list(modes.get("cycle").read_save(job.workbook).frames[-1]) == [500]


def test_cancel_resumes_complete_frontier(tmp_path):
    save = make_save(tmp_path, BASE)
    folder = tmp_path/'run'
    client = Battles(save.unit_ids)
    settings = CycleSettings(depth=3)
    def log(line):
        if line.startswith("第 1 层测试"):
            run.cancel()
    run = CycleSession(save,settings,folder,client=client,log=log)
    assert run.run() == 130
    assert (folder / "停止时最高结果.xlsx").is_file()
    saved = json.loads((folder/'state.json').read_text('utf8'))
    resumed = CycleSession(save,settings,folder,client=Battles(save.unit_ids),resume_state=saved,log=lambda _:None)
    assert resumed.run() == 0
    assert resumed.summary["final"] == 140


def test_unrepeatable_batch_record_is_discarded_before_logging(tmp_path):
    class InflatedBatch(Battles):
        def evaluate(self, axes):
            results = super().evaluate(axes)
            return [replace(out, metric=999) if len(axes) > 1 and tuple(axis[0]) == (301,) else out
                    for axis, out in zip(axes, results)]

    save = make_save(tmp_path, BASE)
    logs = []
    session = CycleSession(save, CycleSettings(depth=1), tmp_path/"run",
                           client=InflatedBatch(save.unit_ids), log=logs.append)
    assert session.run() == 0
    assert any("搜索 999" in line for line in logs)
    assert not any("评分新高 999" in line for line in logs)
    assert session.summary["final"] == 100


def test_verified_expected_gain_with_flat_actual_is_labelled(tmp_path):
    class FlatActual(Battles):
        def evaluate(self, axes):
            return [replace(out, damage=88, first_expected=out.metric) for out in super().evaluate(axes)]

    save = make_save(tmp_path, BASE)
    logs = []
    session = CycleSession(save, CycleSettings(depth=2), tmp_path/"run",
                           client=FlatActual(save.unit_ids), log=logs.append)
    assert session.run() == 0
    assert any("评分新高 140" in line and "实伤 88（与基线持平）" in line for line in logs)
    assert session.summary["baseline_actual_damage"] == session.summary["final_actual_damage"] == 88


def test_interrupted_layer_keeps_confirmed_best(tmp_path):
    import pytest
    from PcrTimelineTester.client import TuneError
    save = make_save(tmp_path, BASE)
    def log(line):
        if "复核后整场评分新高" in line:
            raise RuntimeError("搜索中断")
    session = CycleSession(save, CycleSettings(depth=2, width=4), tmp_path/"run",
                           client=Battles(save.unit_ids), log=log)
    with pytest.raises(TuneError, match="异常时最高结果"):
        session.run()
    result = modes.get("cycle").read_save(session.workbook)
    assert result.raw["totalDamage"] == 140
    assert tuple(map(tuple, result.frames)) == session.job.best.axis
    replay, = Battles(save.unit_ids).evaluate([result.frames])
    assert replay.metric == session.summary["candidate_metric"] == 140


def test_empty_team_workbook_can_seed_from_actual_auto_frames(tmp_path):
    from conftest import timeline_raw, write_save
    raw = timeline_raw([[] for _ in range(5)])
    save = modes.get("cycle").read_save(write_save(tmp_path/"无轴.xlsx",raw))
    job = CycleSession(save,CycleSettings(depth=1),tmp_path/"起轴",client=Battles(save.unit_ids),log=lambda _:None)
    assert job.run() == 0
    assert job.job.baseline.path == ("XXXXX 开场转为手动帧轴",)


def test_mismatched_replay_never_publishes_result(tmp_path):
    import pytest
    from PcrTimelineTester.client import TuneError
    save = make_save(tmp_path,BASE)
    client=Battles(save.unit_ids)
    def mismatch(line):
        if line.startswith("第 1 层测试"):
            evaluate=client.evaluate
            client.evaluate=lambda axes:[replace(out,metric=0) for out in evaluate(axes)]
    run = CycleSession(save,CycleSettings(depth=1),tmp_path/"run",client=client,log=mismatch)
    with pytest.raises(TuneError,match="复核"):
        run.run()
    assert not (run.run_dir / "循环搜索结果.xlsx").exists()
    candidate = modes.get("cycle").read_save(run.run_dir / "复核失败-最后候选.xlsx")
    assert tuple(map(tuple, candidate.frames)) == run.job.best.axis
    assert json.loads((run.run_dir / "state.json").read_text("utf8"))["best"]
    assert run.summary["status"] == "verification_failed"



def test_subsequent_replay_can_add_another_ub(tmp_path):
    class Repeat(Battles):
        def trace(self, axis, units, duration):
            t = super().trace(axis, units, duration)
            if 480 in axis[1]:
                t.ready = (t.ready[0], (480, 650), *t.ready[2:])
            return t

        def evaluate(self, axes):
            scores = super().evaluate(axes)
            return [replace(score, metric=160, damage=160) if 650 in axis[1] and score.metric == 140 else score
                    for axis, score in zip(axes, scores)]

    save = make_save(tmp_path, BASE)
    session = CycleSession(save, CycleSettings(depth=3), tmp_path/"连续补刀",
                           client=Repeat(save.unit_ids), log=lambda _: None)
    assert session.run() == 0
    assert session.summary["ub_after"] == (1, 3, 0, 0, 0)
    assert session.summary["final"] == 160


def test_removing_a_ub_can_be_the_best_score(tmp_path):
    class Skip(Battles):
        def evaluate(self, axes):
            scores = super().evaluate(axes)
            return [replace(score, metric=180, damage=180) if not axis[0] else score
                    for axis, score in zip(axes, scores)]
    save = make_save(tmp_path, BASE)
    session = CycleSession(save,CycleSettings(depth=1),tmp_path/"少开",
                           client=Skip(save.unit_ids),log=lambda _:None)
    assert session.run() == 0
    assert session.summary["ub_after"] == (0, 1, 0, 0, 0)
    assert session.summary["final"] == 180


def test_polish_can_gain_when_two_independent_one_frame_edits_are_flat(tmp_path):
    class Linked(Battles):
        def evaluate(self, axes):
            results = super().evaluate(axes)
            return [replace(r, metric=120, damage=120) if tuple(a[0]) == (299,) and tuple(a[1]) == (399,)
                    else replace(r, metric=100, damage=100) for a, r in zip(axes, results)]

    save = make_save(tmp_path, BASE)
    settings = CycleSettings(depth=1, width=1, polish_stalls=2, candidates=64)
    session = CycleSession(save, settings, tmp_path/"联动", client=Linked(save.unit_ids), log=lambda _: None)
    assert session.run() == 0
    assert session.summary["final"] == 120
    assert session.job.history[0]["damage"] == 120
    assert [r["gain"] for r in session.summary["polish_history"]] == [0, 0]


def test_zero_depth_polishes_the_imported_axis_and_verifies_export(tmp_path):
    class PolishOnly(Battles):
        def openings(self, boss):
            raise AssertionError("应直接精调载入的帧轴")

        def evaluate(self, axes):
            outcomes = super().evaluate(axes)
            return [replace(out, metric=130, damage=130) if tuple(axis[0]) == (301,) else
                    replace(out, metric=100, damage=100) for axis, out in zip(axes, outcomes)]

    save = make_save(tmp_path, BASE)
    spec = modes.get("cycle")
    settings = spec.from_values({"depth": 0, "polish_stalls": 1, "review_seeds": 0}, save)
    session = spec.open_session(save, settings, tmp_path / "精调", client=PolishOnly(save.unit_ids),
                                log=lambda _: None)
    assert session.run() == 0
    assert session.job.history == []
    assert [row["gain"] for row in session.summary["polish_history"]] == [30, 0]
    assert spec.read_save(session.workbook).frames == [[301], *BASE[1:]]


def test_full_interval_sweep_tests_legal_frames_and_accepts_replayed_gain(tmp_path):
    from PcrTimelineTester.cycle import Branch

    class SweepClient(Battles):
        def evaluate(self, axes):
            outcomes = []
            for axis in axes:
                self.battles += 1
                score = 150 if axis[0] == (390,) else 100
                outcomes.append(BattleOutcome(metric=score, damage=score, battle_frames=599, result=2,
                                              seed=666, ub_frames=tuple(map(tuple, axis[:5]))))
            return outcomes

    save = make_save(tmp_path, [[300], [], [], [], [], [500]])
    client = SweepClient(save.unit_ids)
    session = CycleSession(save, CycleSettings(battle_time=10, sweep_step=100), tmp_path / "全区间扫描",
                           client=client, log=lambda _: None)
    job = session.job
    baseline = Branch(((300,), (), (), (), (), (500,)), 100, (1, 0, 0, 0, 0), ("原轴",), 100, 100)
    job.best = job.baseline = baseline
    job._full_interval_sweep(599)
    assert job.best.axis[0] == (390,)
    assert job.best.metric == 150


def test_polish_generates_three_way_permutations_with_boss_row_preserved():
    from PcrTimelineTester.cycle import polish_moves
    axis = ((500,), (500.001,), (500.002,), (), (), (900,))
    trace = Trace({"UBTime": axis[:5], "TpChangeEvents": []}, list(range(5)))
    found = polish_moves(axis, trace, 5399, 64, 0)
    assert ((500.002,), (500,), (500.001,), (), (), (900,)) in found


def test_window_order_moves_reorders_three_roles_inside_a_short_window():
    from PcrTimelineTester.cycle import window_order_moves

    axis = ((500,), (504,), (509,), (), (), (900,))
    found = window_order_moves(axis, 5399, 64)
    assert ((509,), (500,), (504,), (), (), (900,)) in found
    assert any(move.kind == "重排" for move in found.values())


def test_segment_rescan_moves_cover_adjacent_frames_and_event_boundaries():
    from PcrTimelineTester.cycle import Trace, segment_rescan_moves

    axis = ((300,), (500,), (), (), (), (900,))
    parent = ((280,), *axis[1:])
    trace = Trace({
        "UBTime": axis[:5],
        "TpChangeEvents": [],
        "SkillExecEvents": [dict(UnitId=1, StartFrame=305, EndFrame=320)],
    }, [1, 2, 3, 4, 5])
    found = dict(segment_rescan_moves(axis, parent, trace, 5399))
    assert ((299,), *axis[1:]) in found
    assert ((301,), *axis[1:]) in found
    assert ((305,), *axis[1:]) in found
    assert all(candidate[1:] == axis[1:] for candidate in found)


def test_phase_segment_moves_shift_multiple_lanes_from_a_shared_cut():
    from PcrTimelineTester.cycle import phase_segment_moves

    axis = ((100, 300, 500), (200, 400, 600), (250, 450), (), (), (900,))
    found = [move.apply(axis, 5399) for move in phase_segment_moves(axis, 5399, 1500)]

    assert ((100, 301, 501), (200, 401, 601), (250, 450), (), (), (900,)) in found
    assert all(candidate[5] == (900,) for candidate in found)


def test_phase_segment_moves_keep_nonmonotonic_shifts_out():
    from PcrTimelineTester.cycle import phase_segment_moves

    axis = ((100, 300, 301), (200, 400), (), (), (), (900,))
    found = [move.apply(axis, 5399) for move in phase_segment_moves(axis, 5399, 100)]

    assert all(candidate is None or all(
        left < right for lane in candidate[:5] for left, right in zip(lane, lane[1:])
    ) for candidate in found)


def test_evolution_moves_mutate_multiple_inputs_deterministically():
    from random import Random
    from PcrTimelineTester.cycle import evolution_moves

    axis = ((300, 500), (400, 600), (450,), (), (), (900,))
    trace = Trace({
        "UBTime": ((310, 510), (410, 610), (460,), (), ()),
        "TpChangeEvents": [],
    }, list(range(5)))

    first = list(evolution_moves(axis, trace, 5399, 8, Random(7)))
    second = list(evolution_moves(axis, trace, 5399, 8, Random(7)))

    assert first == second
    assert first
    assert all(2 <= len(move.edits) <= 4 for move in first)
    candidates = [move.apply(axis, 5399) for move in first]
    assert all(candidate is not None and candidate != axis for candidate in candidates)
    assert len(set(candidates)) == len(candidates)
    assert all(all(left < right for left, right in zip(lane, lane[1:]))
               for candidate in candidates for lane in candidate[:5])


def test_layer_verifies_gain_from_segment_rescan(tmp_path, monkeypatch):
    from PcrTimelineTester import cycle

    save = make_save(tmp_path, BASE)
    segment = cycle.GroupMove((
        cycle.Suffix(0, 300, (320,), "交叉"),
        cycle.Suffix(1, 400, (420,), "交叉"),
    ), "换段")
    monkeypatch.setattr(cycle, "moves", lambda axis, trace, end, *args: {
        segment.apply(axis, end): segment,
    })
    monkeypatch.setattr(cycle, "polish_moves", lambda *args: {})
    monkeypatch.setattr(cycle, "locus_moves", lambda *args: {})
    monkeypatch.setattr(cycle, "interval_moves", lambda *args: ())

    class SegmentBattles(Battles):
        def evaluate(self, axes):
            outcomes = super().evaluate(axes)
            for n, axis in enumerate(axes):
                score = 130 if tuple(axis[0]) == (319,) and tuple(axis[1]) == (420,) else 100
                outcomes[n] = replace(outcomes[n], metric=score, damage=score)
            return outcomes

    session = CycleSession(save, CycleSettings(depth=1, width=1), tmp_path / "复扫",
                           client=SegmentBattles(save.unit_ids), log=lambda _: None)
    assert session.run() == 0
    assert session.summary["baseline"] == 100
    assert session.summary["final"] == 130
    assert "分段交叉后逐帧复扫" in session.job.best.path[-1]
    assert modes.get("cycle").read_save(session.workbook).frames[-1] == [500]


def test_layer_rescans_a_changed_ub_together_with_an_unchanged_teammate(tmp_path, monkeypatch):
    from PcrTimelineTester import cycle

    base = [[300.001], [400.002], [460], [], [], [900]]
    save = make_save(tmp_path, base)
    segment = cycle.GroupMove((
        cycle.Suffix(0, 300, (320.001,), "交叉"),
        cycle.Suffix(2, 460, (465,), "交叉"),
    ), "换段")
    monkeypatch.setattr(cycle, "moves", lambda axis, trace, end, *args: {
        segment.apply(axis, end): segment,
    })
    monkeypatch.setattr(cycle, "polish_moves", lambda *args: {})
    monkeypatch.setattr(cycle, "locus_moves", lambda *args: {})
    monkeypatch.setattr(cycle, "interval_moves", lambda *args: ())

    target = ((319.001,), (401.002,), (465,), (), (), (900,))

    class SegmentBattles(Battles):
        def evaluate(self, axes):
            results = super().evaluate(axes)
            for n, axis in enumerate(axes):
                played = tuple(map(tuple, axis))
                score = 130 if played == target else 100 if played == tuple(map(tuple, base)) else 90
                results[n] = replace(results[n], metric=score, damage=score)
            return results

    # 两个复扫名额，第二个就应覆盖双人联动。
    session = CycleSession(save, CycleSettings(depth=1, width=1, candidates=32),
                           tmp_path / "联动复扫", client=SegmentBattles(save.unit_ids), log=lambda _: None)
    assert session.run() == 0
    assert session.summary["final"] == 130
    assert "换段后联动复扫" in session.job.best.path[-1]
    assert tuple(map(tuple, modes.get("cycle").read_save(session.workbook).frames)) == target


def test_layer_keeps_losing_phase_branch_for_the_next_cycle(tmp_path, monkeypatch):
    from PcrTimelineTester import cycle

    save = make_save(tmp_path, BASE)
    phase = cycle.GroupMove((
        cycle.Move("相位", 0, 300, 301, "循环相位"),
        cycle.Move("相位", 1, 400, 401, "循环相位"),
    ), "相位换段")
    monkeypatch.setattr(cycle, "moves", lambda axis, trace, end, *args: {
        phase.apply(axis, end): phase,
    })
    monkeypatch.setattr(cycle, "polish_moves", lambda *args: {})
    monkeypatch.setattr(cycle, "locus_moves", lambda *args: {})
    monkeypatch.setattr(cycle, "interval_moves", lambda *args: ())

    class PhaseBattles(Battles):
        def evaluate(self, axes):
            results = super().evaluate(axes)
            return [replace(out, metric=90, damage=90)
                    if tuple(axis[0]) == (301,) and tuple(axis[1]) == (401,) else out
                    for axis, out in zip(axes, results)]

    session = CycleSession(save, CycleSettings(depth=1, width=4), tmp_path / "低分相位",
                           client=PhaseBattles(save.unit_ids), log=lambda _: None)
    assert session.run() == 0
    assert session.summary["final"] == 100
    assert any(branch.axis[:2] == ((301,), (401,)) for branch in session.job.frontier)


def test_burst_requires_matching_target_and_damage_type():
    from PcrTimelineTester.cycle import burst_moves
    units = list(range(1, 6))
    axis = ((201,), (310,), (), (), (), (500,))
    buff = dict(IsBuff=False, BuffParamKindName="MAGIC_DEF", SourceUnitId=1,
                TargetUnitId=100, StartFrame=205, EndFrame=309, Value=-42)
    hit = dict(Frame=311, SourceUnitId=2, TargetUnitId=100, Damage=42, DamageTypeName="MGC")
    stats = dict(UBTime=axis[:5], TpChangeEvents=[], BuffDebuffEvents=[buff], HitTraceEvents=[hit])
    assert len(burst_moves(axis, Trace(stats, units))) == 3
    for change in (dict(TargetUnitId=101), dict(DamageTypeName="ATK")):
        assert not burst_moves(axis, Trace(dict(stats, HitTraceEvents=[dict(hit, **change)]), units))


def test_burst_targets_hits_just_before_defense_window():
    from PcrTimelineTester.cycle import GroupMove, burst_moves

    units = list(range(1, 6))
    axis = ((200.001,), (295,), (), (), (), (500,))
    defense = dict(IsBuff=False, BuffParamKindName="MAGIC_DEF", SourceUnitId=2,
                   TargetUnitId=100, StartFrame=300, EndFrame=400, Value=-42)
    hit = dict(Frame=295, SourceUnitId=1, TargetUnitId=100, Damage=1000, DamageTypeName="MGC")
    found = burst_moves(axis, Trace({"UBTime": axis[:5], "TpChangeEvents": [],
                                    "BuffDebuffEvents": [defense], "HitTraceEvents": [hit]}, units))

    axes = {move.apply(axis, 5399): move for move in found}
    assert ((206.001,), *axis[1:]) in axes
    assert (axis[0], (289,), *axis[2:]) in axes
    assert isinstance(axes[((203.001,), (292,), *axis[2:])], GroupMove)


def test_burst_ignores_out_of_window_pre_defense_hits():
    from PcrTimelineTester.cycle import burst_moves

    units = list(range(1, 6))
    axis = ((200,), (295,), (), (), (), (500,))
    defense = dict(IsBuff=False, BuffParamKindName="MAGIC_DEF", SourceUnitId=2,
                   TargetUnitId=100, StartFrame=300, EndFrame=400, Value=-42)
    hit = dict(Frame=209, SourceUnitId=1, TargetUnitId=100, Damage=1000, DamageTypeName="MGC")
    stats = {"UBTime": axis[:5], "TpChangeEvents": [], "BuffDebuffEvents": [defense],
             "HitTraceEvents": [hit]}

    assert burst_moves(axis, Trace(stats, units)) == []


def test_burst_matches_active_attack_buff_to_recipient_and_damage_type():
    from PcrTimelineTester.cycle import burst_moves

    units = list(range(1, 6))
    axis = ((250,), (295,), (290,), (), (), (500,))
    buff = dict(IsBuff=True, BuffParamKindName="MAGIC_STR", SourceUnitId=2,
                TargetUnitId=1, StartFrame=300, EndFrame=-1, Value=42)
    hit = dict(Frame=295, SourceUnitId=1, TargetUnitId=100, Damage=1000, DamageTypeName="MGC")
    stats = dict(UBTime=axis[:5], TpChangeEvents=[], BuffDebuffEvents=[buff])
    assert len(burst_moves(axis, Trace(dict(stats, HitTraceEvents=[hit]), units))) == 3
    for change in (dict(SourceUnitId=3), dict(DamageTypeName="ATK"), dict(TargetUnitId=2)):
        trace = Trace(dict(stats, HitTraceEvents=[dict(hit, **change)]), units)
        assert burst_moves(axis, trace) == []


def test_polish_only_finds_gap_split_across_attacker_and_support(tmp_path):
    save = make_save(tmp_path, BASE)
    target = ((306,), (394,), *map(tuple, BASE[2:]))

    class WindowBattles(Battles):
        def trace(self, axis, units, duration):
            return Trace(dict(
                UBTime=axis[:5], TpChangeEvents=[],
                BuffDebuffEvents=[dict(IsBuff=True, BuffParamKindName="ATK",
                                       SourceUnitId=units[1], TargetUnitId=units[0], Value=120,
                                       StartFrame=410, EndFrame=550)],
                HitTraceEvents=[dict(Frame=399, SourceUnitId=units[0], TargetUnitId=999,
                                     Damage=100, DamageTypeName="ATK")],
            ), units)

        def evaluate(self, axes):
            outcomes = super().evaluate(axes)
            return [replace(outcome, metric=130, damage=130)
                    if tuple(map(tuple, axis)) == target else
                    replace(outcome, metric=100, damage=100)
                    for axis, outcome in zip(axes, outcomes, strict=True)]

    session = CycleSession(save, CycleSettings(depth=0, polish_stalls=1), tmp_path / "覆盖联动",
                           client=WindowBattles(save.unit_ids), log=lambda _: None)
    assert session.run() == 0
    assert session.summary["final"] == 130
    assert "增伤窗口" in session.job.best.path[-1]
    assert tuple(map(tuple, modes.get("cycle").read_save(session.workbook).frames)) == target


def test_locus_moves_scans_local_offsets_and_party_buff_edges():
    from PcrTimelineTester.cycle import locus_moves
    units = list(range(1, 6))
    axis = ((300.001,), (500,), (), (), (), (900,))
    stats = dict(
        UBTime=axis[:5],
        TpChangeEvents=[],
        SkillExecEvents=[dict(UnitId=units[1], StartFrame=298, EndFrame=300)],
        BuffDebuffEvents=[dict(SourceUnitId=units[1], TargetUnitId=units[0],
                               StartFrame=280, EndFrame=300)],
    )
    found = locus_moves(axis, Trace(stats, units), 5399, 64)
    assert ((299.001,), (500,), (), (), (), (900,)) in found
    assert any("事件边界" in move.reason for move in found.values())


def test_locus_moves_reserves_candidates_for_neighboring_team_actions():
    from PcrTimelineTester.cycle import GroupMove, locus_moves
    axis = ((300,), (305,), (), (), (), (900,))
    trace = Trace({"UBTime": axis[:5], "TpChangeEvents": []}, list(range(5)))
    found = locus_moves(axis, trace, 5399, 100)
    assert any(isinstance(move, GroupMove) and len(move.edits) == 2 for move in found.values())


def test_combinations_preserve_disjoint_edits_and_boss_lane():
    from PcrTimelineTester.cycle import Branch, combined_axes
    parent = Branch(((300, 400), (), (), (), (), (800,)), 100, (), ("原轴",))
    a = replace(parent, axis=((299, 400), *parent.axis[1:]), path=("提前第一刀",))
    b = replace(parent, axis=((300, 401), *parent.axis[1:]), path=("推迟第二刀",))
    c = replace(parent, axis=((298, 400), *parent.axis[1:]), path=("同刀冲突",))
    assert list(combined_axes(parent, [a, b], 1))[0][0] == ((299, 401), *parent.axis[1:])
    assert not list(combined_axes(parent, [a, c], 1))
