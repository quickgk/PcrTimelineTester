"""故障注入：回读工作簿，核对异常前的候选、首种子伤害和续跑状态。"""
import json
from dataclasses import replace

import pytest
from conftest import FakeClient, make_save
from PcrTimelineTester import recovery
from PcrTimelineTester.client import TuneError
from PcrTimelineTester.job import JobSettings
from PcrTimelineTester.roster import TeamEvaluator, RosterSettings
from PcrTimelineTester.savefile import read_save
from PcrTimelineTester.search import SearchSettings
from PcrTimelineTester.session import TuneSession, RosterSession, ZeroSession
from PcrTimelineTester.zero import ZeroScore, ZeroSettings


ROWS = [[470], [500], [600], [700], [800], [900]]


def offline(*args):
    raise ConnectionError("模拟中断")


def test_frame_recovery_survives_two_interruptions(tmp_path):
    save = make_save(tmp_path, ROWS)
    client = FakeClient(lambda rows: 800000 - abs(rows[0][0] - 475) * 100)
    settings = JobSettings(items=frozenset({(1, 1)}))
    search = SearchSettings(step=5, max_offset=20)
    session = TuneSession(save, settings, search, tmp_path / "run", client=client)
    evaluate = client.evaluate
    def probe(axes):
        if client.battles > 1:
            offline()
        return [replace(o, damage=o.damage - 13000, first_expected=o.metric + 9000) for o in evaluate(axes)]
    client.evaluate = probe
    with pytest.raises(TuneError, match="模拟中断"):
        session.run()
    best = max(client.tables, key=client._metric)
    assert best != ROWS
    result = read_save(session.workbook)
    assert result.frames == best
    assert result.raw["totalDamage"] == client._metric(best) - 13000
    assert result.raw["exceptDamage"] == (client._metric(best) + 9000) // 10000
    first_path = session.workbook
    state = json.loads((session.run_dir / "state.json").read_text("utf8"))
    session = TuneSession(save, settings, search, session.run_dir, client=client, resume_state=state)
    with pytest.raises(TuneError, match="模拟中断"):
        session.run()
    assert session.workbook != first_path and first_path.exists()
    assert read_save(session.workbook).frames == best
    assert read_save(session.workbook).raw["totalDamage"] == result.raw["totalDamage"]


def test_no_score_copies_original_and_workbook_error_keeps_state(tmp_path, monkeypatch):
    save = make_save(tmp_path, ROWS)
    client = FakeClient(lambda _: 99000)
    session = TuneSession(save, JobSettings(), SearchSettings(), tmp_path / "run", client=client)
    client.evaluate = offline
    with pytest.raises(TuneError, match="异常时原始轴"):
        session.run()
    assert session.workbook.read_bytes() == save.path.read_bytes()
    assert session.summary["candidate_metric"] is None

    session.job._remember(ROWS, FakeClient(lambda _: 73).evaluate([ROWS])[0])
    monkeypatch.setattr(recovery, "write_tuned_save", offline)
    with pytest.raises(TuneError, match="恢复表保存失败") as failure:
        session.run()
    assert isinstance(failure.value.__cause__, ConnectionError)
    state = json.loads((session.run_dir / "state.json").read_text("utf8"))
    assert state["highest_axis"]["metric"] == 73
    assert not (session.run_dir / "异常时最高结果.xlsx").exists()


def test_roster_recovers_changed_team_gear_and_first_seed_without_replay(tmp_path):
    save = make_save(tmp_path, ROWS)
    save.enemy_ids = [401911401]
    team = (1007, 1002, 1003, 1004, 1005)
    settings = RosterSettings(pool=team, samples=2, every_combo=False)
    with TeamEvaluator(save, settings) as engine:
        def simulate(requests):
            replies = []
            for body in requests:
                seed = body["Settings"]["RandomSeed"]
                players = [dict(p, level=124, exEquip=[42, 43, 44]) for p in body["PlayerList"]]
                replies.append(dict(Success=True, CurrentSeed=seed, PlayerList=list(reversed(players)),
                                    Stats=dict(TotalDamage=seed * 10, UBTime=ROWS),
                                    OnceResult=dict(exceptDamage=20000 if seed == settings.seed else 60000)))
            return replies
        engine._fetch = simulate
        session = RosterSession(save, settings, tmp_path / "run", evaluator=engine)
        def run():
            score, = engine.evaluate([team])
            assert score.damage == 40000
            engine._fetch = offline
            offline()
        session.job.run = run
        with pytest.raises(TuneError, match="异常时最高结果"):
            session.run()
        result = read_save(session.workbook)
        assert set(result.unit_ids) == set(team)
        assert result.frames == ROWS and result.raw["totalDamage"] == settings.seed * 10
        assert result.raw["exceptDamage"] == 2
        assert all(p["exEquip"] == [42, 43, 44] and p["level"] == 124 for p in result.players)
        assert session.summary["candidate_metric"] == 40000


def test_zero_recovers_scored_lanes_in_workbook_order_with_boss(tmp_path):
    save = make_save(tmp_path, ROWS)
    session = ZeroSession(save, ZeroSettings(), tmp_path / "run")
    try:
        job = session.job
        job.units = tuple(reversed(save.unit_ids))
        score = ZeroScore(90000, 5300, 2, ((True,),) * 5, lanes=tuple(map(tuple, ROWS)),
                          steps=("队友 UB 中 SET",), first_damage=52000, first_expected=73000)
        job.anchor_best = score
        job.best = replace(score, damage=80000)
        job.run = offline
        with pytest.raises(TuneError, match="异常时最高结果"):
            session.run()
        result = read_save(session.workbook)
        assert result.frames == list(reversed(ROWS[:5])) + ROWS[5:]
        assert not result.group["useAutoMode"] and result.raw["exceptDamage"] == 7
        assert result.raw["totalDamage"] == 52000 and session.summary["candidate_metric"] == 90000
    finally:
        session.close()
