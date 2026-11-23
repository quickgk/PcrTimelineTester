from __future__ import annotations

from types import SimpleNamespace

import pytest

from PcrTimelineTester import bootstrap
from PcrTimelineTester.client import BattleOutcome
from PcrTimelineTester.ga import evaluator as ga_evaluator
from PcrTimelineTester.ga.semantics import SemanSequenceType

from conftest import make_save


class ReplayClient:
    instances = []

    def __init__(self, *, context, **kwargs):
        self.context = context
        self.kwargs = kwargs
        self.frames = None
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def evaluate_one(self, frames):
        self.frames = frames
        return BattleOutcome(
            metric=900.0,
            damage=900,
            battle_frames=5400,
            result=0,
            seed=666,
            ub_frames=((11.0,), (22.0,), (33.0,), (44.0,), (55.0,)),
            unit_ids=(1001, 1002, 1003, 1004, 1005),
        )


def test_materialize_saved_modes_replays_once_then_replaces_axis(tmp_path, five_rows, monkeypatch):
    ReplayClient.instances.clear()
    monkeypatch.setattr(bootstrap, "SimulatorClient", ReplayClient)
    save = make_save(tmp_path, five_rows)
    save.group.update(useAutoMode=True, useSetMode=True)
    logs = []

    changed = bootstrap.materialize_saved_modes(
        save, endpoint="http://127.0.0.1:8182/simulate", battle_time=85,
        seed=666, log=logs.append,
    )

    assert changed is True
    assert len(ReplayClient.instances) == 1
    replay = ReplayClient.instances[0]
    assert replay.context["IsAutoMode"] is True
    assert replay.context["IsSetMode"] is True
    assert replay.context["BattleTime"] == 85
    assert save.frames == [[11.0], [22.0], [33.0], [44.0], [55.0]]
    assert save.group["UBExecTimeData"] == save.frames
    assert save.group["useAutoMode"] is False
    assert save.group["useSetMode"] is False
    assert save.group["SemanUBExecTimeData"] == [[], [], [], [], []]
    assert any("之后请求关闭 AUTO/SET" in line for line in logs)


def test_materialize_saved_modes_skips_disabled_axis(tmp_path, five_rows, monkeypatch):
    ReplayClient.instances.clear()
    monkeypatch.setattr(bootstrap, "SimulatorClient", ReplayClient)
    save = make_save(tmp_path, five_rows)

    assert bootstrap.materialize_saved_modes(save, log=lambda _: None) is False
    assert ReplayClient.instances == []


def test_materialize_saved_modes_does_not_repeat_on_resume(tmp_path, five_rows, monkeypatch):
    ReplayClient.instances.clear()
    monkeypatch.setattr(bootstrap, "SimulatorClient", ReplayClient)
    save = make_save(tmp_path, five_rows)
    save.group.update(useAutoMode=True, useSetMode=True)

    assert bootstrap.materialize_saved_modes(save, resume=True, log=lambda _: None) is False
    assert ReplayClient.instances == []
    assert save.group["useAutoMode"] is False
    assert save.group["useSetMode"] is False


class SemanticReplay:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def replay_with_details(self, lanes, roles, *, auto, set_mode, calc_stats):
        self.lanes = lanes
        self.roles = roles
        self.auto = auto
        self.set_mode = set_mode
        self.calc_stats = calc_stats
        frames = [[11.0], [22.0], [3335.0], [44.0], [55.0]]
        response = {"Stats": {"HitTraceEvents": []}}
        return SimpleNamespace(actual_damage=900), frames, response


def test_materialize_semantic_mode_replays_semantics_and_replaces_player_frames(
    tmp_path, five_rows, monkeypatch,
):
    SemanticReplay.instances.clear()
    monkeypatch.setattr(ga_evaluator, "GaEvaluator", SemanticReplay)
    save = make_save(tmp_path, five_rows, semantic=[[1], [2], [3], [4], [5]])
    save.frames[2].append(3335.001)
    save.frames.append([1676.0, 3335.0])
    save.group.update(useAutoMode=True, useSetMode=False)
    logs = []

    changed = bootstrap.materialize_saved_modes(
        save, endpoint="http://127.0.0.1:8182/simulate", battle_time=85,
        seed=666, log=logs.append,
    )

    assert changed is True
    assert len(SemanticReplay.instances) == 1
    replay = SemanticReplay.instances[0]
    assert replay.kwargs["context"]["BattleTime"] == 85
    assert replay.kwargs["profile"].sequence_type is SemanSequenceType.LANES
    assert replay.lanes == ((1,), (2,), (3,), (4,), (5,))
    assert replay.roles is None
    assert replay.auto is True and replay.set_mode is False
    assert replay.calc_stats == 511
    assert save.frames == [[11.0], [22.0], [3335.001], [44.0], [55.0], [1676.0, 3335.0]]
    assert save.group["UBExecTimeData"] == save.frames
    assert save.raw["UBExecTime"] == save.frames
    assert save.semantic == []
    assert save.group["SemanUBExecTimeData"] == [[], [], [], [], []]
    assert save.group["useSemanMode"] is False
    assert save.group["useAutoMode"] is False
    assert any("按原语义轴回放" in line for line in logs)


def test_semantic_mode_without_semantic_axis_fails_before_frame_replay(
    tmp_path, five_rows, monkeypatch,
):
    ReplayClient.instances.clear()
    monkeypatch.setattr(bootstrap, "SimulatorClient", ReplayClient)
    save = make_save(tmp_path, five_rows)
    save.group["useSemanMode"] = True

    with pytest.raises(bootstrap.TuneError, match="没有有效的五行语义轴"):
        bootstrap.materialize_saved_modes(save, log=lambda _: None)

    assert ReplayClient.instances == []


def test_semantic_mode_is_not_materialized_for_semantic_search(tmp_path, five_rows, monkeypatch):
    SemanticReplay.instances.clear()
    monkeypatch.setattr(ga_evaluator, "GaEvaluator", SemanticReplay)
    save = make_save(tmp_path, five_rows, semantic=[[1], [2], [3], [4], [5]])

    assert bootstrap.materialize_saved_modes(
        save, require_frames=False, log=lambda _: None,
    ) is False
    assert SemanticReplay.instances == []
    assert save.group["useSemanMode"] is True


def test_materialize_semantic_sequence_uses_saved_role_order(tmp_path, five_rows, monkeypatch):
    SemanticReplay.instances.clear()
    monkeypatch.setattr(ga_evaluator, "GaEvaluator", SemanticReplay)
    save = make_save(tmp_path, five_rows, semantic=[[1], [2], [3], [4], [5]])
    save.sequence = (0, 1, 2, 3, 4)

    assert bootstrap.materialize_saved_modes(save, log=lambda _: None) is True
    replay = SemanticReplay.instances[0]
    assert replay.roles == (0, 1, 2, 3, 4)
    assert replay.kwargs["profile"].sequence_type is SemanSequenceType.SEQUENCE


def test_materialize_semantic_mode_restores_same_frame_event_order(
    tmp_path, five_rows, monkeypatch,
):
    for player_first, expected_frame in ((False, 3335.001), (True, 3335.0)):
        SemanticReplay.instances.clear()
        save = make_save(
            tmp_path / str(player_first), five_rows,
            semantic=[[1], [2], [3], [4], [5]],
        )

        class EnemyHitReplay(SemanticReplay):
            def replay_with_details(self, lanes, roles, *, auto, set_mode, calc_stats):
                self.lanes = lanes
                self.roles = roles
                self.auto = auto
                self.set_mode = set_mode
                self.calc_stats = calc_stats
                frames = [[11.0], [3335.0], [33.0], [44.0], [55.0]]
                player_event = {"Frame": 3335, "SourceUnitId": save.unit_ids[1]}
                enemy_event = {"Frame": 3335, "SourceUnitId": 9999}
                ordered_events = (
                    [player_event, enemy_event] if player_first else [enemy_event, player_event]
                )
                response = {"Stats": {"HitTraceEvents": ordered_events}}
                return SimpleNamespace(actual_damage=900), frames, response

        monkeypatch.setattr(ga_evaluator, "GaEvaluator", EnemyHitReplay)

        assert bootstrap.materialize_saved_modes(save, log=lambda _: None) is True
        assert save.frames[1] == [expected_frame]
