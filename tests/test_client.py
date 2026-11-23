"""The /simulate wire adapter."""

from __future__ import annotations

import pytest

from PcrTimelineTester.client import (
    DEFAULT_CALC_STATS,
    FULL_CALC_STATS,
    SimulatorClient,
    TuneError,
    simulation_url,
)


def context() -> dict:
    return {
        "PlayerList": [{"unitId": 1001, "level": 250}],
        "EnemyList": [],
        "GuildEnemyList": [800100],
        "Settings": {"RandomSeed": 0},
        "BattleTime": 30,
        "IsGuildBattle": True,
    }


def test_simulation_url_defaults_to_the_simulate_path() -> None:
    assert simulation_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080/simulate"
    assert simulation_url("http://127.0.0.1:8080/") == "http://127.0.0.1:8080/simulate"
    assert simulation_url("https://host:9000/simulate/") == "https://host:9000/simulate"
    for bad in ("ftp://host", "http://user:pw@host/simulate", "http://host/simulate?x=1", "http://host#frag"):
        with pytest.raises(ValueError):
            simulation_url(bad)


def test_request_carries_the_frame_axis_and_the_seed() -> None:
    client = SimulatorClient(context=context(), seeds=(666,))
    try:
        request = client.request_for([[470.0, 1000.0]], 1234)
    finally:
        client.close()
    assert request["UBExecTimeList"] == [[470.0, 1000.0]]
    assert request["SemanUBExecTimeList"] == []
    assert request["UseSequenceUB"] is False
    assert request["IsSemanMode"] is False
    assert request["IsSkipping"] is True
    assert request["CalcStats"] == DEFAULT_CALC_STATS
    assert request["Settings"]["RandomSeed"] == 1234
    assert request["Settings"]["UseFixedRandomSeed"] is True
    assert request["IsGuildBattle"] is True


def test_evaluate_averages_the_sample_seeds() -> None:
    client = SimulatorClient(context=context(), seeds=(666, 667), batch_size=1)
    batches: list[int] = []

    def fake_post(requests: list[dict]) -> list[dict]:
        batches.append(len(requests))
        out = []
        for request in requests:
            seed = request["Settings"]["RandomSeed"]
            out.append({
                "Success": True,
                "CurrentSeed": seed,
                "Stats": {"TotalDamage": 1000 if seed == 666 else 1200},
                "BattleFrames": 5400,
                "Result": 0,
            })
        return out

    client._post = fake_post  # type: ignore[method-assign]
    try:
        outcomes = client.evaluate([[[470.0]], [[480.0]]])
    finally:
        client.close()
    assert [outcome.metric for outcome in outcomes] == [1100.0, 1100.0]
    assert [outcome.damage for outcome in outcomes] == [1000, 1000]
    assert batches == [4]  # _post 被替换，桩函数一次收齐 4 个请求


def test_battle_failure_is_fatal_for_the_group() -> None:
    client = SimulatorClient(context=context())
    client._post = lambda requests: [
        {"Success": False, "Message": "角色不合法"} for _ in requests
    ]  # type: ignore[method-assign]
    try:
        with pytest.raises(TuneError, match="战斗失败（第 1 项）：角色不合法"):
            client.evaluate([[[470.0]]])
    finally:
        client.close()


def test_seed_mismatch_is_rejected() -> None:
    client = SimulatorClient(context=context(), seeds=(666,))
    client._post = lambda requests: [
        {"Success": True, "CurrentSeed": 5, "Stats": {"TotalDamage": 1}, "BattleFrames": 1, "Result": 0}
        for _ in requests
    ]  # type: ignore[method-assign]
    try:
        with pytest.raises(TuneError, match="CurrentSeed"):
            client.evaluate([[[470.0]]])
    finally:
        client.close()


def test_missing_stats_retries_once_with_full_calc_stats() -> None:
    client = SimulatorClient(context=context(), seeds=(666,), log=lambda _: None)
    state = {"first": True}
    seen: list[int] = []

    def fake_post(requests: list[dict]) -> list[dict]:
        out = []
        for request in requests:
            seen.append(request["CalcStats"])
            if state["first"]:
                out.append({"Success": True, "CurrentSeed": 666})
            else:
                assert request["CalcStats"] == FULL_CALC_STATS
                out.append({
                    "Success": True, "CurrentSeed": 666,
                    "Stats": {"TotalDamage": 900}, "BattleFrames": 5400, "Result": 0,
                })
        state["first"] = False
        return out

    client._post = fake_post  # type: ignore[method-assign]
    try:
        outcome = client.evaluate_one([[470.0]])
    finally:
        client.close()
    assert outcome.metric == 900.0
    assert client.calc_stats == FULL_CALC_STATS
    assert seen == [DEFAULT_CALC_STATS, FULL_CALC_STATS]


def test_exact_duplicate_requests_reuse_full_responses_in_memory() -> None:
    calls = []

    def fake_post(requests: list[dict]) -> list[dict]:
        calls.append(requests)
        return [
            {
                "Success": True,
                "CurrentSeed": request["Settings"]["RandomSeed"],
                "Stats": {"TotalDamage": 1200, "UBTime": [[470]]},
                "BattleFrames": 5400,
                "Result": 0,
            }
            for request in requests
        ]

    client = SimulatorClient(context=context(), seeds=(666,))
    client._post = fake_post  # type: ignore[method-assign]
    try:
        results = client.evaluate([[[470.0]], [[470.0]]])
        assert [result.metric for result in results] == [1200, 1200]
        assert len(calls) == 1 and len(calls[0]) == 1
        assert client.cache_hits == 1
        assert client.cache_misses == 1
        assert client.evaluate([[[470.0]]])[0].metric == 1200
        assert len(calls) == 1
        assert client.cache_hits == 2
    finally:
        client.close()

def test_fresh_replay_bypasses_memory_cache_and_keeps_cached_result() -> None:
    client = SimulatorClient(context=context(), seeds=(666,))
    value = {"damage": 1200}

    def fake_post(requests: list[dict]) -> list[dict]:
        return [
            {
                "Success": True,
                "CurrentSeed": request["Settings"]["RandomSeed"],
                "Stats": {"TotalDamage": value["damage"], "UBTime": [[470]]},
                "BattleFrames": 5400,
                "Result": 0,
            }
            for request in requests
        ]

    client._post = fake_post  # type: ignore[method-assign]
    try:
        assert client.evaluate([[[470.0]]])[0].metric == 1200
        value["damage"] = 1300
        assert client.evaluate_fresh([[[470.0]]])[0].metric == 1300
        value["damage"] = 1400
        assert client.evaluate([[[470.0]]])[0].metric == 1200
    finally:
        client.close()


def test_memory_cache_key_includes_battle_context() -> None:
    client = SimulatorClient(context=context(), seeds=(666,))
    calls = []
    client._post = lambda requests: calls.extend(requests) or [
        {
            "Success": True,
            "CurrentSeed": request["Settings"]["RandomSeed"],
            "Stats": {"TotalDamage": request["BattleTime"] * 10, "UBTime": [[470]]},
            "BattleFrames": 5400,
            "Result": 0,
        }
        for request in requests
    ]  # type: ignore[method-assign]
    try:
        assert client.evaluate([[[470.0]]])[0].metric == 300
        client.context["BattleTime"] = 31
        assert client.evaluate([[[470.0]]])[0].metric == 310
        assert client.cache_misses == 2
    finally:
        client.close()


def test_pending_battle_count_covers_the_full_http_batch() -> None:
    client = SimulatorClient(context=context(), seeds=(666,), batch_size=4)
    observed_pending = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return [{}, {}]

    def post(_endpoint, *, json):
        observed_pending.append(client.pending_battles)
        return Response()

    client.http.post = post  # type: ignore[method-assign]
    try:
        assert client._post([{}, {}]) == [{}, {}]
        assert observed_pending == [2]
        assert client.pending_battles == 0
        assert client.battles == 2
        assert client.submitted_battles == 2
    finally:
        client.close()


def test_pending_battle_count_returns_to_zero_after_request_failure() -> None:
    import httpx

    client = SimulatorClient(context=context(), seeds=(666,))
    client.http.post = lambda *_args, **_kwargs: (_ for _ in ()).throw(httpx.ConnectError("offline"))  # type: ignore[method-assign]
    try:
        with pytest.raises(TuneError, match="接口请求失败"):
            client._post([{}])
        assert client.pending_battles == 0
        assert client.battles == 0
        assert client.submitted_battles == 1
    finally:
        client.close()
