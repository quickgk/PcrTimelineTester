"""低押：逐步模拟 TP 与技能状态，搜索即时释放、等待收招或手动押轴。

每个搜索候选都展开为完整 UB 帧表，PCRCalculator 的 AUTO/SET 保持关闭。
候选前缀回放用于发现新的 TP 满时机、队友/Boss UB 锚点和技能自然结束帧。
最终伤害、UB 次数和导出帧轴均来自同一份显式帧请求。
"""

from __future__ import annotations

from .recovery import verifying
from .bootstrap import materialize_saved_modes

import math
import random
import statistics
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Sequence

import httpx

from .roster import POST_WORKERS, lineup_order
from .savefile import SaveFile

TEAM_SIZE = 5
MAX_DEPTH = 32
# Core（Success / BattleFrames / Result）+ UBTime（实际放 UB 的帧）+ TpChange（TP 变化事件）
STATS_BITS = 1 | 2 | 256


class ZeroCancelled(RuntimeError):
    """用户中途停掉了低押搜索。"""


Plan = tuple[tuple[bool, ...], ...]


def _station(save: SaveFile) -> tuple[int, ...]:
    units = tuple(int(unit) for unit in save.unit_ids)
    if len(units) != TEAM_SIZE:
        raise ValueError(f"这条轴有 {len(units)} 个角色，低押要求正好 {TEAM_SIZE} 个")
    return lineup_order(units)


def _players_by_unit(save: SaveFile) -> dict[int, dict]:
    players: dict[int, dict] = {}
    for player in save.players:
        try:
            players[int(player["unitId"])] = player
        except (KeyError, TypeError, ValueError):
            continue
    return players


def plan_text(plan: Sequence[Sequence[bool]]) -> str:
    """把逐刀设定写成 `1 XOOO（之后一律 O）` 这种形式。"""
    rows = []
    for index, unit_plan in enumerate(plan, start=1):
        if not unit_plan:
            rows.append(f"{index} -")
            continue
        head = "".join("O" if flag else "X" for flag in unit_plan)
        tail = "O" if unit_plan[-1] else "X"
        rows.append(f"{index} {head}（之后一律 {tail}）")
    return "、".join(rows)


def plan_rows(plan: Sequence[Sequence[bool]]) -> list[str]:
    rows = []
    for index, unit_plan in enumerate(plan, start=1):
        if not unit_plan:
            rows.append(f"{index}: -（之后一律 X）")
            continue
        head = "".join("O" if flag else "X" for flag in unit_plan)
        tail = "O" if unit_plan[-1] else "X"
        rows.append(f"{index}: {head}（之后一律 {tail}）")
    return rows


def normalise(plan: Sequence[Sequence[bool]], *, depth: Sequence[int] | None = None) -> Plan:
    rows: list[tuple[bool, ...]] = []
    for index, unit_plan in enumerate(plan):
        limit = None if depth is None else max(0, int(depth[index]))
        flags = [bool(flag) for flag in unit_plan]
        if limit is not None:
            flags = flags[:limit]
        rows.append(tuple(flags))
    while len(rows) < TEAM_SIZE:
        rows.append(())
    return tuple(rows[:TEAM_SIZE])


def tp_ready_frames(payload: dict) -> tuple[tuple[int, ...], ...]:
    """从回包里取「TP 满」的帧，按站位（TargetLaneIndex）分组。"""
    stats = payload.get("Stats") or {}
    lanes: list[list[int]] = [[] for _ in range(TEAM_SIZE)]
    for event in stats.get("TpChangeEvents") or ():
        try:
            lane = int(event.get("TargetLaneIndex"))
        except (TypeError, ValueError):
            continue
        if not 0 <= lane < TEAM_SIZE:
            continue
        before = event.get("EnergyBefore")
        after = event.get("EnergyAfter")
        cap = event.get("EnergyCap")
        crossed = bool(event.get("CrossedReady"))
        if not crossed and None not in (before, after, cap):
            try:
                crossed = float(before) < float(cap) and float(after) >= float(cap)
            except (TypeError, ValueError):
                crossed = False
        if not crossed:
            continue
        try:
            frame = int(event.get("Frame"))
        except (TypeError, ValueError):
            continue
        if frame > 0 and (not lanes[lane] or lanes[lane][-1] != frame):
            lanes[lane].append(frame)
    return tuple(tuple(sorted(set(row))) for row in lanes)


def ub_frames(payload: dict) -> tuple[tuple[float, ...], ...]:
    stats = payload.get("Stats") or {}
    rows: list[tuple[float, ...]] = []
    for row in stats.get("UBTime") or ():
        try:
            rows.append(tuple(frame for frame in map(float, row) if frame > 0))
        except (TypeError, ValueError):
            rows.append(())
    while len(rows) < TEAM_SIZE:
        rows.append(())
    return tuple(rows[:TEAM_SIZE])


def build_lanes(plan: Sequence[Sequence[bool]], opportunities: Sequence[Sequence[int]]) -> list[list[float]]:
    """把逐刀设定翻成候选锚点，后续由 AnchorSearch 展开成完整帧轴。"""
    lanes: list[list[float]] = []
    for index in range(TEAM_SIZE):
        unit_plan = plan[index] if index < len(plan) else ()
        frames = opportunities[index] if index < len(opportunities) else ()
        lane: list[float] = []
        for flag, frame in zip(unit_plan, frames):
            if flag:
                lane.append(float(frame))
        if unit_plan and unit_plan[-1]:
            lane.extend(float(frame) for frame in frames[len(unit_plan):])
        lanes.append(sorted(lane))
    return lanes


def full_plan(opportunities: Sequence[Sequence[int]], *, limit: int) -> Plan:
    """为每人保留完整刀数上限，后续刀数由逐次模拟动态生成。"""
    return normalise([(True,) * int(limit) for _ in range(TEAM_SIZE)])


def random_plan(
    opportunities: Sequence[Sequence[int]],
    rng: random.Random,
    *,
    limit: int,
    press_probability: float,
) -> Plan:
    """生成不同比例的即时释放/等待收招计划，给退火提供不同操作结构。"""
    probability = min(1.0, max(0.0, float(press_probability)))
    rows = []
    for _frames in opportunities[:TEAM_SIZE]:
        depth = int(limit)
        rows.append(tuple(rng.random() < probability for _ in range(depth)))
    return normalise(rows)


def mutate(
    plan: Plan,
    rng: random.Random,
    *,
    opportunities: Sequence[Sequence[int]],
    limit: int,
) -> Plan:
    """按单点/双点/连段比例变异 O/X 方案，并保留刀数增减操作。"""
    rows = []
    for role in range(TEAM_SIZE):
        flags = plan[role] if role < len(plan) else ()
        depth = int(limit)
        tail = flags[-1] if flags else False
        rows.append(list(flags[:depth]) + [tail] * max(0, depth - len(flags)))
    active = [role for role, row in enumerate(rows) if row]
    if not active:
        return tuple(map(tuple, rows))
    unit = rng.choice(active)
    row = rows[unit]
    roll = rng.random()
    if roll < 0.70:
        index = rng.randrange(len(row))
        row[index] = not row[index]
    elif roll < 0.85:  # 双状态切换占 15%，联动最接近的队友刀。
        index = rng.randrange(len(row))
        frame = opportunities[unit][index] if index < len(opportunities[unit]) else None
        row[index] = not row[index]
        choices = ([(abs(at - frame), role, j) for role, other in enumerate(rows)
                    for j, at in enumerate(opportunities[role][:len(other)])
                    if role != unit] if frame is not None else [])
        if choices:
            _, role, j = min(choices)
            rows[role][j] = not rows[role][j]
        elif len(row) > 1:
            other = (index + 1) % len(row)
            row[other] = not row[other]
    else:
        start = rng.randrange(len(row))
        row[start:] = [not flag for flag in row[start:]]
    return tuple(map(tuple, rows))


def neighbourhood_plans(
    plan: Plan, opportunities: Sequence[Sequence[int]], limit: int,
) -> list[Plan]:
    """从收尾向开场逐窗试单刀、同角色换刀、队友联动和整段切换。"""
    rows = []
    for role in range(TEAM_SIZE):
        flags = tuple(plan[role]) if role < len(plan) else ()
        frames = tuple(opportunities[role]) if role < len(opportunities) else ()
        depth = int(limit)
        tail = flags[-1:] or (False,)
        rows.append(flags[:depth] + tail * max(0, depth - len(flags)))
    base = tuple(rows)
    events = sorted(((frame, role, index) for role, row in enumerate(rows)
                     for index, frame in enumerate(opportunities[role][:len(row)])), reverse=True)
    plans = {}
    for frame, role, index in events:
        row = rows[role]
        single = list(base)
        single[role] = row[:index] + (not row[index],) + row[index + 1:]
        plans[tuple(single)] = None
        if index + 1 < len(row):
            pair = single.copy()
            pair[role] = single[role][:index + 1] + (not row[index + 1],) + row[index + 2:]
            plans[tuple(pair)] = None
            suffix = list(base)
            suffix[role] = row[:index] + (not row[index],) * (len(row) - index)
            plans[tuple(suffix)] = None
        ally = min((event for event in events if event[1] != role),
                   key=lambda event: abs(event[0] - frame), default=None)
        if ally is not None:
            _, other, pos = ally
            flags = rows[other]
            single[other] = flags[:pos] + (not flags[pos],) + flags[pos + 1:]
            plans[tuple(single)] = None
    return list(plans)


def temperatures(settings: "ZeroSettings", rounds: int) -> list[float]:
    """几何降温：返回每轮的温度比例（真正使用时再乘典型 |Δ|）。"""
    rounds = max(1, int(rounds))
    if rounds == 1:
        return [1.0]
    high = max(1e-6, float(settings.initial_temperature))
    low = max(1e-6, min(high, float(settings.final_temperature)))
    ratio = (low / high) ** (1.0 / (rounds - 1))
    return [high * (ratio ** index) for index in range(rounds)]


def zero_acceptance_probability(current: "ZeroScore", candidate: "ZeroScore", temperature: float) -> float:
    """胜负层级优先，同层按退火温度接受较低伤害。"""
    if current.is_win != candidate.is_win:
        return 1.0 if candidate.is_win else 0.0
    delta = candidate.damage - current.damage
    if delta >= 0:
        return 1.0
    if temperature <= 0:
        return 0.0
    return math.exp(max(-50.0, delta / temperature))


def _score_key(score: "ZeroScore", max_presses: int = 0) -> tuple[bool, bool, float, int, int]:
    presses = score.presses or 0
    return presses <= max_presses, score.is_win, score.damage, -presses, score.frames


@dataclass(frozen=True, slots=True)
class ZeroSettings:
    endpoint: str = "http://127.0.0.1:8080/simulate"
    battle_time: int = 90
    seed: int = 666
    samples: int = 1
    timeout: float = 180.0
    to_max_attr: bool = False
    iterations: int = 1200
    algorithm: str = "anneal"
    batch: int = POST_WORKERS
    initial_temperature: float = 0.5
    final_temperature: float = 0.01
    ub_limit: int = 12
    max_presses: int = 0
    damage_drop_pct: float = 1.0
    min_ub_ratio_pct: float = 100.0
    anchor_window: int = 90
    population: int = 36
    islands: int = 3
    crossover: float = 0.75
    mutation: float = 0.22
    verify: bool = True
    beam_width: int = 4

    def __post_init__(self) -> None:
        # Older saved settings may still contain this field. 0押 always uses axis investment.
        object.__setattr__(self, "to_max_attr", False)
        if not 1 <= int(self.battle_time) <= 90:
            raise ValueError(f"战斗秒数要在 1~90 之间，实际 {self.battle_time}")
        if int(self.seed) < 1:
            raise ValueError(f"种子要不小于 1，实际 {self.seed}")
        if not 1 <= int(self.samples) <= 100:
            raise ValueError(f"采样次数要在 1~100 之间，实际 {self.samples}")
        if float(self.timeout) <= 0:
            raise ValueError(f"超时时间要大于 0，实际 {self.timeout}")
        if int(self.iterations) < 0:
            raise ValueError(f"搜索代数/轮数不能是负数，实际 {self.iterations}")
        if self.algorithm not in ("anneal", "ga", "anchor_beam"):
            raise ValueError("低押搜索算法只能选择退火、GA 或分层锚点搜索")
        if not 1 <= int(self.batch) <= 32:
            raise ValueError(f"每轮候选数要在 1~32 之间，实际 {self.batch}")
        if not 1 <= int(self.beam_width) <= 256:
            raise ValueError(f"锚点束宽要在 1~256 之间，实际 {self.beam_width}")
        if float(self.initial_temperature) < 0 or float(self.final_temperature) < 0:
            raise ValueError("温度不能是负数")
        if not 1 <= int(self.ub_limit) <= MAX_DEPTH:
            raise ValueError(f"每个角色最多排 1~{MAX_DEPTH} 刀，实际 {self.ub_limit}")
        if not 0 <= int(self.max_presses) <= TEAM_SIZE * MAX_DEPTH:
            raise ValueError(f"最高押数要在 0~{TEAM_SIZE * MAX_DEPTH} 之间，实际 {self.max_presses}")
        if not 0 <= float(self.damage_drop_pct) <= 100:
            raise ValueError("允许伤害下降比例要在 0~100% 之间")
        if not 0 <= float(self.min_ub_ratio_pct) <= 100:
            raise ValueError("最低 UB 保留比例要在 0~100% 之间")
        if not 0 <= self.anchor_window <= 5400:
            raise ValueError("借轴窗口要在 0~5400 帧之间，0 表示关闭减押搜索")
        if not 2 <= int(self.population) <= 500:
            raise ValueError("GA 种群规模要在 2~500 之间")
        if not 1 <= int(self.islands) <= min(20, int(self.population)):
            raise ValueError("GA 岛屿数要在 1~20 之间且不能超过种群规模")
        if not 0 <= float(self.crossover) <= 1 or not 0 <= float(self.mutation) <= 1:
            raise ValueError("GA 交叉率和变异率要在 0~1 之间")

    def seeds(self) -> tuple[int, ...]:
        return tuple(int(self.seed) + index for index in range(max(1, int(self.samples))))

    def with_changes(self, **changes: Any) -> "ZeroSettings":
        return dataclass_replace(self, **changes)

    def to_dict(self) -> dict:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "ZeroSettings":
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError("低押设置里有不认识的字段：" + "、".join(unknown))
        return cls(**{key: value for key, value in data.items() if key in known})


def dataclass_replace(instance: Any, **changes: Any) -> Any:
    values = {field.name: getattr(instance, field.name) for field in fields(instance)}
    values.update(changes)
    return type(instance)(**values)


def dataclass_fields(cls: Any) -> tuple[str, ...]:
    return tuple(field.name for field in fields(cls))


@dataclass(frozen=True, slots=True)
class ZeroScore:
    damage: float
    frames: int
    result: int
    plan: Plan
    opportunities: tuple[tuple[int, ...], ...] = ()
    lanes: tuple[tuple[float, ...], ...] = ()

    input_windows: tuple[tuple[int, ...], ...] = ()
    steps: tuple[str, ...] = ()
    ub_count: int = 0
    actual: tuple[tuple[float, ...], ...] = ()
    first_damage: int | None = None
    first_expected: float | None = None
    presses: int | None = None

    @property
    def is_win(self) -> bool:
        return int(self.result) == 0

    def to_dict(self) -> dict:
        return {
            "damage": float(self.damage),
            "frames": int(self.frames),
            "result": int(self.result),
            "plan": [list(row) for row in self.plan],
            "opportunities": [list(row) for row in self.opportunities],
            "lanes": [list(row) for row in self.lanes],
            "input_windows": [list(row) for row in self.input_windows],
            "steps": list(self.steps),
            "ub_count": int(self.ub_count),
            "actual": self.actual,
            "first_damage": self.first_damage,
            "first_expected": self.first_expected,
            "presses": self.presses,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ZeroScore":
        plan = tuple(tuple(bool(flag) for flag in row) for row in data.get("plan") or ())
        opps = tuple(tuple(int(frame) for frame in row) for row in data.get("opportunities") or ())
        lanes = tuple(tuple(float(frame) for frame in row) for row in data.get("lanes") or ())
        return cls(
            damage=float(data.get("damage") or 0.0),
            frames=int(data.get("frames") or 0),
            result=int(data.get("result") or 0),
            plan=plan,
            opportunities=opps,
            input_windows=tuple(tuple(row) for row in data.get("input_windows") or ()),
            steps=tuple(data.get("steps") or ()),
            lanes=lanes,
            ub_count=int(data.get("ub_count") or 0),
            actual=tuple(map(tuple, data.get("actual") or ())),
            first_damage=data.get("first_damage"),
            first_expected=data.get("first_expected"),
            presses=data.get("presses"),
        )


class ZeroEvaluator:
    """发送程序展开的完整帧轴，并提取伤害、实放 UB 与 TP 事件。"""

    def __init__(self, save: SaveFile, settings: ZeroSettings, *, log: Callable[[str], None] = print) -> None:
        self.save = save
        self.settings = settings
        self.log = log
        self.units = _station(save)
        self.pure_axis = None
        self.players = _players_by_unit(save)
        self.battles = 0
        self.client = httpx.Client(timeout=float(settings.timeout))
        self._scores: OrderedDict[tuple, ZeroScore] = OrderedDict()

    def players_in_station_order(self) -> list[dict]:
        missing = [unit for unit in self.units if unit not in self.players]
        if missing:
            raise ValueError("轴里没有这些角色的数据：" + "、".join(str(unit) for unit in missing))
        return [self.players[unit] for unit in self.units]

    def request_for(self, lanes: Sequence[Sequence[float]], *, seed: int | None = None) -> dict:
        """发送程序决定的显式 UB 帧，禁止算器代替程序执行 AUTO/SET。"""
        seed = int(seed if seed is not None else self.settings.seed)
        body = self.save.request_context(battle_time=int(self.settings.battle_time), battle_seed=seed)
        body.update(
            PlayerList=self.players_in_station_order(),
            CalcStats=STATS_BITS,
            IsSkipping=True,
            ToMaxUnitAttr=False,
            UBExecTimeList=[list(lane) for lane in lanes],
            SemanUBExecTimeList=[],
            SemanUBSequenceData=[],
            UseSequenceUB=False,
            IsSemanMode=False,
            IsAutoMode=False,
            IsSetMode=False,
            SetToggles=[False] * TEAM_SIZE,
            NeedOnceResult=True,
        )
        body.setdefault("Settings", {})["UseFixedRandomSeed"] = True
        body["Settings"]["RandomSeed"] = seed
        return body

    def request_pure(self, *, set_mode: bool, seed: int | None = None) -> dict:
        """兼容入口：对照请求也关闭 AUTO/SET，只发送显式 UB 帧。"""
        seed = int(seed if seed is not None else self.settings.seed)
        body = self.save.request_context(battle_time=int(self.settings.battle_time), battle_seed=seed)
        body.update(
            PlayerList=self.players_in_station_order(),
            CalcStats=STATS_BITS,
            IsSkipping=True,
            ToMaxUnitAttr=False,
            UBExecTimeList=([[] for _ in self.units] + list(self.save.frames[TEAM_SIZE:])
                            if any(self.save.frames[TEAM_SIZE:]) else []),
            SemanUBExecTimeList=[],
            SemanUBSequenceData=[],
            UseSequenceUB=False,
            IsSemanMode=False,
            IsAutoMode=False,
            IsSetMode=False,
            SetToggles=[False] * TEAM_SIZE,
            NeedOnceResult=True,
        )
        body.setdefault("Settings", {})["UseFixedRandomSeed"] = True
        body["Settings"]["RandomSeed"] = seed
        return body

    def _post(self, requests: Sequence[dict]) -> list[dict]:
        if not requests:
            return []
        blocks = [requests[i:i + 16] for i in range(0, len(requests), 16)]
        if len(blocks) == 1:
            rows = self._fetch(blocks[0])
        else:
            with ThreadPoolExecutor(max_workers=min(POST_WORKERS, len(blocks))) as pool:
                rows = [item for block in pool.map(self._fetch, blocks) for item in block]
        self.battles += len(rows)
        return rows

    def _fetch(self, block: Sequence[dict]) -> list[dict]:
        last: Exception | None = None
        for _attempt in range(2):
            try:
                response = self.client.post(self.settings.endpoint, json=list(block))
            except httpx.HTTPError as exc:
                last = exc
                continue
            if response.status_code != 200:
                raise ValueError(f"接口返回 {response.status_code}：{response.text[:200]}")
            try:
                payloads = response.json()
            except ValueError as exc:
                raise ValueError(f"接口回包不是 JSON：{response.text[:200]}") from exc
            if not isinstance(payloads, list):
                raise ValueError("接口回包必须是数组（请求是数组，回包也应是数组）")
            if len(payloads) != len(block):
                raise ValueError(f"接口回包条数与请求不一致：请求 {len(block)} 条，回包 {len(payloads)} 条")
            return payloads
        raise ValueError(f"接口请求失败（{last}）")

    def _score(self, payload: dict, request: dict) -> ZeroScore:
        if payload.get("Success") is not True:
            message = payload.get("Message") or "未知原因"
            raise ValueError(f"模拟失败：{message}")
        seed = int((request.get("Settings") or {}).get("RandomSeed") or 0)
        current = payload.get("CurrentSeed")
        if current is not None and seed and int(current) != seed:
            raise ValueError(f"回包种子对不上：请求 {seed}，回包 {current}")
        expected = (payload.get("OnceResult") or {}).get("exceptDamage")
        first_damage = (payload.get("Stats") or {}).get("TotalDamage")
        damage = first_damage if expected is None else expected
        actual = ub_frames(payload)
        return ZeroScore(
            damage=float(damage or 0.0),
            frames=int(payload.get("BattleFrames") or 0),
            result=int(payload.get("Result") or 0),
            plan=(),
            opportunities=tp_ready_frames(payload),
            ub_count=sum(map(len, actual)),
            actual=actual,
            first_damage=first_damage,
            first_expected=expected,
        )

    def baseline(self) -> dict:
        """读取初始状态，再由程序生成全即时释放/全等待收招对照。"""
        seeds = self.settings.seeds()
        requests = [self.request_for([[] for _ in range(TEAM_SIZE)], seed=seed) for seed in seeds]
        payloads = self._post(requests)
        initial = self._aggregate(requests, payloads)[0]
        opportunities = initial.opportunities
        full = full_plan(opportunities, limit=int(self.settings.ub_limit))
        auto = tuple(tuple(False for _ in row) for row in full)
        pure_set, pure_auto = self.evaluate_candidates(
            [(full, opportunities), (auto, opportunities)]
        )
        from .recovery import RecoveryAxis
        best = max((pure_set, pure_auto), key=lambda score: score.damage)
        is_set = best is pure_set
        self.pure_axis = RecoveryAxis(best.damage, best.lanes,
                                      best.first_damage, best.first_expected, auto=False, set_mode=False,
                                      notes=("全员 SET" if is_set else "全员 AUTO",))
        reference = self.evaluate_reference() if self.save.has_frames else None
        return {
            "set_damage": pure_set.damage,
            "set_frames": pure_set.actual,
            "auto_damage": pure_auto.damage,
            "auto_frames": pure_auto.actual,
            "opportunities": opportunities,
            "reference_damage": reference.damage if reference else 0.0,
            "reference_ub_count": reference.ub_count if reference else 0,
            "reference_casts": reference.lanes if reference else (),
        }

    def evaluate_reference(self) -> ZeroScore:
        """关闭 AUTO/SET，按输入轴里已有的 UB 帧复现人工参照路线。"""
        by_unit = dict(zip(self.save.unit_ids, self.save.frames[:TEAM_SIZE]))
        lanes = tuple(tuple(float(frame) for frame in by_unit.get(unit, ()))
                      for unit in self.units) + tuple(
            tuple(float(frame) for frame in row) for row in self.save.frames[TEAM_SIZE:]
        )
        requests = [self.request_for(lanes, seed=seed) for seed in self.settings.seeds()]
        replies = self._post(requests)
        score = self._aggregate(requests, replies)[0]
        return replace(score, lanes=lanes, actual=ub_frames(replies[0]))

    def evaluate(self, plans: Sequence[Plan], opportunities: Sequence[Sequence[int]]) -> list[ZeroScore]:
        return self.evaluate_candidates([(plan, opportunities) for plan in plans])

    def evaluate_candidates(self, candidates: Sequence[tuple[Plan, Sequence[Sequence[int]]]]) -> list[ZeroScore]:
        keys = [(tuple(tuple(row) for row in normalise(plan)), tuple(tuple(row) for row in windows))
                for plan, windows in candidates]
        missing = list(dict.fromkeys(key for key in keys if key not in self._scores))
        self._scores.update(zip(missing, self._get_anchor_search().evaluate_plans(missing), strict=True))
        scores = [replace(self._scores[key], input_windows=tuple(map(tuple, windows)))
                  for key, (_plan, windows) in zip(keys, candidates, strict=True)]
        for key in keys:
            self._scores.move_to_end(key)
        while len(self._scores) > 1024:
            self._scores.popitem(last=False)
        return scores

    def _aggregate(self, requests: Sequence[dict], payloads: Sequence[dict]) -> list[ZeroScore]:
        # 第一种子的 TP 满帧用于派生邻居，所有种子复用相同的手动帧表计算平均伤害。
        count = len(self.settings.seeds())
        scores = [self._score(payload, request) for payload, request in zip(payloads, requests, strict=True)]
        return [
            replace(scores[i], damage=sum(s.damage for s in scores[i:i + count]) / count)
            for i in range(0, len(scores), count)
        ]

    def evaluate_lanes(
        self,
        lanes: Sequence[Sequence[Sequence[float]]],
        *,
        plans: Sequence[Plan] | None = None,
    ) -> list[ZeroScore]:
        """按给定的帧表直接评估（复核时必须原样重发，才能重现同一场）。"""
        lanes = [tuple(tuple(row) for row in lane) for lane in lanes]
        requests = [
            self.request_for(lane, seed=seed) for lane in lanes for seed in self.settings.seeds()
        ]
        scores = []
        for index, score in enumerate(self._aggregate(requests, self._post(requests))):
            plan = plans[index] if plans is not None and index < len(plans) else ()
            scores.append(
                replace(
                    score,
                    plan=plan,
                    lanes=tuple(tuple(float(frame) for frame in lane) for lane in lanes[index]),
                )
            )
        return scores

    def anchor_search(self):
        from .zero_anchor import AnchorSearch
        return AnchorSearch(self, self.save)

    def _get_anchor_search(self):
        if not hasattr(self, "_anchor_search"):
            self._anchor_search = self.anchor_search()
        return self._anchor_search

    def evaluate_one(self, plan: Plan, opportunities: Sequence[Sequence[int]]) -> ZeroScore:
        return self.evaluate([plan], opportunities)[0]

    def replay_for_export(self, lanes, *, auto_mode=False):
        """Replay the full explicit frame axis with AUTO and SET disabled."""
        request = self.request_for(lanes, seed=self.settings.seed)
        reply, = self._post([request])
        score = self._score(reply, request)
        if score.first_damage is None:
            raise ValueError("算器没有返回首种子实伤，无法确认结果轴。")
        return self.save, score

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "ZeroEvaluator":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class ZeroJob:
    """低押轴：按 TP 满帧、实战伤害和手动押数搜索操作序列。"""

    def __init__(
        self,
        save: SaveFile,
        settings: ZeroSettings,
        *,
        log: Callable[[str], None] = print,
        evaluator: ZeroEvaluator | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> None:
        self.save = save
        self.settings = settings
        self.log = log
        self._cancel = cancel
        self._own = evaluator is None
        self.evaluator = evaluator or ZeroEvaluator(save, settings, log=log)
        self.units = tuple(getattr(self.evaluator, "units", ())) or _station(save)
        self.names: dict[int, str] = dict(getattr(save, "names", None) or {})
        self.rounds_total = max(1, int(settings.iterations) + 1)
        self.rounds_done = 0
        self.step_scale = 0.0
        self.battles_done = 0
        self.baseline: dict = {}
        self.opportunities: tuple[tuple[int, ...], ...] = tuple(() for _ in range(TEAM_SIZE))
        self.best: ZeroScore | None = None
        self.highest_settled: ZeroScore | None = None
        self._prior_pure = None
        self.current: ZeroScore | None = None
        self.frontier: list[ZeroScore] = []
        self.stagnation_rounds = 0
        self.sweep_index = 0
        self._sweep_parent: ZeroScore | None = None
        self._sweep_plans: list[Plan] = []
        self.anchor_best: ZeroScore | None = None
        self.anchor_frontier: list[ZeroScore] = []
        self._anchor_turn = 0
        self.anchor_beam: list[ZeroScore] = []
        self.beam_cursor = 0
        self.beam_offsets: dict[tuple[tuple[float, ...], ...], int] = {}
        self.reduced = None
        self.history: list[dict] = []
        self.model_rng = random.Random(int(settings.seed) * 7919 + 17)
        self.cancelled = False
        self.export: dict | None = None
        self.ga_state = None
        self.ga_best_score: ZeroScore | None = None

    # ---------- 生命周期 ----------

    def cancel_run(self) -> None:
        self.cancelled = True

    def recovery_axis(self):
        from .recovery import RecoveryAxis, highest
        pure = highest(getattr(self.evaluator, "pure_axis", None), self._prior_pure)
        scores = (self.highest_settled, self.best, self.anchor_best)
        best = max((s for s in scores if s and len(s.lanes) >= TEAM_SIZE),
                   key=lambda s: s.damage, default=None)
        if best is None:
            return pure
        by_unit = dict(zip(self.units, best.lanes[:TEAM_SIZE], strict=True))
        frames = [by_unit[u] for u in self.save.unit_ids] + list(best.lanes[TEAM_SIZE:])
        return highest(RecoveryAxis(best.damage, frames, best.first_damage, best.first_expected,
                                    auto=False, set_mode=False,
                                    notes=tuple(best.steps or plan_rows(best.plan))), pure)

    @property
    def cancelled_requested(self) -> bool:
        return bool(self.cancelled or (self._cancel is not None and self._cancel()))

    def close(self) -> None:
        if self._own:
            self.evaluator.close()

    def __enter__(self) -> "ZeroJob":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ---------- 主流程 ----------

    def run(self) -> dict:
        settings = self.settings
        materialize_saved_modes(
            self.save, endpoint=settings.endpoint, battle_time=settings.battle_time,
            seed=settings.seed, timeout=settings.timeout, log=self.log,
            resume=self.current is not None or self.best is not None,
        )
        seeds = settings.seeds()
        self.log(f"=== 低押：{zero_search_scale(settings.to_dict())}，{len(seeds)} 个种子 ===")
        self.log("站位：" + self._station_text())
        started = time.perf_counter()
        limit = int(settings.ub_limit)
        from .zero_anchor import cast_order
        get_search = getattr(self.evaluator, "_get_anchor_search", self.evaluator.anchor_search)
        anchor_search = get_search()
        prior_battles = self.battles_done - self.evaluator.battles
        if self.cancelled_requested:
            self.cancelled = True
            return self.summary(0.0)
        initializing = self.current is None or self.best is None
        imported_over_limit = False
        if initializing:
            self.baseline = self.evaluator.baseline()
            if self.baseline.get("reference_casts"):
                self.log(f"原轴回放：期望 {self.baseline['reference_damage']:,.0f}，"
                         f"首种子实放 {self.baseline['reference_ub_count']} 发 UB。")
            self.opportunities = tuple(tuple(row) for row in self.baseline["opportunities"])
            set_damage, auto_damage = (self.baseline[key] for key in ("set_damage", "auto_damage"))
            set_text, auto_text = (f"{int(damage):,}" if damage >= 0 else "未能复现"
                                   for damage in (set_damage, auto_damage))
            self.log(f"程序起点对照：全立即释放 {set_text} ／ 全等待收招 {auto_text}")
            self.log("TP 满帧：" + self._opportunity_text())
            start = full_plan(self.opportunities, limit=limit)
            auto = tuple(tuple(False for _ in row) for row in start)
            # 五人各自固定 O 或 X 只有 32 组，直接覆盖双辅助和三人配合的起点。
            openings = [tuple(row if mask & (1 << role) else auto[role]
                              for role, row in enumerate(start)) for mask in range(1 << TEAM_SIZE)]
            for density in (0.2, 0.4, 0.6, 0.8):
                openings.append(random_plan(
                    self.opportunities, self.model_rng, limit=limit, press_probability=density
                ))
            starts = self.evaluator.evaluate(list(dict.fromkeys(openings)), self.opportunities)
            auto_start = next(score for score in starts if score.plan == auto)
            settled_starts = self._settle_batch(starts)
            imported_seed = None
            if self.save.has_frames:
                by_unit = dict(zip(self.save.unit_ids, self.save.frames[:TEAM_SIZE]))
                lanes = tuple(tuple(float(frame) for frame in by_unit.get(unit, ())) for unit in self.units)
                imported = self.evaluator.evaluate_lanes([lanes])[0]
                plan = tuple(tuple(frame in row for frame in windows[:limit])
                             for row, windows in zip(lanes, imported.opportunities, strict=True))
                if tuple(map(tuple, build_lanes(plan, imported.opportunities))) == lanes:
                    steps = anchor_search.validate(
                        cast_order(lanes), settings.seed, allow_manual=True,
                    ) if anchor_search else []
                    presses = sum(flag is None for flag, _label in (steps or ()))
                    imported_seed = replace(imported, plan=plan, presses=presses)
                    settled_starts.append(imported_seed)
                    self.log(
                        f"导入轴逐刀映射为 O/X 起点，伤害 {imported.damage:,.0f}，"
                        f"识别 {presses} 押。"
                    )
            first = max(
                [auto_start, *settled_starts],
                key=lambda score: _score_key(score, settings.max_presses),
            )
            self.current = first
            self.best = first
            self.opportunities = first.opportunities or self.opportunities
            if anchor_search:
                starts_at = [self.baseline["set_frames"], self.baseline["auto_frames"]]
                if first.actual:
                    starts_at.append(first.actual)
                if self.save.has_frames:
                    by_unit = dict(zip(self.save.unit_ids, self.save.frames[:TEAM_SIZE]))
                    starts_at.insert(0, [by_unit.get(unit, ()) for unit in self.units])
                variants = [cast_order(rows) for rows in starts_at]
                if settings.max_presses:
                    self.anchor_best = anchor_search.evaluate(variants, max_presses=settings.max_presses)
                else:
                    self.anchor_best = anchor_search.evaluate(variants)
                if self.anchor_best:
                    self.log(f"已逐刀确认 UB 锚点起点，期望伤害 {self.anchor_best.damage:,.0f}。")
                    if _score_key(self.anchor_best, settings.max_presses) >= _score_key(first, settings.max_presses):
                        first = self.anchor_best
            imported_over_limit = (
                imported_seed is not None
                and (imported_seed.presses or 0) > settings.max_presses
            )
            if imported_over_limit:
                self.log(
                    f"导入轴为 {imported_seed.presses} 押，超过最高押数 "
                    f"{settings.max_presses}，保留该轴作为搜索当前状态。"
                )
            self.current = (
                imported_seed if imported_over_limit else self.anchor_best or imported_seed or first
            )
            self.best = first
            self._remember_anchor(self.anchor_best)
            self._remember_anchor(imported_seed)
            for score in settled_starts:
                self._remember_anchor(score)
            self._update_frontier(settled_starts)
            self.rounds_done = 1
            self._log_round(1, first, improved=True)
            self._push_history(1, first, first)
        elif not self.best.steps:
            # 旧检查点可能记录了父方案的 TP 满帧，先按实际操作重建最高分。
            settled = self._settle(self.best)
            if settled is None and not self.cancelled_requested:
                auto = tuple((False,) for _ in range(TEAM_SIZE))
                settled = self.evaluator.evaluate([auto], self.opportunities)[0]
            if settled:
                self.best = max((s for s in (settled, self.anchor_best) if s),
                                key=lambda score: _score_key(score, settings.max_presses))
        self.battles_done = prior_battles + self.evaluator.battles

        if (anchor_search and settings.anchor_window and not (self.reduced or {}).get("complete")
                and self.baseline.get("reference_casts") and not self.cancelled_requested):
            battle_start = self.evaluator.battles
            self.reduced = anchor_search.reduce_reference(self.baseline, lambda: self.cancelled_requested,
                                                          self.reduced) or self.reduced
            self.battles_done += self.evaluator.battles - battle_start
            if self.reduced:
                r = self.reduced
                self.log(f"参照路线：{r['reference_presses']} → {r['presses']} 押，"
                         f"{r['ub_count']} 发，期望 {r['damage']:,.0f}，实测 {r['tested']} 条替换。")
                if r["presses"] <= settings.max_presses and not self.cancelled_requested:
                    candidate = anchor_search.evaluate([cast_order(r["lanes"])], max_presses=settings.max_presses)
                    if candidate:
                        self._remember_anchor(candidate)
                        if not self.anchor_best or _score_key(candidate, settings.max_presses) > _score_key(
                            self.anchor_best, settings.max_presses
                        ):
                            self.anchor_best = candidate
                        self.best = max(
                            self.best, candidate,
                            key=lambda score: _score_key(score, settings.max_presses),
                        )
                        if (initializing and not imported_over_limit and self.current is not None and
                                _score_key(candidate, settings.max_presses)
                                > _score_key(self.current, settings.max_presses)):
                            self.current = candidate
                            self.opportunities = candidate.opportunities or self.opportunities
                            self.log(
                                f"搜索起点更新为参照路线，期望伤害 {candidate.damage:,.0f}。"
                            )
            else:
                self.log("原轴实放路线未能按显式帧重现，继续搜索逐刀 O/X。")
        if self.reduced and self.reduced.get("complete"):
            for score in (*self.frontier, self.anchor_best, self.best):
                self._consider_reduced(score)
        self.battles_done = prior_battles + self.evaluator.battles

        if anchor_search and self.anchor_best is None and self.rounds_done > 1:
            # 旧检查点没有锚点分支，先验证仍可复用的原轴。
            if self.save.has_frames and tuple(self.save.unit_ids) == self.units:
                self.anchor_best = anchor_search.evaluate(
                    [cast_order([row[:limit] for row in self.save.frames[:5]])],
                    max_presses=settings.max_presses,
                )
                if self.anchor_best and _score_key(self.anchor_best, settings.max_presses) > _score_key(
                    self.best, settings.max_presses
                ):
                    self.best = self.anchor_best
        if settings.algorithm == "ga" and settings.iterations:
            self._run_genetic_search(anchor_search)
        elif settings.algorithm == "anchor_beam" and settings.iterations:
            self._run_anchor_beam_search(anchor_search)
        schedule = temperatures(settings, settings.iterations) if settings.algorithm == "anneal" else ()
        restart_after = max(24, min(120, int(settings.iterations) // 10 or 24))
        search_rounds = range(self.rounds_done, int(settings.iterations) + 1) if settings.algorithm == "anneal" else ()
        for round_index in search_rounds:
            if self.cancelled_requested:
                self.cancelled = True
                self.log("已停止：退火到第 {} 轮".format(self.rounds_done))
                break
            restart = self.stagnation_rounds >= restart_after
            source = self.current
            if self.frontier and (restart or round_index % 4 == 3):
                source = self.model_rng.choice(self.frontier)
            elif round_index % 4 == 0 and not self.best.steps:
                source = self.best
            # 停滞时分批系统检查已落地的最优方案。即使改刀的首场掉伤，
            # 也沿新回包重建后续 TP 窗口，让需要连续挪刀的打法有机会晋级。
            sweep_scores = []
            sweep = (not self.best.steps and self.stagnation_rounds >= 8 and round_index % 2 == 0)
            if sweep:
                if self._sweep_parent != self.best:
                    self._sweep_plans = neighbourhood_plans(self.best.plan, self.best.opportunities, limit)
                    self._sweep_parent = self.best
                candidates = self._sweep_plans[self.sweep_index:self.sweep_index + settings.batch]
                if candidates:
                    self.sweep_index += len(candidates)
                    raw = self.evaluator.evaluate(candidates, self.best.opportunities)
                    sweep_scores = self._settle_batch(raw)
            if sweep_scores:
                scores = sweep_scores
            else:
                windows = source.opportunities or self.opportunities
                if source.input_windows and round_index % 4 in (1, 2):
                    windows = source.input_windows
                proposals = {}
                for _ in range(settings.batch * 4):
                    plan = source.plan
                    if restart and not proposals:
                        plan = random_plan(windows, self.model_rng, limit=limit,
                                           press_probability=self.model_rng.uniform(0.2, 0.8))
                    else:
                        for _move in range(self.model_rng.randint(2, 5) if restart else 1):
                            plan = mutate(plan, self.model_rng, opportunities=windows, limit=limit)
                    proposals.setdefault(plan, plan)
                    if len(proposals) == settings.batch:
                        break
                scores = self.evaluator.evaluate(list(proposals.values()), windows) if proposals else [source]
                if restart or round_index % 4 == 3:
                    scores = self._settle_batch(scores) or scores
            self._update_frontier(scores)
            for score in scores:
                self._consider_reduced(score)
            self.battles_done = prior_battles + self.evaluator.battles
            self.rounds_done = round_index + 1
            pick = max(scores, key=lambda score: _score_key(score, settings.max_presses))
            if self.current is not None:
                deltas = [abs(score.damage - self.current.damage) for score in scores
                          if score.is_win == self.current.is_win
                          and score.damage != self.current.damage]
                if deltas:
                    observed_scale = statistics.median(deltas)
                    self.step_scale = (observed_scale if self.step_scale <= 0 else
                                       0.85 * self.step_scale + 0.15 * observed_scale)
                temperature = schedule[round_index - 1] * max(self.step_scale, 1.0)
                probability = zero_acceptance_probability(self.current, pick, temperature)
                current_within_limit = (self.current.presses or 0) <= settings.max_presses
                pick_within_limit = (pick.presses or 0) <= settings.max_presses
                accept = (
                    (pick_within_limit and not current_within_limit)
                    or (
                        pick_within_limit == current_within_limit
                        and ((restart and pick.is_win == self.current.is_win)
                             or self.model_rng.random() < probability)
                    )
                )
            else:
                accept = True
            if accept:
                self.current = pick
                self.opportunities = pick.opportunities or self.opportunities
            if _score_key(pick, settings.max_presses) > _score_key(self.best, settings.max_presses):
                pick = self._best_settled(scores, self.best)
                if (anchor_search and pick.actual
                        and _score_key(pick, settings.max_presses) > _score_key(self.best, settings.max_presses)
                        and (not self.anchor_best or pick.damage > self.anchor_best.damage)):
                    # 从高分 O/X 的实际施放顺序接着借轴，可以跨过低分原轴的局部最优。
                    converted = anchor_search.evaluate(
                        [cast_order(pick.actual)], pick.damage, max_presses=settings.max_presses,
                    )
                    if converted:
                        self.anchor_best = converted
                        self._remember_anchor(converted)
                        self._consider_reduced(converted)
            if anchor_search and round_index % 2:
                candidate = self._improve_anchor(anchor_search)
                if candidate and _score_key(candidate, settings.max_presses) > _score_key(pick, settings.max_presses):
                    pick = candidate
            self.battles_done = prior_battles + self.evaluator.battles
            improved = _score_key(pick, settings.max_presses) > _score_key(self.best, settings.max_presses)
            if improved:
                self.sweep_index = 0
                self.best = pick
                self._consider_reduced(pick)
            self.stagnation_rounds = 0 if improved or restart else self.stagnation_rounds + 1
            self._log_round(self.rounds_done, pick, improved=improved)
            self._push_history(self.rounds_done, pick, self.best or pick)
            if round_index % max(1, int(settings.iterations) // 20 or 1) == 0:
                self.log("--- 第 {}/{} 轮：当前 {:,} ／ 最优 {:,} ---".format(
                    self.rounds_done, self.rounds_total,
                    int(self.current.damage) if self.current else 0,
                    int(self.best.damage) if self.best else 0,
                ))

        self.cancelled = self.cancelled_requested
        if self.best is not None and settings.verify and not self.cancelled:
            lanes = self.best.lanes or self.best.actual or build_lanes(self.best.plan, self.best.opportunities or self.opportunities)
            notes = self.best.steps or plan_rows(self.best.plan)
            with verifying(lanes, self.best.damage, auto_mode=False, notes=[["操作", s] for s in notes]):
                again = self.evaluator.evaluate_lanes([lanes])[0]
            self.battles_done = prior_battles + self.evaluator.battles
            if (abs(again.damage - self.best.damage) < 0.5 and again.frames == self.best.frames
                    and again.ub_count == self.best.ub_count and again.result == self.best.result):
                self.log("复核通过：{:,}（同一次模拟）".format(int(again.damage)))
            else:
                self.log("复核不一致：{:,} → {:,}，以复核为准".format(int(self.best.damage), int(again.damage)))
                self.best = replace(again, plan=self.best.plan, steps=self.best.steps,
                                    lanes=again.lanes, actual=again.actual)

        if self.best is None:
            raise ValueError("低押搜索没有跑出任何结果")
        best = self.best
        self.log("=== 最优：{:,}（{} / {} 押，{} 帧 / {}） ===".format(
            int(best.damage), best.presses or 0, settings.max_presses, int(best.frames), self._result_text(best.result)
        ))
        for line in (() if best.steps else plan_rows(best.plan)):
            index = int(line.split(":")[0]) - 1
            name = self.names.get(self.units[index], str(self.units[index])) if index < len(self.units) else ""
            self.log("    {} {}".format(name, line))
        for step in best.steps:
            self.log("    " + step)
        self.cancelled = self.cancelled_requested
        if not self.cancelled:
            self.export = {
                "plan": [list(row) for row in best.plan],
                "damage": int(best.damage),
                "presses": best.presses or 0,
                "steps": list(best.steps),
                "frames": int(best.frames),
                "result": int(best.result),
                "lanes": [list(lane) for lane in (best.lanes or best.actual or build_lanes(best.plan, best.opportunities or self.opportunities))],
            }
        self.elapsed = time.perf_counter() - started
        return self.summary()

    def _improve_anchor(self, search) -> ZeroScore | None:
        if self.cancelled_requested:
            return None
        settings = self.settings
        parents = sorted(
            self.anchor_frontier or ([self.anchor_best] if self.anchor_best else []),
            key=lambda score: _score_key(score, settings.max_presses),
            reverse=True,
        )
        if not parents:
            return None
        start = self._anchor_turn % len(parents)
        self._anchor_turn += 1
        parents = parents[start:] + parents[:start]
        for parent in parents:
            presses = parent.presses or 0
            add_press = settings.max_presses > 0 and self._anchor_turn % 4 != 0
            variants = search.neighbors(parent, self.model_rng, settings.ub_limit, settings.batch,
                                        add_press=add_press)
            if not variants and add_press:
                add_press = False
                variants = search.neighbors(parent, self.model_rng, settings.ub_limit, settings.batch)
            if not variants:
                continue
            candidate = search.evaluate(
                variants,
                max_presses=settings.max_presses,
                min_presses=min(presses + 1, settings.max_presses) if add_press else None,
                parent=parent,
            )
            if candidate is None:
                continue
            known_presses = {item.presses or 0 for item in self.anchor_frontier}
            self._remember_anchor(candidate)
            candidate_presses = candidate.presses or 0
            if candidate_presses not in known_presses:
                self.log(f"已找到 {candidate_presses} 押候选，期望伤害 {candidate.damage:,.0f}。")
            if self.anchor_best is None or _score_key(candidate, settings.max_presses) > _score_key(
                self.anchor_best, settings.max_presses
            ):
                self.anchor_best = candidate
                self._consider_reduced(candidate)
                return candidate
        return None

    def _remember_anchor(self, score: ZeroScore | None) -> None:
        if score is None or score.result == 3 or not score.plan or not any(score.lanes[:TEAM_SIZE]):
            return
        presses = score.presses or 0
        if presses > self.settings.max_presses:
            return
        candidates = [item for item in self.anchor_frontier if item.lanes != score.lanes]
        candidates.append(score)
        by_presses = {}
        for item in sorted(candidates, key=lambda item: _score_key(item, self.settings.max_presses), reverse=True):
            count = item.presses or 0
            bucket = by_presses.setdefault(count, [])
            if len(bucket) < 4:
                bucket.append(item)
        self.anchor_frontier = [item for count in sorted(by_presses) for item in by_presses[count]]

    def _select_anchor_beam(self, scores: Sequence[ZeroScore | None]) -> list[ZeroScore]:
        candidates = [score for score in scores if score is not None and score.result != 3
                      and len(score.lanes) >= TEAM_SIZE
                      and (score.presses or 0) <= self.settings.max_presses]
        tiers: dict[int, list[ZeroScore]] = {}
        seen = set()
        ranked = sorted(candidates, key=lambda score: _score_key(score, self.settings.max_presses),
                        reverse=True)
        for score in ranked:
            tier = tiers.setdefault(score.presses or 0, [])
            if score.lanes not in seen and len(tier) < self.settings.beam_width:
                tier.append(score)
                seen.add(score.lanes)
        return [score for presses in sorted(tiers) for score in tiers[presses]]

    def _run_anchor_beam_search(self, search) -> None:
        settings = self.settings
        if not self.anchor_beam:
            self.anchor_beam = self._select_anchor_beam(
                (*self.anchor_frontier, self.anchor_best, self.best)
            )
        if search is None or not self.anchor_beam:
            self.log("分层锚点搜索没有可复现的帧轴起点。")
            return

        neighbors = {}
        start_round = max(1, self.rounds_done)
        for round_index in range(start_round, int(settings.iterations) + 1):
            if self.cancelled_requested:
                self.cancelled = True
                break
            battle_start = self.evaluator.battles
            for _ in self.anchor_beam:
                parent = self.anchor_beam[self.beam_cursor % len(self.anchor_beam)]
                self.beam_cursor += 1
                if parent.lanes not in neighbors:
                    neighbors[parent.lanes] = search.beam_neighbors(parent, settings.ub_limit)
                offset = self.beam_offsets.get(parent.lanes, 0)
                variants = neighbors[parent.lanes][offset:offset + settings.batch]
                if variants or self.cancelled_requested:
                    break
            if self.cancelled_requested or not variants:
                self.battles_done += self.evaluator.battles - battle_start
                if not self.cancelled_requested:
                    self.log("分层锚点搜索已试完当前候选束的邻居。")
                break
            children = search.evaluate(
                variants,
                max_presses=settings.max_presses,
                parent=parent,
                return_all=True,
            )
            self.beam_offsets[parent.lanes] = offset + len(variants)
            self.anchor_beam = self._select_anchor_beam((*self.anchor_beam, *children))
            neighbors = {score.lanes: neighbors[score.lanes] for score in self.anchor_beam
                         if score.lanes in neighbors}
            self.current = parent
            self.rounds_done = round_index + 1
            self.battles_done += self.evaluator.battles - battle_start
            for child in children:
                self._consider_reduced(child)
            if children:
                top = children[0]
                if self.anchor_best is None or _score_key(top, settings.max_presses) > _score_key(
                    self.anchor_best, settings.max_presses
                ):
                    self.anchor_best = top
                improved = _score_key(top, settings.max_presses) > _score_key(self.best, settings.max_presses)
                if improved:
                    self.best = top
                    self._log_round(self.rounds_done, top, improved=True)
                self._push_history(self.rounds_done, top, self.best)
            if round_index % max(1, int(settings.iterations) // 20 or 1) == 0 or round_index == start_round:
                best = self.best or parent
                self.log(
                    f"[分层锚点 {round_index}/{settings.iterations}] "
                    f"最优 {int(best.damage):,}（{best.presses or 0} 押），"
                    f"候选束 {len(self.anchor_beam)} 条，已模拟 {self.battles_done} 场。"
                )

    def _run_genetic_search(self, anchor_search) -> None:
        from .ga.engine import Evaluation, GAConfig, GenerationState, optimize

        settings = self.settings
        initial_score = max(
            self.frontier,
            key=lambda score: _score_key(score, self.settings.max_presses),
            default=None,
        )
        initial = (tuple(tuple(int(flag) for flag in row) for row in initial_score.plan)
                   if initial_score else ((),) * TEAM_SIZE)
        initial = tuple((row + (int(row[-1]) if row else 0,) * settings.ub_limit)[:settings.ub_limit]
                        for row in initial)
        pools = ((0, 1),) * TEAM_SIZE
        resume = GenerationState.from_dict(self.ga_state) if self.ga_state else None
        scores_by_genome: dict[tuple, ZeroScore] = {}
        battle_base = self.battles_done - self.evaluator.battles
        config = GAConfig(
            population=settings.population,
            generations=settings.iterations,
            islands=settings.islands,
            crossover=settings.crossover,
            mutation=settings.mutation,
            elite_count=min(2, settings.population - 1),
            migration_interval=10,
            disaster_patience=20,
            max_lane_length=settings.ub_limit,
            fingerprint_distance=None,
            seed=settings.seed,
        )

        def evaluate(genomes):
            plans = [normalise([[bool(value) for value in lane] for lane in genome]) for genome in genomes]
            scores = self.evaluator.evaluate(plans, self.opportunities)
            scores_by_genome.update(zip(genomes, scores, strict=True))
            return [
                Evaluation(
                    damage=max(0, int(round(score.damage))),
                    frames=score.frames,
                    result=score.result if score.result in (0, 1, 2) else 2,
                    ub_counts=tuple(len(row) for row in (score.actual or score.lanes)[:TEAM_SIZE]),
                )
                for score in scores
            ]

        def checkpoint(state: GenerationState) -> None:
            self.ga_state = state.to_dict()
            self.rounds_done = min(int(settings.iterations) + 1, state.generation + 1)
            best_score = scores_by_genome.get(state.best.genome, self.ga_best_score)
            if best_score is None:
                best_plan = normalise([[bool(value) for value in lane] for lane in state.best.genome])
                best_score = self.evaluator.evaluate([best_plan], self.opportunities)[0]
            self.ga_best_score = best_score
            self._remember_anchor(best_score)
            if _score_key(best_score, settings.max_presses) > _score_key(self.best, settings.max_presses):
                self.best = best_score
            self._consider_reduced(best_score)
            if anchor_search and settings.max_presses and state.generation % 2:
                if best_score.lanes and (
                    self.anchor_best is None
                    or _score_key(best_score, settings.max_presses)
                    > _score_key(self.anchor_best, settings.max_presses)
                ):
                    self.anchor_best = best_score
                candidate = self._improve_anchor(anchor_search)
                if candidate and _score_key(candidate, settings.max_presses) > _score_key(
                    self.best, settings.max_presses
                ):
                    self.best = candidate
            self.battles_done = battle_base + self.evaluator.battles
            self.current = self.best
            self._update_frontier([best_score])
            self._push_history(state.generation, best_score, self.best)
            self.log(f"[GA 第 {state.generation}/{settings.iterations} 代] 最优 {int(self.best.damage):,}"
                     f"（{self.best.presses or 0} 押），O/X 分支 {int(best_score.damage):,}，"
                     f"已评估 {state.simulations} 个候选。")

        state = optimize(
            initial=initial,
            prefix=((),) * TEAM_SIZE,
            pools=pools,
            battle_time=settings.battle_time,
            evaluator=evaluate,
            config=config,
            fixed_lengths=True,
            resume=resume,
            on_checkpoint=checkpoint,
            should_stop=lambda: self.cancelled_requested,
        )
        self.ga_state = state.to_dict()
        final_score = scores_by_genome.get(state.best.genome, self.ga_best_score)
        if final_score is None:
            winner = normalise([[bool(value) for value in lane] for lane in state.best.genome])
            final_score = self.evaluator.evaluate([winner], self.opportunities)[0]
        self.ga_best_score = final_score
        if self.best is None or _score_key(final_score, settings.max_presses) > _score_key(
            self.best, settings.max_presses
        ):
            self.best = final_score
        self.current = self.best
        self.rounds_done = min(int(settings.iterations) + 1, state.generation + 1)
        self.battles_done = battle_base + self.evaluator.battles

    # ---------- 记录 ----------

    def _consider_reduced(self, score: ZeroScore | None) -> None:
        r = self.reduced
        if not r or not r.get("complete") or not score or not score.lanes:
            return
        presses = score.presses or 0
        if (score.ub_count < math.ceil(self.baseline["reference_ub_count"] * self.settings.min_ub_ratio_pct / 100)
                or score.damage < self.baseline["reference_damage"] * (1 - self.settings.damage_drop_pct / 100)
                or presses > self.settings.max_presses
                or (r["presses"] <= self.settings.max_presses
                    and (score.damage, -presses) <= (r["damage"], -r["presses"]))):
            return
        self.reduced = {**r, "presses": presses, "damage": score.damage, "ub_count": score.ub_count,
                        "lanes": score.lanes, "actual": score.actual,
                        "auto_mode": False, "steps": list(score.steps or plan_rows(score.plan))}

    def _log_round(self, round_index: int, score: ZeroScore, *, improved: bool) -> None:
        mark = "  新的最优" if improved else ""
        self.log("[{}/{}] {} → {:,}（{} 帧 / {}）{}".format(
            min(self.rounds_done, self.rounds_total), self.rounds_total,
            ("按 UB 锚点操作" if score.steps else plan_text(score.plan)), int(score.damage), int(score.frames),
            self._result_text(score.result), mark,
        ))

    def _push_history(self, round_index: int, score: ZeroScore, best: ZeroScore) -> None:
        self.history.append({
            "round": int(round_index),
            "damage": int(score.damage),
            "frames": int(score.frames),
            "result": int(score.result),
            "plan": [list(row) for row in score.plan],
            "text": "；".join(score.steps) if score.steps else plan_text(score.plan),
            "best": int(best.damage),
        })
        if len(self.history) > 4000:
            del self.history[:1000]

    def _station_text(self) -> str:
        rows = []
        for index, unit in enumerate(self.units, start=1):
            rows.append("{} {}".format(index, self.names.get(unit, str(unit))))
        return "、".join(rows)

    def _best_settled(self, scores: Sequence[ZeroScore], best: ZeroScore) -> ZeroScore:
        for score in sorted(scores, key=_score_key, reverse=True):
            if _score_key(score, self.settings.max_presses) <= _score_key(best, self.settings.max_presses):
                break
            settled = self._settle(score)
            if settled and _score_key(settled, self.settings.max_presses) > _score_key(
                best, self.settings.max_presses
            ):
                best = settled
        return best

    def _settle_batch(self, scores: Sequence[ZeroScore]) -> list[ZeroScore]:
        """每一轮合并发送各候选的新帧轴，直到与自己的 TP 满帧一致。"""
        settled = []
        seen = [set() for _ in scores]
        pending = list(enumerate(scores))
        while pending and not self.cancelled_requested:
            candidates = []
            indices = []
            for index, score in pending:
                if score.actual:
                    settled.append(score)
                    if self.highest_settled is None or score.damage > self.highest_settled.damage:
                        self.highest_settled = score
                    continue
                lanes = tuple(map(tuple, build_lanes(score.plan, score.opportunities)))
                if lanes == score.lanes[:TEAM_SIZE]:
                    settled.append(score)
                    if self.highest_settled is None or score.damage > self.highest_settled.damage:
                        self.highest_settled = score
                elif lanes not in seen[index] and len(seen[index]) < TEAM_SIZE * self.settings.ub_limit:
                    seen[index].add(lanes)
                    indices.append(index)
                    candidates.append((score.plan, score.opportunities))
            if not candidates:
                break
            pending = list(zip(indices, self.evaluator.evaluate_candidates(candidates), strict=True))
        return settled

    def _settle(self, score: ZeroScore) -> ZeroScore | None:
        settled = self._settle_batch([score])
        return settled[0] if settled else None

    def _update_frontier(self, scores: Sequence[ZeroScore]) -> None:
        """保留高分且不同的 O/X 帧方案，避免所有候选挤在同一条退火链上。"""
        distinct = {}
        for score in (*self.frontier, *scores):
            if not score.plan or score.result == 3 or (score.presses or 0) > 0:
                continue
            behavior = (score.actual or score.lanes, score.opportunities, score.result, score.frames)
            prior = distinct.get(behavior)
            if prior is None or _score_key(score, self.settings.max_presses) > _score_key(
                prior, self.settings.max_presses
            ):
                distinct[behavior] = score
        self.frontier = sorted(
            distinct.values(),
            key=lambda score: _score_key(score, self.settings.max_presses),
            reverse=True,
        )[:12]

    def _opportunity_text(self) -> str:
        rows = []
        for index, unit in enumerate(self.units, start=1):
            frames = self.opportunities[index - 1] if index - 1 < len(self.opportunities) else ()
            rows.append("{} {} 满 {} 次".format(index, self.names.get(unit, str(unit)), len(frames)))
        return "、".join(rows)

    def _result_text(self, result: int) -> str:
        return {0: "胜利", 1: "失败", 2: "超时", 3: "撤退"}.get(int(result), "未知")

    # ---------- 状态 ----------

    def state_dict(self) -> dict:
        from dataclasses import asdict
        from .recovery import highest
        pure = highest(getattr(self.evaluator, "pure_axis", None), self._prior_pure)
        state = self.model_rng.getstate()
        return {
            "mode": "zero",
            "algorithm": self.settings.algorithm,
            "beam_width": int(self.settings.beam_width),
            "rounds_done": int(self.rounds_done),
            "rounds_total": int(self.rounds_total),
            "battles": int(self.battles_done),
            "best": self.best.to_dict() if self.best else None,
            "current": self.current.to_dict() if self.current else None,
            "frontier": [score.to_dict() for score in self.frontier],
            "stagnation_rounds": int(self.stagnation_rounds),
            "sweep_index": self.sweep_index,
            "anchor_best": self.anchor_best.to_dict() if self.anchor_best else None,
            "anchor_frontier": [score.to_dict() for score in self.anchor_frontier],
            "anchor_turn": self._anchor_turn,
            "anchor_beam": [score.to_dict() for score in self.anchor_beam],
            "beam_cursor": self.beam_cursor,
            "beam_offsets": [[lanes, offset] for lanes, offset in self.beam_offsets.items()],
            "ga_state": self.ga_state,
            "ga_best_score": self.ga_best_score.to_dict() if self.ga_best_score else None,
            "highest_settled": self.highest_settled.to_dict() if self.highest_settled else None,
            "pure_axis": asdict(pure) if pure else None,
            "reduced": self.reduced,
            "baseline": {
                **{k: v for k, v in self.baseline.items() if k.startswith("reference_")},
                "set_damage": float(self.baseline.get("set_damage") or 0.0),
                "auto_damage": float(self.baseline.get("auto_damage") or 0.0),
            },
            "opportunities": [list(row) for row in self.opportunities],
            "history": list(self.history[-200:]),
            "rng": [int(state[0]), list(int(value) for value in state[1])],
            "samples": self.settings.samples,
            "max_presses": self.settings.max_presses,
            "step_scale": self.step_scale,
        }

    def apply_state(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("mode") != "zero":
            raise ValueError("状态文件和低押模式对不上")
        if int(state.get("samples", 1)) != self.settings.samples:
            self.log("续跑：旧成绩的种子数不同，重新按当前种子数评估。")
            return
        if state.get("max_presses", 0) != self.settings.max_presses:
            self.log("续跑：最高押数已改动，按新上限重新搜索。")
            return
        if state.get("algorithm", self.settings.algorithm) != self.settings.algorithm:
            self.log("续跑：搜索算法已更改，从当前轴重新搜索。")
            return
        if int(state.get("beam_width", self.settings.beam_width)) != self.settings.beam_width:
            self.log("续跑：锚点束宽已更改，从当前轴重新搜索。")
            return
        self.step_scale = float(state.get("step_scale", 0.0))
        self.rounds_done = int(state.get("rounds_done") or 0)
        self.battles_done = int(state.get("battles") or 0)
        if state.get("best"):
            self.best = ZeroScore.from_dict(state["best"])
        if state.get("highest_settled"):
            self.highest_settled = ZeroScore.from_dict(state["highest_settled"])
        if state.get("pure_axis"):
            from .recovery import RecoveryAxis
            self._prior_pure = RecoveryAxis(**state["pure_axis"])
        if state.get("anchor_best"):
            self.anchor_best = ZeroScore.from_dict(state["anchor_best"])
        self.anchor_frontier = [
            ZeroScore.from_dict(item) for item in state.get("anchor_frontier") or ()
            if isinstance(item, dict)
        ]
        if not self.anchor_frontier:
            self._remember_anchor(self.anchor_best)
        self._anchor_turn = max(0, int(state.get("anchor_turn", 0)))
        self.anchor_beam = [
            ZeroScore.from_dict(item) for item in state.get("anchor_beam") or ()
            if isinstance(item, dict)
        ]
        self.beam_cursor = max(0, int(state.get("beam_cursor", 0)))
        self.beam_offsets = {tuple(map(tuple, lanes)): int(offset)
                             for lanes, offset in state.get("beam_offsets") or ()}
        self.ga_state = state.get("ga_state")
        if state.get("ga_best_score"):
            self.ga_best_score = ZeroScore.from_dict(state["ga_best_score"])
        if state.get("current"):
            self.current = ZeroScore.from_dict(state["current"])
        self.frontier = [
            ZeroScore.from_dict(item) for item in state.get("frontier") or ()
            if isinstance(item, dict)
        ]
        if not self.frontier:
            self.frontier = [score for score in (self.current, self.best) if score and score.plan]
        self.stagnation_rounds = max(0, int(state.get("stagnation_rounds", 0)))
        self.sweep_index = max(0, int(state.get("sweep_index", 0)))
        baseline = state.get("baseline") or {}
        self.reduced = state.get("reduced")
        self.baseline = {
            **{k: v for k, v in baseline.items() if k.startswith("reference_")},
            "set_damage": float(baseline.get("set_damage") or 0.0),
            "auto_damage": float(baseline.get("auto_damage") or 0.0),
        }
        opportunities = state.get("opportunities") or ()
        if opportunities:
            self.opportunities = tuple(tuple(int(frame) for frame in row) for row in opportunities)
        self.history = list(state.get("history") or [])
        rng = state.get("rng")
        if isinstance(rng, list) and len(rng) == 2:
            try:
                self.model_rng.setstate((int(rng[0]), tuple(int(value) for value in rng[1]), None))
            except (TypeError, ValueError):
                pass

    def summary(self, elapsed: float | None = None) -> dict:
        best = self.best
        planned = (max(1, int(self.settings.iterations)) + 1) * max(1, int(self.settings.batch)) * len(self.settings.seeds())
        return {
            "mode": "zero",
            "excel": str(getattr(self.save, "path", "")),
            "endpoint": self.settings.endpoint,
            "battle_time": int(self.settings.battle_time),
            "seed": int(self.settings.seed),
            "samples": int(self.settings.samples),
            "algorithm": self.settings.algorithm,
            "max_presses": self.settings.max_presses,
            "to_max_attr": bool(self.settings.to_max_attr),
            "iterations": int(self.settings.iterations),
            "batch": int(self.settings.batch),
            "population": int(self.settings.population),
            "islands": int(self.settings.islands),
            "beam_width": int(self.settings.beam_width),
            "ub_limit": int(self.settings.ub_limit),
            "units": [int(unit) for unit in self.units],
            "rounds_total": int(self.rounds_total),
            "rounds_done": int(self.rounds_done),
            "planned": int(planned),
            "reduced": (
                self.reduced if not self.reduced or not self.reduced.get("complete")
                or int(self.reduced.get("presses") or 0) <= self.settings.max_presses else None
            ),
            "battles": int(self.battles_done),
            "final": bool(self.best is not None and (self.current is None or
                                                       _score_key(self.best, self.settings.max_presses)
                                                       >= _score_key(self.current, self.settings.max_presses))),
            "cancelled": bool(self.cancelled),
            "baseline": {
                "reference_damage": self.baseline.get("reference_damage"),
                "reference_ub_count": self.baseline.get("reference_ub_count"),
                "set_damage": float(self.baseline.get("set_damage") or 0.0),
                "auto_damage": float(self.baseline.get("auto_damage") or 0.0),
            },
            "opportunities": [list(row) for row in self.opportunities],
            "best": {
                "ub_count": best.ub_count if best else 0,
                "presses": (best.presses or 0) if best else None,
                "plan": [list(row) for row in (best.plan if best else ())],
                "text": plan_text(best.plan) if best else "",
                "rows": plan_rows(best.plan) if best else [],
                "steps": list(best.steps) if best else [],
                "damage": int(best.damage) if best else 0,
                "actual_damage": best.first_damage if best else None,
                "expected_damage": best.first_expected if best else None,
                "frames": int(best.frames) if best else 0,
                "result": int(best.result) if best else 0,
            },
            "history": list(self.history),
            "export": self.export,
            "elapsed": float(elapsed if elapsed is not None else getattr(self, "elapsed", 0.0) or 0.0),
        }


def zero_search_scale(data: dict) -> str:
    iterations = int(data.get("iterations") or 0)
    if data.get("algorithm") == "ga":
        return f"GA {iterations} 代，种群 {data['population']}、岛屿 {data['islands']}"
    if data.get("algorithm") == "anchor_beam":
        return (f"分层锚点搜索 {iterations} 轮，每押数层保留 {data.get('beam_width', 4)} 条，"
                f"每轮最多 {int(data.get('batch') or 0)} 个候选")
    return f"退火 {iterations} 轮，每轮 {int(data.get('batch') or 0)} 个候选"


def zero_top(summary: dict, limit: int = 8) -> list[dict]:
    """刷新记录里伤害最高的几次（去重按伤害+帧）。"""
    rows = list(summary.get("history") or [])
    seen: set[tuple[int, int]] = set()
    picked: list[dict] = []
    for row in sorted(rows, key=lambda item: (-int(item.get("damage") or 0), int(item.get("frames") or 0))):
        key = (int(row.get("damage") or 0), int(row.get("frames") or 0))
        if key in seen:
            continue
        seen.add(key)
        picked.append(row)
        if len(picked) >= max(1, int(limit)):
            break
    return picked
