"""阵容搜索：把候选池里的队伍组合**全部排一遍**（含分组配额），每队试 2^n 种 AUTO/SET。

设计要点：

* 队伍固定 5 人（摸轴器的公会战接口只吃 5 人），不再有迭代/温度这类参数；
* 分组约束队内最少人数，同一角色可以满足多个组，剩余名额从整个候选池选；
* 每支队伍都把「每个人 AUTO / SET」的 2^n 种组合各打一场（`:class:`TeamEvaluator`），
  取伤害最高的那种作为这支队的分，并记下每人的操作；
* 中途取消不导出结果，靠 ``state.json`` 里的 cursor 续跑。
"""

from __future__ import annotations

import itertools
import math
import time
from bisect import insort_right
from collections import defaultdict
from dataclasses import dataclass, field, replace
from heapq import nsmallest
from pathlib import Path
from random import Random
from typing import Callable, Iterator, Mapping, Sequence

from concurrent.futures import ThreadPoolExecutor

import httpx

from .client import TuneError, _expected_damage, simulation_url
from .bootstrap import disable_client_modes, materialize_saved_modes
from .datas import unit_talent, unit_width
from .savefile import SaveFile, UNIT_FIELDS, frame_axis

ROLE_KEYS = ("unitId", "level", "rarity", "rank", "equipLevel", "skillLevel")
DEFAULT_ENDPOINT = "http://127.0.0.1:8080/simulate"
TEAM_SIZE = 5
POST_WORKERS = 4  # 同时发几个请求（服务端本身是多线程的，串行发吃不满 CPU）
RESULT_LIMIT = 100
DEFAULT_CHAIN_SHORTLIST = 512
MAX_CHAIN_SHORTLIST = 10_000
DEFAULT_CHAIN_SAMPLES_PER_UNIT = 8
DEFAULT_CHAIN_MEASURED_PCT = 25
ACCESSORIES = ("攻击", "防御", "TP")
NORMAL_EX = "武器 20 贯通、防具 12 贯通"


def normal_equipment(player: dict, kind: str) -> dict:
    """算器返回该角色可穿的三个类别，按装备表选择有目标词条的虹装。"""
    slots = player.get("exEquip")
    if not isinstance(slots, list) or len(slots) != 3 or not all(type(i) is int for i in slots):
        raise TuneError(f"算器缺少角色 {player.get('unitId')} 的 EX 装备类别")
    weapon, armor, accessory = (i // 1000 for i in slots)
    if not (4101 <= weapon <= 4110 and 4201 <= armor <= 4204 and 4301 <= accessory <= 4305):
        raise TuneError(f"角色 {player.get('unitId')} 的 EX 装备类别无法匹配黎明配装：{slots}")
    # 四条满档词条。首饰的物攻在索引 1，魔攻在索引 2。
    atk_index = 1 if accessory <= 4303 else 2
    suffix = slots[2] % 1000
    if kind == "TP":
        accessory_id, sub_index, rank = 601, 5, 0
    else:
        # 算器优先返回适合该角色属性的攻击虹饰品。
        talent = (suffix - 511) % 5 + 1 if 511 <= suffix <= 520 else unit_talent(player["unitId"])
        if talent not in range(1, 6):
            raise TuneError(f"无法识别角色 {player['unitId']} 的饰品属性")
        accessory_id = (510 if kind == "攻击" else 515) + talent
        sub_index, rank = atk_index, 5
    return {
        "exEquip": [weapon * 1000 + 511, armor * 1000 + (503 if armor == 4201 else 501),
                    accessory * 1000 + accessory_id],
        "exEquipLevel": [0, 0, 0],
        "exEquipExceedRank": [0, 5 if armor == 4201 else 0, rank],
        "exEquipSubs": {"0": [5, 4] * 4, "1": [5, 4] * 4, "2": [sub_index, 4] * 4},
    }


class RosterCancelled(RuntimeError):
    """用户点了停止。"""


# ---------------------------------------------------------------- 设置
@dataclass(frozen=True, slots=True)
class GroupSpec:
    """一个分组：成员 + 最少要上几个人（0 = 不强制，成员算进未分组）。"""

    name: str
    members: tuple[int, ...] = ()
    minimum: int = 0

    def __post_init__(self) -> None:
        name = str(self.name or "").strip()
        if not name:
            raise ValueError("分组名不能为空")
        object.__setattr__(self, "name", name)
        members = tuple(dict.fromkeys(int(unit) for unit in self.members))
        object.__setattr__(self, "members", members)
        if int(self.minimum) < 0:
            raise ValueError(f"分组 {name} 的最少人数不能是负数")
        object.__setattr__(self, "minimum", int(self.minimum))
        if self.minimum > len(members):
            raise ValueError(f"分组 {name} 只有 {len(members)} 个角色，最少人数不能大于它")

    @property
    def used(self) -> bool:
        """只有 minimum > 0 的分组才参与配额。"""
        return self.minimum > 0

    @property
    def label(self) -> str:
        if not self.used:
            return f"{self.name}（{len(self.members)} 人，不限）"
        return f"{self.name}（{len(self.members)} 人里至少 {self.minimum} 人）"

    def to_dict(self) -> dict:
        return {"name": self.name, "members": list(self.members), "minimum": self.minimum}

    @classmethod
    def from_dict(cls, data: dict) -> "GroupSpec":
        return cls(
            name=str(data.get("name") or ""),
            members=tuple(int(unit) for unit in (data.get("members") or ())),
            minimum=int(data.get("minimum") or 0),
        )


@dataclass(frozen=True, slots=True)
class RosterSettings:
    endpoint: str = DEFAULT_ENDPOINT
    battle_time: int = 90
    seed: int = 666
    samples: int = 1
    batch_size: int = 32
    timeout: float = 180.0
    pool: tuple[int, ...] = ()
    groups: tuple[GroupSpec, ...] = ()
    to_max_attr: bool = True
    verify: bool = True
    every_combo: bool = True
    accessories: tuple[str, ...] = ()
    accessory_locks: tuple[tuple[int, str], ...] = ()
    clan_ex_locks: tuple[tuple[int, tuple[int, int, int]], ...] = ()
    test_current_team: bool = False
    current_team: tuple[int, ...] = ()
    chain_teams: int = 1
    beam_width: int = 16
    chain_shortlist: int = 0
    chain_samples_per_unit: int = DEFAULT_CHAIN_SAMPLES_PER_UNIT
    chain_measured_pct: int = DEFAULT_CHAIN_MEASURED_PCT
    save_web: bool = False

    def __post_init__(self) -> None:
        if not 1 <= int(self.battle_time) <= 90:
            raise ValueError("战斗秒数必须在 1~90 之间")
        if not 1 <= int(self.samples) <= 100:
            raise ValueError("采样种子数必须在 1~100 之间")
        if not 1 <= int(self.batch_size) <= 512:
            raise ValueError("单次场次必须在 1~512 之间")
        if float(self.timeout) <= 0:
            raise ValueError("超时秒必须大于 0")
        pool = tuple(dict.fromkeys(int(unit) for unit in self.pool))
        object.__setattr__(self, "pool", pool)
        if len(pool) < TEAM_SIZE and not self.test_current_team:
            raise ValueError(f"候选角色至少要有 {TEAM_SIZE} 个（当前 {len(pool)} 个）")
        current_team = tuple(dict.fromkeys(int(unit) for unit in self.current_team))
        if self.test_current_team and len(current_team) != TEAM_SIZE:
            raise ValueError(f"测试当前阵容需要导入表格里正好 {TEAM_SIZE} 名角色")
        object.__setattr__(self, "current_team", current_team)
        chain_teams = int(self.chain_teams)
        if chain_teams not in (1, 2, 3):
            raise ValueError("连战队伍数只能是 1、2 或 3")
        if chain_teams > 1:
            if self.test_current_team:
                raise ValueError("连战搜索不能勾选测试当前阵容")
            if len(pool) < chain_teams * TEAM_SIZE:
                raise ValueError(f"搜索 {chain_teams} 队至少需要 {chain_teams * TEAM_SIZE} 个候选角色")
        object.__setattr__(self, "chain_teams", chain_teams)
        beam_width = int(self.beam_width)
        if not 1 <= beam_width <= 256:
            raise ValueError("连战分支宽度必须在 1~256 之间")
        object.__setattr__(self, "beam_width", beam_width)
        chain_shortlist = int(self.chain_shortlist)
        if not 0 <= chain_shortlist <= MAX_CHAIN_SHORTLIST:
            raise ValueError(f"连战精测上限必须在 0~{MAX_CHAIN_SHORTLIST} 之间")
        object.__setattr__(self, "chain_shortlist", chain_shortlist)
        samples_per_unit = int(self.chain_samples_per_unit)
        if not 1 <= samples_per_unit <= 100:
            raise ValueError("每名候选折算抽样队数必须在 1~100 之间")
        object.__setattr__(self, "chain_samples_per_unit", samples_per_unit)
        measured_pct = int(self.chain_measured_pct)
        if not 0 <= measured_pct <= 100:
            raise ValueError("实测直通比例必须在 0~100 之间")
        object.__setattr__(self, "chain_measured_pct", measured_pct)
        choices = tuple(dict.fromkeys(self.accessories))
        locks = {int(unit): kind for unit, kind in dict(self.accessory_locks).items()}
        if any(kind not in ACCESSORIES for kind in (*choices, *locks.values())):
            raise ValueError("饰品须为攻击、防御或 TP")
        object.__setattr__(self, "accessories", choices)
        object.__setattr__(self, "accessory_locks", tuple(sorted(locks.items())))
        clan_locks = {}
        for unit, stars in dict(self.clan_ex_locks).items():
            if (not isinstance(stars, (tuple, list)) or len(stars) != 3
                    or any(type(s) is not int or not -1 <= s <= 5 for s in stars)):
                raise ValueError("会战 EX 的武器、防具、首饰各需一个 -1 至 5 的整数")
            clan_locks[int(unit)] = tuple(stars)
        object.__setattr__(self, "clan_ex_locks", tuple(sorted(clan_locks.items())))
        groups = tuple(self.groups)
        names = [group.name for group in groups]
        if len(set(names)) != len(names):
            raise ValueError("分组名不能重复")
        object.__setattr__(self, "groups", groups)

    # -------------------------------------------------------- 派生
    @property
    def candidate_pool(self) -> tuple[int, ...]:
        """实际参与阵容枚举和候选预载的角色。"""
        return self.current_team if self.test_current_team else self.pool

    def seeds(self) -> tuple[int, ...]:
        seed = int(self.seed)
        return (seed,) + tuple((abs(seed) + index) % (2**31 - 1) for index in range(1, int(self.samples)))

    def to_dict(self) -> dict:
        return {
            "endpoint": self.endpoint,
            "battle_time": int(self.battle_time),
            "seed": int(self.seed),
            "samples": int(self.samples),
            "batch_size": int(self.batch_size),
            "timeout": float(self.timeout),
            "pool": list(self.pool),
            "groups": [group.to_dict() for group in self.groups],
            "to_max_attr": bool(self.to_max_attr),
            "verify": bool(self.verify),
            "every_combo": bool(self.every_combo),
            "accessories": list(self.accessories),
            "accessory_locks": dict(self.accessory_locks),
            "clan_ex_locks": dict(self.clan_ex_locks),
            "test_current_team": bool(self.test_current_team),
            "current_team": list(self.current_team),
            "chain_teams": self.chain_teams,
            "beam_width": self.beam_width,
            "chain_shortlist": self.chain_shortlist,
            "chain_samples_per_unit": self.chain_samples_per_unit,
            "chain_measured_pct": self.chain_measured_pct,
            "save_web": self.save_web,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RosterSettings":
        known = set(cls.__slots__)
        unknown = set(data) - known - {"boss_hp"}
        if unknown:
            raise ValueError(f"配置里有不认识的字段：{'、'.join(sorted(unknown))}")
        return cls(
            endpoint=str(data.get("endpoint") or DEFAULT_ENDPOINT),
            battle_time=int(data.get("battle_time") or 90),
            seed=int(data.get("seed") if data.get("seed") is not None else 666),
            samples=int(data.get("samples") or 1),
            batch_size=int(data.get("batch_size") or 32),
            timeout=float(data.get("timeout") or 180.0),
            pool=tuple(int(unit) for unit in (data.get("pool") or ())),
            groups=tuple(
                GroupSpec.from_dict(item) if isinstance(item, dict) else GroupSpec(str(item))
                for item in (data.get("groups") or ())
            ),
            to_max_attr=bool(data.get("to_max_attr", True)),
            verify=bool(data.get("verify", True)),
            every_combo=bool(data.get("every_combo", True)),
            accessories=data.get("accessories", ()), accessory_locks=data.get("accessory_locks", ()),
            clan_ex_locks=data.get("clan_ex_locks", ()),
            test_current_team=bool(data.get("test_current_team", False)),
            current_team=tuple(int(unit) for unit in (data.get("current_team") or ())),
            chain_teams=int(data.get("chain_teams") or 1),
            beam_width=int(data.get("beam_width") or 16),
            chain_shortlist=int(data.get("chain_shortlist") or 0),
            chain_samples_per_unit=data.get("chain_samples_per_unit", DEFAULT_CHAIN_SAMPLES_PER_UNIT),
            chain_measured_pct=data.get("chain_measured_pct", DEFAULT_CHAIN_MEASURED_PCT),
            save_web=bool(data.get("save_web", False)),
        )

    def with_changes(self, **changes) -> "RosterSettings":
        return replace(self, **changes)


# ---------------------------------------------------------------- 枚举
def accessory_options(settings, team, clan):
    if clan:
        return ()
    locks = dict(settings.accessory_locks)
    return tuple((locks[u],) if u in locks else settings.accessories or ("攻击",) for u in team)


def accessory_text(team, kinds, names=None, *, clan_ex_locks=()):
    if not kinds:
        locks = {int(u): stars for u, stars in dict(clan_ex_locks).items()}
        if locks:
            parts = []
            for unit in lineup_order(team):
                if unit in locks:
                    slots = "/".join("不穿" if s == -1 else f"{s}星" for s in locks[unit])
                    parts.append(f"{(names or {}).get(unit, unit)}({slots})")
            if parts:
                return "武器/防具/首饰：" + "、".join(parts)
        return "会战 EX"
    by_unit = dict(zip(team, kinds, strict=True))
    return "、".join(f"{(names or {}).get(u, u)}({by_unit[u]})" for u in lineup_order(team))


def fixed_groups(settings: RosterSettings) -> tuple[GroupSpec, ...]:
    """真正参与配额的分组：设了最少人数，包括候选池暂时无法满足的分组。"""
    return tuple(
        group
        for group in settings.groups
        if group.used
    )


def group_members(settings: RosterSettings, group: GroupSpec) -> tuple[int, ...]:
    """分组里同时也在候选池里的角色（分组本身可以写得比候选池大）。"""
    pool = set(settings.candidate_pool)
    return tuple(sorted(unit for unit in group.members if unit in pool))


def grouped_units(settings: RosterSettings) -> set[int]:
    """所有被某个生效分组覆盖的候选角色。"""
    return {unit for group in fixed_groups(settings) for unit in group_members(settings, group)}


def ungrouped(settings: RosterSettings) -> tuple[int, ...]:
    """候选池里不属于任何分组的角色（补位用）。"""
    taken = grouped_units(settings)
    return tuple(unit for unit in settings.candidate_pool if unit not in taken)


def team_quota(settings: RosterSettings) -> int:
    """所有分组要占掉的座位数（没设最少人数的分组不算）。"""
    return sum(group.minimum for group in fixed_groups(settings))


def _allocations(settings: RosterSettings):
    """按相同的分组归属归类，枚举各类人数；计数与实际组队使用同一套约束。"""
    if settings.test_current_team:
        yield ((settings.current_team, TEAM_SIZE),)
        return
    groups = fixed_groups(settings)
    memberships = [set(group.members) for group in groups]
    buckets = {}
    for unit in settings.candidate_pool:
        key = tuple(i for i, group in enumerate(memberships) if unit in group)
        buckets.setdefault(key, []).append(unit)
    # 先分配跨组角色，后面无法满足的配额可以提前剪掉。
    ordered = sorted(buckets.items(), key=lambda item: -len(item[0]))
    remaining = [sum(unit in group for unit in settings.candidate_pool) for group in memberships]

    def visit(i, seats, needs, available, chosen):
        if any(need > seats or need > avail for need, avail in zip(needs, available)):
            return
        if seats == 0:
            yield chosen
            return
        if i == len(ordered):
            return
        covered, units = ordered[i]
        after = list(available)
        for j in covered:
            after[j] -= len(units)
        for n in range(min(seats, len(units)) + 1):
            rest = list(needs)
            for j in covered:
                rest[j] = max(0, rest[j] - n)
            part = ((units, n),) if n else ()
            yield from visit(i + 1, seats - n, rest, after, chosen + part)

    yield from visit(0, TEAM_SIZE, [group.minimum for group in groups], remaining, ())


def team_count(settings: RosterSettings) -> int:
    return sum(math.prod(math.comb(len(units), n) for units, n in allocation)
               for allocation in _allocations(settings))


def iter_teams(settings: RosterSettings) -> Iterator[tuple[int, ...]]:
    """逐支生成，避免为大候选池预先保存组合列表。"""
    def expand(allocation, i, picked):
        if i == len(allocation):
            yield picked
            return
        units, n = allocation[i]
        for part in itertools.combinations(units, n):
            yield from expand(allocation, i + 1, picked + part)

    for allocation in _allocations(settings):
        yield from expand(allocation, 0, ())


# ---------------------------------------------------------------- 评估
@dataclass(frozen=True, slots=True)
class TeamScore:
    damage: int
    frames: int
    result: int
    toggles: tuple[bool, ...] = ()
    accessories: tuple[str, ...] = ()
    final_hp_by_seed: tuple[dict[int, int], ...] = ()
    initial_hp_by_seed: tuple[dict[int, int], ...] = ()
    ex_equipment: tuple[tuple[int, ...], ...] = ()

    @property
    def is_win(self) -> bool:
        return self.result == 0

    def to_dict(self) -> dict:
        return {
            "damage": int(self.damage),
            "frames": int(self.frames),
            "result": int(self.result),
            "toggles": [bool(flag) for flag in self.toggles],
            "accessories": list(self.accessories),
            "final_hp_by_seed": list(self.final_hp_by_seed),
            "initial_hp_by_seed": list(self.initial_hp_by_seed),
            "ex_equipment": [list(items) for items in self.ex_equipment],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TeamScore":
        return cls(
            damage=int(data.get("damage") or 0),
            frames=int(data.get("frames") or 0),
            result=int(data.get("result") if data.get("result") is not None else -1),
            toggles=tuple(bool(flag) for flag in (data.get("toggles") or ())),
            accessories=tuple(data.get("accessories") or ()),
            final_hp_by_seed=tuple(
                {int(enemy_id): int(hp) for enemy_id, hp in row.items()}
                if isinstance(row, dict) else {}
                for row in (data.get("final_hp_by_seed") or ())
            ),
            initial_hp_by_seed=tuple(
                {int(enemy_id): int(hp) for enemy_id, hp in row.items()}
                if isinstance(row, dict) else {}
                for row in (data.get("initial_hp_by_seed") or ())
            ),
            ex_equipment=tuple(tuple(items) for items in data.get("ex_equipment", ())),
        )


def toggle_text(toggles: Sequence[bool]) -> str:
    """展开写：O = SET（一有机会就按）、X = AUTO（角色自己找时机）。"""
    return "、".join("SET（O）" if flag else "AUTO（X）" for flag in toggles) or "全部 AUTO"


def combo_text(toggles: Sequence[bool]) -> str:
    """紧凑写法：O = SET、X = AUTO（以前用 S / A，容易和「上/下」等说法混）。"""
    return "".join("O" if flag else "X" for flag in toggles)


# ------------------------------------------------------- 站位（真实排列）
def lineup_order(units: Sequence[int], *, width=None) -> tuple[int, ...]:
    """按游戏里的真实站位排（1 号位在最前）。

    战斗日志回放（``ExcelHelper.cs`` 里 ``OrderBy(searchAreaWidth).ThenBy(unitId)``）
    就是这么排的，所以「攻击范围小的在前、相同的按 unitId」＝游戏里的站位顺序。
    队伍里的排列顺序只是我们枚举出来的先后，跟站位无关。
    """
    getter = width or unit_width

    def key(unit: int) -> tuple[int, int]:
        value = getter(unit)
        return (int(value) if value is not None else 10**6 + int(unit), int(unit))

    return tuple(sorted((int(unit) for unit in units), key=key))


def _flag_of(units: Sequence[int], toggles: Sequence[bool], unit: int) -> bool:
    pairs = [int(item) for item in units]
    if int(unit) not in pairs:
        return False
    index = pairs.index(int(unit))
    return bool(toggles[index]) if index < len(toggles) else False


def lineup_names(units: Sequence[int], names: dict[int, str] | None = None, *, width=None) -> str:
    """按站位排好的名字串。"""
    labels = names or {}
    return "、".join(str(labels.get(int(unit)) or unit) for unit in lineup_order(units, width=width))


def lineup_combo(units: Sequence[int], toggles: Sequence[bool], *, width=None) -> str:
    """紧凑 OX，但按站位排（不是队伍里的排列顺序）。"""
    flags = [_flag_of(units, toggles, unit) for unit in lineup_order(units, width=width)]
    return combo_text(flags)


def lineup_text(
    units: Sequence[int],
    toggles: Sequence[bool],
    names: dict[int, str] | None = None,
    *,
    width=None,
) -> str:
    """按实际站位列出每人的 O/X。"""
    labels = names or {}
    parts = []
    for unit in lineup_order(units, width=width):
        label = str(labels.get(int(unit)) or unit)
        flag = "O" if _flag_of(units, toggles, unit) else "X"
        parts.append(f"{label}({flag})")
    return "、".join(parts)


class TeamEvaluator:
    """把一支队伍发给摸轴器打一场（满属性），每队再试 2^n 种 AUTO/SET。"""

    def __init__(self, save: SaveFile, settings: RosterSettings, *, log=print):
        self.save = save
        self.settings = settings
        self.log = log
        self.endpoint = simulation_url(settings.endpoint)
        self.battles = 0
        self._client = httpx.Client(timeout=float(settings.timeout))
        self.cancelled = lambda: False
        self._template = [dict(player) for player in save.players]
        self._originals = {player["unitId"]: player for player in save.players}
        self._max_players: dict[int, dict] = {}
        self.highest_replay = None
        self.post_workers = POST_WORKERS
        self.progress_callback = None
        self._context = save.request_context(battle_time=int(settings.battle_time), battle_seed=int(settings.seed))
        self.expected_damage = True
        self._clan_ex_locks = dict(settings.clan_ex_locks) if save.is_clan_battle else {}
        self._explicit_players = not save.is_clan_battle or not settings.to_max_attr or bool(self._clan_ex_locks)
        self.preserve_saved_players = False

    def use_saved_players(self) -> None:
        self.preserve_saved_players = True
        self._explicit_players = True

    # -------------------------------------------------------- 出口
    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "TeamEvaluator":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # -------------------------------------------------------- 组请求
    def team_players(self, units: Sequence[int], accessories=()) -> list[dict]:
        if self._explicit_players and (not self.preserve_saved_players or not self.save.is_clan_battle
                                       or self._clan_ex_locks):
            self._prepare_players(units)
        players = []
        for index, unit in enumerate(units):
            template = self._template[index % len(self._template)]
            player = {key: template[key] for key in ROLE_KEYS if key in template}
            player["unitId"] = unit
            if self._explicit_players:
                trained = self._max_players.get(unit, {})
                if self.preserve_saved_players:
                    player = dict(self._originals[unit])
                else:
                    player = dict(trained if self.settings.to_max_attr else self._originals.get(unit, player))
                if self.save.is_clan_battle:
                    if not self.preserve_saved_players:
                        player.update({k: v for k, v in trained.items() if k.startswith("exEquip")})
                    if unit in self._clan_ex_locks:
                        stars = self._clan_ex_locks[unit]
                        ids = trained.get("exEquip") or []
                        saved_ids = player.get("exEquip") or ()
                        if self.preserve_saved_players and len(saved_ids) == len(ids) == 3:
                            ids = [saved or default for saved, default in zip(saved_ids, ids)]
                        if len(ids) != 3 or any(s >= 0 and not item for s, item in zip(stars, ids)):
                            raise TuneError(f"算器缺少角色 {unit} 的会战 EX 装备")
                        player["exEquip"] = [item if s >= 0 else 0 for s, item in zip(stars, ids)]
                        player["exEquipLevel"] = [max(0, s) for s in stars]
                        if self.preserve_saved_players and "exEquipSubs" in trained:
                            player["exEquipSubs"] = trained["exEquipSubs"]
                else:
                    player.update(normal_equipment(trained, accessories[index]))
            players.append(player)
        return players

    def _prepare_players(self, units) -> None:
        missing = [unit for unit in dict.fromkeys(units) if unit not in self._max_players]
        for start in range(0, len(missing), TEAM_SIZE):
            team = missing[start:start + TEAM_SIZE]
            team = list(dict.fromkeys([*team, *self.save.unit_ids]))[:TEAM_SIZE]
            body = dict(self._context, PlayerList=[{"unitId": unit} for unit in lineup_order(team)],
                        BattleTime=1, ToMaxUnitAttr=True, CalcStats=1, NeedOnceResult=True,
                        IsSkipping=True, UBExecTimeList=[], IsAutoMode=True, SetToggles=[False] * TEAM_SIZE)
            reply = self._fetch([body])[0]
            self._item(reply, body, 0)
            profiles = reply.get("PlayerList")
            if (not isinstance(profiles, list) or len(profiles) != TEAM_SIZE
                    or any(not isinstance(p, dict) for p in profiles)
                    or {p.get("unitId") for p in profiles} != set(team)):
                raise TuneError("算器没有返回该队五人的练度与 EX 装备")
            for profile in profiles:
                player = {key: profile[key] for key in UNIT_FIELDS if key in profile}
                self._max_players[player["unitId"]] = player

    def warm_pool(self, cancelled):
        """一次引入最多五个新角色。预加载场次不参加正式排名。"""
        units = self.settings.candidate_pool
        if len(units) <= TEAM_SIZE:
            return 0
        completed = 0
        for start in range(0, len(units), TEAM_SIZE):
            if cancelled():
                break
            team = tuple(dict.fromkeys((*units[start:start + TEAM_SIZE], *units[:TEAM_SIZE])))[:TEAM_SIZE]
            if self._explicit_players:
                self._prepare_players(team)
            else:
                request = self.request_for(team, toggles=(True,) * TEAM_SIZE)
                request.update(BattleTime=1, NeedOnceResult=False)
                self._post([request])
            completed += min(TEAM_SIZE, len(units) - start)
        return completed

    def combos(self, size: int = TEAM_SIZE) -> list[tuple[bool, ...]]:
        """一支队伍要试的 AUTO / SET 组合。

        ``every_combo`` 打开时是每人两种、5 人共 32 种；关掉时默认**全 SET**。

        实测（8099，同一支队伍、同一个种子、都按满属性算）：
        - 不带帧轴 + 全 SET（O）= 100,978,474 —— `SetToggles` 只决定 `pressing`，和帧轴无关
        - 不带帧轴 + 全 AUTO（X）= 149,119,769 —— 要开 `IsAutoMode`，角色才会自己按 UB
        - 不带帧轴 + 既不开 AUTO 也不 SET = 40,505,442 —— 根本不放 UB，所以 AUTO 必须开 `IsAutoMode`
        - 带轴里的帧 = 363,472,384 —— 那是「帧模式」的手动刀表，不是 AUTO / SET，阵容搜索一律不用
        """
        size = max(1, int(size))
        if not self.settings.every_combo:
            # 不逐个试：默认全 SET（SET = 一有机会就按，和帧轴无关）
            return [(True,) * size]
        return [tuple(bool(flag) for flag in flags) for flags in itertools.product((False, True), repeat=size)]

    def request_for(self, units: Sequence[int], seed: int | None = None,
                   toggles: Sequence[bool] = (), accessories=(),
                   boss_current_hp: int | None = None,
                   boss_hps: Mapping[int, int] | None = None) -> dict:
        # SetToggles[i] 在服务器里是按「站位槽位」生效的（内部按 searchAreaWidth 排序后
        # ``playerUnitCtrl[i].pressing = allSet || setToggles[i]``），跟 PlayerList 里的先后无关。
        # 实测：同一组 toggles 换队伍顺序，伤害只跟「第几个位置是 true」有关（只花音 SET =
        # 只涅妃 SET 当两者都排在第 1 位时结果完全相同）。所以请求一律按站位排、toggles 跟着排，
        # 这样「第 K 位是 O」就真的是那个站位的角色 SET。
        order = lineup_order(tuple(int(unit) for unit in units))
        flags = tuple(_flag_of(units, toggles, unit) for unit in order)
        ordered_gear = ()
        if not self.save.is_clan_battle:
            if not accessories:
                accessories = tuple(row[0] for row in accessory_options(self.settings, units, False))
            by_unit = dict(zip(units, accessories, strict=True))
            ordered_gear = tuple(by_unit[u] for u in order)
        body = dict(self._context)
        body["Settings"] = {**self._context["Settings"], "RandomSeed": int(self.settings.seed if seed is None else seed)}
        body.update(
            PlayerList=self.team_players(order, ordered_gear),
            CalcStats=1,
            IsSkipping=True,
            ToMaxUnitAttr=not self._explicit_players,
            # 轴里的帧是「帧模式」的手动刀表，不是 AUTO / SET，阵容搜索一律不带
            UBExecTimeList=[],
            SemanUBExecTimeList=[],
            SemanUBSequenceData=[],
            UseSequenceUB=False,
            IsSemanMode=False,
            # 有一个人是 AUTO 就开 AUTO 模式：没设 SET 的靠它自己按（全 SET 时开不开都一样）
            IsAutoMode=any(not bool(flag) for flag in flags),
            IsSetMode=False,
            SetToggles=[bool(flag) for flag in flags],
            NeedOnceResult=self.expected_damage,
        )
        if boss_current_hp is not None:
            if int(boss_current_hp) <= 0:
                raise ValueError("Boss 当前 HP 必须大于 0")
            body["BossCurrentHp"] = int(boss_current_hp)
        if boss_hps is not None:
            values = {int(enemy_id): int(hp) for enemy_id, hp in boss_hps.items()}
            if any(enemy_id <= 0 or hp < 0 for enemy_id, hp in values.items()):
                raise ValueError("Boss HP 映射需要正数 enemy_id 和非负 HP")
            body["BossHpByEnemyId"] = values
        return body

    # -------------------------------------------------------- 打分
    def evaluate_one(self, units: Sequence[int], toggles: Sequence[bool]) -> TeamScore:
        """只打一支队伍的一种组合（界面「试这队」用）。"""
        scores = self.evaluate([tuple(int(unit) for unit in units)], combos_override=[tuple(toggles)])
        return scores[0]

    def evaluate(
        self,
        teams: Sequence[Sequence[int]],
        combos_override: Sequence[Sequence[bool]] | None = None,
    ) -> list[TeamScore]:
        """每支队伍试完所有 AUTO/SET 组合（×种子），取伤害最高的那种。"""
        combos = self.combos() if combos_override is None else combos_override
        best = {}
        for index, score in self._scores(teams, combos):
            if index not in best or score.damage > best[index].damage:
                best[index] = score
        return [best[index] for index in range(len(teams))]

    def evaluate_from_hp(
        self,
        teams: Sequence[Sequence[int]],
        starting_hps: Sequence[Mapping[int, int] | None],
        *,
        screen: bool = False,
    ) -> list[TeamScore]:
        values = tuple(
            ({int(enemy_id): int(hp) for enemy_id, hp in value.items()}
             if isinstance(value, Mapping) else None)
            for value in starting_hps
        )
        if (len(values) != len(self.settings.seeds())
                or any(hp < 0 for row in values if row is not None for hp in row.values())):
            raise ValueError("敌人起始 HP 数量须与采样种子数相同，且不能小于 0")
        seeds = self.settings.seeds()
        combos = None
        if screen:
            index = next(i for i, hps in enumerate(values) if hps is None or any(hps.values()))
            seeds = (seeds[index],)
            values = (values[index],)
            combos = [(True,) * TEAM_SIZE]
        best = {}
        for index, score in self._scores(teams, combos, boss_hp_maps_by_seed=values,
                                        seeds=seeds, first_gear=screen):
            if index not in best or score.damage > best[index].damage:
                best[index] = score
        return [best[index] for index in range(len(teams))]

    def _scores(self, teams, combos=None, *, boss_hp_maps_by_seed=None, seeds=None, first_gear=False):
        if self._explicit_players and not self.preserve_saved_players:
            self._prepare_players(itertools.chain.from_iterable(teams))
        if combos is None:
            combos = self.combos()
        options = [accessory_options(self.settings, team, self.save.is_clan_battle) for team in teams]
        if first_gear:
            options = [tuple(kinds[:1] for kinds in row) for row in options]
        plans = ((index, flags, gear) for flags in combos for index in range(len(teams))
                 for gear in itertools.product(*options[index]))
        if seeds is None:
            seeds = self.settings.seeds()
        batch = max(1, self.settings.batch_size * self.post_workers // len(seeds))
        while block := list(itertools.islice(plans, batch)):
            if self.cancelled():
                raise RosterCancelled()
            active_seed_indices = [
                seed_index for seed_index in range(len(seeds))
                if (boss_hp_maps_by_seed is None
                    or boss_hp_maps_by_seed[seed_index] is None
                    or any(boss_hp_maps_by_seed[seed_index].values()))
            ]
            requests = [self.request_for(
                teams[index], seeds[seed_index], flags, gear,
                boss_hps=(boss_hp_maps_by_seed[seed_index]
                          if boss_hp_maps_by_seed is not None else None),
            ) for index, flags, gear in block for seed_index in active_seed_indices]
            active_per_plan = len(active_seed_indices)
            for plan_index in range(len(block)):
                if active_per_plan:
                    requests[plan_index * active_per_plan]["CalcStats"] |= 2
            replies = iter(self._post(requests) if boss_hp_maps_by_seed is None
                           else self._post(requests, require_hp=True))
            for index, flags, gear in block:
                active_samples = iter(next(replies) for _ in active_seed_indices)
                samples = [
                    next(active_samples) if seed_index in active_seed_indices
                    else {
                        "damage": 0,
                        "frames": 0,
                        "result": 0,
                        "final_hp_by_enemy": dict(boss_hp_maps_by_seed[seed_index] or {}),
                        "initial_hp_by_enemy": dict(boss_hp_maps_by_seed[seed_index] or {}),
                    }
                    for seed_index in range(len(seeds))
                ]
                damage = sum(r["damage"] for r in samples) // len(seeds)
                first = samples[0]
                equipment = first.get("ex_equipment", {})
                score = TeamScore(damage,
                                  max(r["frames"] for r in samples), max(r["result"] for r in samples),
                                  tuple(flags), gear,
                                  tuple(dict(r.get("final_hp_by_enemy") or {}) for r in samples),
                                  tuple(dict(r.get("initial_hp_by_enemy") or {}) for r in samples),
                                  tuple(equipment.get(unit, ()) for unit in teams[index]) if equipment else ())
                if (first.get("replay") and
                        (self.highest_replay is None or score.damage > self.highest_replay["metric"]) and
                        all(len(set(teams[index]).intersection(g.members)) >= g.minimum
                            for g in fixed_groups(self.settings))):
                    self.highest_replay = dict(first["replay"], metric=score.damage,
                                               team=teams[index], toggles=flags, accessories=gear)
                if self.progress_callback is not None:
                    self.progress_callback(active_per_plan, score.damage)
                yield index, score

    def evaluate_all(self, units: Sequence[int]) -> list[tuple[tuple[bool, ...], TeamScore]]:
        team = tuple(map(int, units))
        if len(team) != TEAM_SIZE or len(set(team)) != TEAM_SIZE:
            raise ValueError("队伍必须由五个不同角色组成")
        combos = itertools.product((False, True), repeat=TEAM_SIZE)
        rows = [(score.toggles, score) for _, score in self._scores([team], combos)]
        return sorted(rows, key=lambda row: -row[1].damage)

    def result_save(self, team: Sequence[int], toggles: Sequence[bool], accessories=(),
                    boss_current_hp: int | None = None, seed: int | None = None,
                    boss_hps: Mapping[int, int] | None = None) -> SaveFile:
        """把首种子的实放帧和同场角色写入结果轴，避免沿用换人前的刀表。"""
        body = self.request_for(
            team, seed=seed, toggles=toggles, accessories=accessories,
            boss_current_hp=boss_current_hp, boss_hps=boss_hps,
        )
        body["CalcStats"] = 3
        players = body["PlayerList"]
        from .recovery import verifying
        candidate = _result_team(self.save, players)
        with verifying([], None, save=candidate, auto_mode=body["IsAutoMode"],
                       notes=[["队伍与 SET", lineup_combo(team, toggles)],
                              ["EX 装备", accessory_text(team, accessories, clan_ex_locks=self._clan_ex_locks)],
                              ["实放帧", "回包成功后生成"]]):
            reply = self._fetch([body])[0]
            self._item(reply, body, 0)
            if body["ToMaxUnitAttr"]:
                profiles = {p["unitId"]: p for p in reply["PlayerList"]}
                players = [{k: v for k, v in profiles[p["unitId"]].items() if k in UNIT_FIELDS} for p in players]
                candidate = _result_team(self.save, players)
            frames = frame_axis(reply["Stats"].get("UBTime"), "阵容实放 UB")
            if len(frames) < TEAM_SIZE:
                raise TuneError("算器没有返回阵容的五条实放 UB 记录")
        candidate.raw["totalDamage"] = int(round(reply["Stats"]["TotalDamage"]))
        expected = _expected_damage(reply)
        candidate.raw["exceptDamage"] = int(expected) // 10000 if expected is not None else 0
        return replace(candidate, frames=frames)

    def _post(self, requests: list[dict], *, require_hp: bool = False) -> list[dict]:
        """按 batch_size 拆成若干批并行发（POST_WORKERS 个），回包顺序与请求一致。"""
        if not requests:
            return []
        batch = max(1, int(self.settings.batch_size))
        chunks = [requests[index:index + batch] for index in range(0, len(requests), batch)]
        workers = max(1, min(self.post_workers, len(chunks)))
        if workers == 1:
            payloads = [self._fetch(chunk) for chunk in chunks]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="roster-post") as pool:
                payloads = list(pool.map(self._fetch, chunks))
        results: list[dict] = []
        for chunk, payload in zip(chunks, payloads):
            for offset, item in enumerate(payload):
                results.append(self._item(item, chunk[offset], len(results), require_hp=require_hp))
            self.battles += len(chunk)
        return results

    def _fetch(self, chunk: list[dict]) -> list[dict]:
        try:
            reply = self._client.post(self.endpoint, json=chunk)
        except httpx.HTTPError as exc:
            raise TuneError(f"接口请求失败（{type(exc).__name__}：{exc}）") from exc
        if reply.status_code >= 400:
            raise TuneError(f"接口返回 HTTP {reply.status_code}：{reply.text[:200]}")
        try:
            payload = reply.json()
        except ValueError as exc:
            raise TuneError("接口回包无法解析为 JSON") from exc
        if not isinstance(payload, list):
            raise TuneError("接口回包必须是数组（请求是数组，回包也应是数组）")
        if len(payload) != len(chunk):
            raise TuneError(f"接口返回数量与请求不匹配（请求 {len(chunk)} 项，回包 {len(payload)} 项）")
        return payload

    def _item(self, item: dict, request: dict, index: int, *, require_hp: bool = False) -> dict:
        if not isinstance(item, dict):
            raise TuneError(f"接口回包第 {index + 1} 项不是对象")
        if item.get("Success") is not True:
            raise TuneError(f"战斗失败（第 {index + 1} 项）：{item.get('Message')}")
        seed = int(request["Settings"]["RandomSeed"])
        current = item.get("CurrentSeed")
        if type(current) is not int or current != seed:
            raise TuneError(f"接口回包的 CurrentSeed 与固定战斗种子不符（第 {index + 1} 项）")
        stats = item.get("Stats")
        if not isinstance(stats, dict) or "TotalDamage" not in stats:
            raise TuneError("接口回包里没有 Stats.TotalDamage")
        expected = _expected_damage(item)
        damage = expected if self.expected_damage else None
        if damage is None:
            damage = float(stats["TotalDamage"])
        result = {
            "damage": int(round(damage)),
            "frames": int(item.get("BattleFrames") or 0),
            "result": int(item.get("Result") if item.get("Result") is not None else -1),
            "seed": seed,
        }
        requested_hp = request.get("BossCurrentHp")
        requested_hps = request.get("BossHpByEnemyId")
        if require_hp or requested_hp is not None or requested_hps is not None:
            validation = item.get("Validation")
            enemy_ids = request.get("GuildEnemyList") or ()
            if (not isinstance(validation, dict) or validation.get("Checked") is not True
                    or validation.get("SupportsSimpleGuildHpCheck") is not True):
                raise TuneError("算器没有返回连战所需的 HP 快照，请更新 PCRCalculator 服务")
            snapshots = validation.get("EnemyHpSnapshots")
            if not isinstance(snapshots, list):
                raise TuneError("算器没有返回逐敌人 HP 快照，请更新 PCRCalculator 服务")
            required_ids = set(enemy_ids)
            overrides = {int(key): value for key, value in (requested_hps or {}).items()}
            if requested_hp is not None and requested_hps is None:
                if not enemy_ids or validation.get("MainEnemyId") != enemy_ids[0]:
                    raise TuneError("算器回包的主 Boss 与请求不一致")
                overrides[enemy_ids[0]] = requested_hp
            required_ids.update(overrides)
            final_hps = {}
            initial_hps = {}
            for snapshot in snapshots:
                if not isinstance(snapshot, dict) or type(snapshot.get("EnemyId")) is not int:
                    continue
                enemy_id = snapshot["EnemyId"]
                if enemy_id not in required_ids:
                    continue
                final_hp = snapshot.get("FinalHp")
                initial_hp = snapshot.get("InitialCurrentHp")
                max_hp = snapshot.get("InitialMaxHp")
                if (type(final_hp) is not int or type(initial_hp) is not int
                        or type(max_hp) is not int or not 0 <= initial_hp <= max_hp
                        or not 0 <= final_hp <= max_hp or enemy_id in initial_hps):
                    raise TuneError(f"算器回包的敌人 {enemy_id} HP 无效")
                final_hps[enemy_id] = final_hp
                initial_hps[enemy_id] = initial_hp
            for enemy_id in sorted(required_ids):
                if enemy_id not in initial_hps:
                    raise TuneError(f"算器回包缺少敌人 {enemy_id} 的 HP 快照")
                if enemy_id in overrides and initial_hps[enemy_id] != overrides[enemy_id]:
                    raise TuneError(f"算器未按请求设置敌人 {enemy_id} 的初始 HP")
            result["final_hp_by_enemy"] = final_hps
            result["initial_hp_by_enemy"] = initial_hps
        if request["CalcStats"] & 2 and seed == self.settings.seed:
            frames = stats.get("UBTime")
            players = request["PlayerList"]
            if request["ToMaxUnitAttr"]:
                profiles = {p["unitId"]: p for p in item.get("PlayerList") or ()}
                players = [{k: v for k, v in profiles[p["unitId"]].items() if k in UNIT_FIELDS}
                           for p in players if p["unitId"] in profiles]
            if self.settings.chain_teams == 1:
                result["ex_equipment"] = {
                    p["unitId"]: tuple(p["exEquip"][:3]) for p in players if isinstance(p.get("exEquip"), list)
                }
            if len(players) == TEAM_SIZE and isinstance(frames, list) and len(frames) >= TEAM_SIZE:
                result["replay"] = dict(players=players, frames=frames, damage=round(stats["TotalDamage"]),
                                        expected=expected)
        return result


# ---------------------------------------------------------------- 结果轴
def _result_team(save, players):
    from copy import deepcopy
    raw = deepcopy(save.raw)
    group = raw["playerGroupData"]
    group["playerData"]["playrCharacters"] = players
    group["SemanUBExecTimeData"] = []
    group["SemanUBSequenceData"] = []
    raw.pop("exequipImages", None)
    return replace(save, raw=raw, players=players, frames=[], semantic=[], sequence=None)


def save_with_team(save: SaveFile, team: Sequence[int], *, template_players: list[dict] | None = None) -> SaveFile:
    """把结果轴里的玩家换成选中的队伍（其余字段照抄原轴）。"""
    from copy import deepcopy

    raw = deepcopy(save.raw)
    group = raw["playerGroupData"]
    players = group["playerData"]["playrCharacters"]
    templates = template_players or save.players
    for index, unit in enumerate(team):
        template = templates[index % len(templates)]
        player = dict(players[index]) if index < len(players) else dict(template)
        for key in ROLE_KEYS:
            if key in template and key != "unitId":
                player[key] = template[key]
        player["unitId"] = int(unit)
        if index < len(players):
            players[index] = player
    return replace(save, raw=raw, players=[dict(player) for player in players])


def evaluate_team(
    save: SaveFile,
    settings: RosterSettings,
    team: Sequence[int],
    *,
    log: Callable[[str], None] = print,
    evaluator: TeamEvaluator | None = None,
) -> list[tuple[tuple[bool, ...], TeamScore]]:
    """把指定的一支队伍按「每人 AUTO / SET」的所有组合打一遍，返回 [(组合, 分数)]。

    和搜索时的口径一致：跑满 2^人数 种（轴里没有帧轴时退回全 AUTO）。
    """
    units = tuple(int(unit) for unit in team)
    if len(units) != TEAM_SIZE:
        raise ValueError(f"队伍必须是 {TEAM_SIZE} 个人（现在是 {len(units)} 个）")
    if len(set(units)) != len(units):
        raise ValueError("同一支队伍里不能有重复角色")
    engine = evaluator or TeamEvaluator(save, settings, log=log)
    own = evaluator is None
    try:
        results = engine.evaluate_all(units)
        for flags, score in results:
            gear = accessory_text(units, score.accessories, clan_ex_locks=settings.clan_ex_locks)
            log(f"{lineup_combo(units, flags)} {gear} → {int(score.damage):,}（战斗帧 {int(score.frames)}）")
        return results
    finally:
        if own:
            engine.close()


# ---------------------------------------------------------------- 任务
class RosterJob:
    """把所有队伍组合排完的目标。"""

    def __init__(self, save: SaveFile, settings: RosterSettings, *, log=print,
                 evaluator: TeamEvaluator | None = None, cancel=None):
        self.save = save
        self.settings = settings
        self.log = log
        self._evaluator = evaluator
        self._cancel = cancel
        self.teams_total = 0 if settings.chain_teams > 1 else team_count(settings)
        self.expected_damage = True
        self.teams_done = 0
        self.battles_done = 0
        self.battle_seconds = 0.0
        self.chunks = 0
        self.best_team: tuple[int, ...] | None = None
        self.best_score: TeamScore | None = None
        self.best_chain: list[dict] | None = None
        self._chain_checkpoint: dict | None = None
        self.reference: TeamScore | None = None
        self.cancelled = False
        self.names: dict[int, str] = {}
        self.export: dict | None = None
        self.results: list[dict] = []
        self._started = 0.0
        self._skip = 0
        self._prior_replay = None

    # -------------------------------------------------------- 出口
    @property
    def evaluator(self) -> TeamEvaluator:
        if self._evaluator is None:
            self._evaluator = TeamEvaluator(self.save, self.settings, log=self.log)
            self._evaluator.expected_damage = self.expected_damage
            self._evaluator.cancelled = lambda: self.cancelled_requested
        return self._evaluator

    @property
    def simulations(self) -> int:
        return self.battles_done

    @property
    def battles(self) -> int:
        return self.battles_done

    def cancel_run(self) -> None:
        self.cancelled = True
        if self._cancel is not None:
            self._cancel.set()

    @property
    def cancelled_requested(self) -> bool:
        return self.cancelled or bool(self._cancel is not None and self._cancel.is_set())

    def close(self) -> None:
        if self._evaluator is not None:
            self._evaluator.close()

    # -------------------------------------------------------- 主流程
    def _check_cancel(self) -> None:
        if self.cancelled_requested:
            raise RosterCancelled()

    def gear_count(self, team):
        return math.prod(map(len, accessory_options(self.settings, team, self.save.is_clan_battle)))

    def _highest_replay(self):
        items = (self._prior_replay, getattr(self._evaluator, "highest_replay", None))
        return max((r for r in items if r), key=lambda r: r["metric"], default=None)

    def recovery_axis(self):
        from .recovery import RecoveryAxis
        replay = self._highest_replay()
        if replay is None:
            return None
        team, toggles = replay["team"], replay["toggles"]
        return RecoveryAxis(replay["metric"], replay["frames"], replay["damage"], replay["expected"],
                            save=_result_team(self.save, replay["players"]),
                            notes=(lineup_text(team, toggles, self.names),
                                   accessory_text(team, replay["accessories"], self.names,
                                                  clan_ex_locks=self.settings.clan_ex_locks)))

    def _chunk_size(self) -> int:
        """一次拿几支队伍去打：刚好够铺满 POST_WORKERS 个并行请求。"""
        combos = len(self.evaluator.combos(TEAM_SIZE))
        seeds = max(1, int(self.settings.samples))
        per_team = max(1, combos * seeds)
        room = max(1, int(self.settings.batch_size)) * max(1, POST_WORKERS)
        return max(1, math.ceil(room / per_team))

    def run(self) -> dict:
        started = time.time()
        self._started = started
        materialize_saved_modes(
            self.save, endpoint=self.settings.endpoint, battle_time=self.settings.battle_time,
            seed=self.settings.seed, timeout=self.settings.timeout, log=self.log,
            resume=self.reference is not None or self.best_team is not None,
        )
        disable_client_modes(self._evaluator)
        if self.settings.chain_teams > 1:
            return self._run_chain(started)
        combos = len(self.evaluator.combos(TEAM_SIZE))
        seeds = max(1, int(self.settings.samples))
        multiple = len(self.settings.accessories) > 1 and not self.save.is_clan_battle
        total_battles = self.teams_total * combos * seeds
        self.log(f"=== 阵容搜索：共 {self.teams_total} 支队伍 × {combos} 种 AUTO/SET × {seeds} 个种子"
                 + ("，每队再遍历所选饰品组合 ===" if multiple else f" = {total_battles} 场 ==="))
        if not self.save.is_clan_battle:
            self.log(f"非会战 EX：{NORMAL_EX}，饰品 {'、'.join(self.settings.accessories or ('攻击',))}。")
        for group in self.settings.groups:
            if group.members:
                self.log(f"分组 {group.label}：{','.join(str(unit) for unit in group.members)}")
        free = ungrouped(self.settings)
        self.log(f"未分组 {len(free)} 人：{','.join(str(unit) for unit in free)}")

        if self.teams_total and not self.cancelled_requested and len(self.settings.candidate_pool) > TEAM_SIZE:
            self.log("阵容搜索：先分队载入候选角色资源，再比较各队操作。")
            count = self.evaluator.warm_pool(lambda: self.cancelled_requested)
            self.log(f"阵容搜索：已预载 {count} 名候选角色。")
        if (not self.cancelled_requested and self.reference is None and len(self.save.unit_ids) == TEAM_SIZE
                and all(unit in self.settings.candidate_pool for unit in self.save.unit_ids)):
            try:
                self.reference = self.evaluator.evaluate([self.save.unit_ids])[0]
                self.battles_done += combos * seeds * self.gear_count(self.save.unit_ids)
                self.log(f"参考（当前队伍）：期望伤害 {self.reference.damage:,} × 战斗帧 {self.reference.frames} / 结果 {self.reference.result}"
                         f"（{lineup_combo(self.save.unit_ids, self.reference.toggles)}）")
            except RosterCancelled:
                self.cancelled = True
            except TuneError as exc:  # 参考打不出来不影响搜索
                self.log(f"[warn] 参考队伍打不出来：{exc}")
        if self.cancelled_requested:
            self.cancelled = True
            self.log("已停止：没有导出任何阵容。")
            return self.summary(time.time() - started)

        chunk = self._chunk_size()
        combos_per_team = len(self.evaluator.combos(TEAM_SIZE)) * seeds
        self.log(
            f"每批最多 {chunk} 支队伍，每套配装计算 {combos_per_team} 场。第一批要等摸轴器把数据读进来并预热，"
            "通常几秒到几十秒，之后就快了。"
        )
        buffer: list[tuple[int, ...]] = []
        report_every = max(1, min(200, self.teams_total // 10 or 1))
        skip = int(self._skip)
        try:
            for index, team in enumerate(iter_teams(self.settings)):
                if index < skip:
                    continue
                buffer.append(team)
                if len(buffer) < chunk:
                    continue
                self._run_chunk(buffer)
                buffer.clear()
                self._check_cancel()
                if self.teams_done % report_every == 0 or self.teams_done == self.teams_total:
                    self._log_progress()
            if buffer:
                self._run_chunk(buffer)
                self._log_progress()
            self._check_cancel()
        except RosterCancelled:
            self.cancelled = True
            self.log(f"已停止：排了 {self.teams_done}/{self.teams_total} 支队伍，没有导出任何阵容。")
            return self.summary(time.time() - started)

        if self.best_team is None or self.best_score is None:
            raise TuneError("没有可用的队伍（候选池太小或分组约束太严）")
        self.export = {
            "team": list(self.best_team),
            "toggles": list(self.best_score.toggles),
            "accessories": list(self.best_score.accessories),
            "damage": int(self.best_score.damage),
            "frames": int(self.best_score.frames),
            "result": int(self.best_score.result),
        }
        self.log(
            f"=== 阵容搜索完成：最优期望伤害 {self.best_score.damage:,}"
            f"（{lineup_combo(self.best_team, self.best_score.toggles)}） ==="
        )
        self.log(f"最优阵容（按站位）：{lineup_names(self.best_team, self.names)}")
        self.log(f"操作：{lineup_text(self.best_team, self.best_score.toggles, self.names)}")
        gear = accessory_text(self.best_team, self.best_score.accessories, self.names,
                              clan_ex_locks=self.settings.clan_ex_locks)
        self.log(f"EX 装备：{gear}")
        self.log(f"共 {self.teams_done}/{self.teams_total} 支队伍 / {self.battles_done} 场 / 用时 {time.time() - started:.1f}s")
        return self.summary(time.time() - started)

    def _run_chain(self, started: float) -> dict:
        if not self.save.is_labyrinth_boss:
            raise TuneError("连战搜索只支持 labyrinthBossType=3 的黎明界 Boss 轴")
        seed_count = len(self.settings.seeds())
        if not self.save.enemy_ids:
            raise TuneError("时间轴没有可继承的敌人 HP 数据")
        initial_hps = (None,) * seed_count
        if self._chain_checkpoint:
            start_depth = int(self._chain_checkpoint.get("depth") or 0)
            beam = self._chain_checkpoint.get("beam") or []
            finished = self._chain_checkpoint.get("finished") or []
            self.log(f"连战续跑：从第 {start_depth + 1} 队继续，保留 {len(beam)} 个分支。")
        else:
            start_depth = 0
            beam = [{"used": (), "teams": [], "hps": initial_hps, "frames": 0}]
            finished = []
            self._chain_checkpoint = {
                "depth": 0, "beam": beam, "finished": finished,
                "teams_done": 0, "teams_total": 0,
            }
        self.log(
            f"=== 黎明界连战搜索：{self.settings.chain_teams} 队，首队使用时间轴 HP，"
            f"每层保留 {self.settings.beam_width} 个分支 ==="
        )
        if not self.save.is_clan_battle:
            self.log(f"非会战 EX：{NORMAL_EX}，饰品 {'、'.join(self.settings.accessories or ('攻击',))}。")
        self.log("连战分支按每队实测结束 HP 传递，队伍顺序作为搜索分支的一部分。")

        try:
            if len(self.settings.candidate_pool) > TEAM_SIZE:
                seen_battles = self.evaluator.battles
                count = self.evaluator.warm_pool(lambda: self.cancelled_requested)
                self.battles_done += self.evaluator.battles - seen_battles
                self.log(f"连战搜索：已预载 {count} 名候选角色。")

            chunk_size = self._chunk_size()
            for depth in range(start_depth, self.settings.chain_teams):
                checkpoint = self._chain_checkpoint
                parent_cursor = int(checkpoint.get("parent_cursor") or 0)
                last_layer = depth + 1 == self.settings.chain_teams
                limit = RESULT_LIMIT if last_layer else self.settings.beam_width
                children = nsmallest(limit, checkpoint.get("expanded", ()), key=self._chain_rank)
                checkpoint["expanded"] = children
                current_beam = checkpoint["beam"]
                current_finished = checkpoint["finished"]
                layer_shortlist = max(limit, self.settings.chain_shortlist) if self.settings.chain_shortlist else 0
                branch_shortlists = {}
                if depth == 1 and not last_layer and layer_shortlist:
                    active = [index for index, parent in enumerate(current_beam, start=1)
                              if self._chain_has_hp(parent)]
                    if active:
                        # 中间层的分支争夺同一批晋级名额，共用精测预算。
                        per_branch, extra = divmod(max(layer_shortlist, len(active)), len(active))
                        branch_shortlists = {index: per_branch + int(offset < extra)
                                             for offset, index in enumerate(active)}
                        per_branch_text = f"{per_branch}～{per_branch + 1}" if extra else str(per_branch)
                        self.log(f"连战第 2 队：{len(active)} 个分支共用 {sum(branch_shortlists.values()):,} "
                                 f"个精测名额，每分支 {per_branch_text} 个。")
                for parent_index, parent in enumerate(current_beam, start=1):
                    if parent_index <= parent_cursor:
                        continue
                    self._check_cancel()
                    if not self._chain_has_hp(parent):
                        current_finished.append(parent)
                    else:
                        label = f"连战第 {depth + 1} 队：分支 {parent_index}/{len(current_beam)}"
                        self._run_chain_parent(
                            parent, checkpoint, limit, chunk_size, label,
                            shortlist=branch_shortlists.get(parent_index, layer_shortlist),
                            sample_limit=layer_shortlist,
                        )
                    checkpoint["parent_cursor"] = parent_index
                    checkpoint.pop("parent_total", None)
                    checkpoint.pop("team_cursor", None)
                    checkpoint.pop("shortlist", None)

                if last_layer:
                    finished = [*current_finished, *children]
                    break
                beam = children
                finished = current_finished
                self._chain_checkpoint = {
                    "depth": depth + 1,
                    "parent_cursor": 0,
                    "expanded": [],
                    "beam": beam,
                    "finished": finished,
                    "teams_done": self.teams_done,
                    "teams_total": self.teams_total,
                }
                if not beam:
                    break
                if all(not self._chain_has_hp(state) for state in beam):
                    finished = [*finished, *beam]
                    break
                self._update_chain_best(beam, finished)

            self._check_cancel()
        except RosterCancelled:
            self.cancelled = True
            self.log(f"已停止：连战搜索完成 {self.teams_done}/{self.teams_total} 个分支队伍。")
            return self.summary(time.time() - started)

        candidates = finished or beam
        if not candidates:
            raise TuneError("没有满足分组要求的连战队伍")
        best = max(
            candidates,
            key=self._chain_damage,
        )
        self._update_chain_best([best], [])
        damage = self._chain_damage(best)
        self.results = []
        for state in candidates:
            self._remember_chain(state)
        self.export = {
            "teams": self.best_chain,
            "damage": damage,
            "final_hp_by_seed": list(best["hps"]),
            "frames": best["frames"],
            "result": self.best_score.result,
        }
        remaining_hp = sum(sum(hps.values()) for hps in best["hps"]) // seed_count
        self.log(f"=== 黎明界连战完成：最终敌方剩余 HP {remaining_hp:,}，总伤害 {damage:,} ===")
        for index, team in enumerate(self.best_chain, start=1):
            initial_hp = team["initial_hp_by_seed"][0]
            final_hp = team["final_hp_by_seed"][0]
            self.log(
                f"第 {index} 队 {lineup_names(team['team'], self.names)}，"
                f"伤害 {team['damage']:,}，敌方剩余 HP "
                f"{sum(initial_hp.values()):,} → {sum(final_hp.values()):,}，"
                f"操作 {lineup_combo(team['team'], team['toggles'])}"
            )
        self.log(f"已检查 {self.teams_done}/{self.teams_total} 个分支队伍 / {self.battles_done} 场")
        return self.summary(time.time() - started)

    def _run_chain_parent(self, parent: dict, checkpoint: dict, limit: int, chunk_size: int,
                          label: str, *, shortlist: int, sample_limit: int) -> None:
        used = set(parent["used"])
        remaining = tuple(unit for unit in self.settings.candidate_pool if unit not in used)
        stage_settings = self.settings.with_changes(
            pool=remaining, chain_teams=1, test_current_team=False, current_team=(),
        )
        if "parent_total" not in checkpoint:
            total = team_count(stage_settings)
            if 0 < shortlist < total:
                checkpoint["shortlist"] = self._screen_chain_teams(
                    stage_settings, parent["hps"], total, shortlist, label, sample_limit=sample_limit,
                )
                total = len(checkpoint["shortlist"])
            self.teams_total += total
            checkpoint.update(parent_total=total, teams_total=self.teams_total)
        total = checkpoint["parent_total"]
        cursor = int(checkpoint.get("team_cursor") or 0)
        self.log(f"{label}，已评 {cursor:,}/{total:,} 支，每批最多 {chunk_size} 支。")
        children = checkpoint["expanded"]
        shortlist = checkpoint.get("shortlist")
        team_iter = iter_teams(stage_settings) if shortlist is None else map(tuple, shortlist)
        candidates = itertools.islice(team_iter, cursor, None)
        report_at = 0.0
        while teams := list(itertools.islice(candidates, chunk_size)):
            self._check_cancel()
            seen_battles = self.evaluator.battles
            scores = self.evaluator.evaluate_from_hp(teams, parent["hps"])
            for team, score in zip(teams, scores, strict=True):
                hp_after = score.final_hp_by_seed
                row = {
                    "team": list(team),
                    "toggles": list(score.toggles),
                    "accessories": list(score.accessories),
                    "damage": score.damage,
                    "frames": score.frames,
                    "result": score.result,
                    "initial_hp_by_seed": list(score.initial_hp_by_seed),
                    "final_hp_by_seed": list(hp_after),
                }
                child = {
                    "used": tuple(sorted((*used, *team))),
                    "teams": [*parent["teams"], row],
                    "hps": hp_after,
                    "frames": parent["frames"] + score.frames,
                }
                if len(children) < limit or self._chain_rank(child) < self._chain_rank(children[-1]):
                    insort_right(children, child, key=self._chain_rank)
                    del children[limit:]
            cursor += len(teams)
            self.teams_done += len(teams)
            self.battles_done += self.evaluator.battles - seen_battles
            checkpoint.update(team_cursor=cursor, teams_done=self.teams_done)
            self._update_chain_best(children[:1], checkpoint["finished"])
            now = time.monotonic()
            if now >= report_at or cursor == total:
                self.log(
                    f"{label}，已评 {cursor:,}/{total:,} 支，"
                    f"累计 {self.battles_done:,} 场，当前最高伤害 {self.best_score.damage:,}。"
                )
                report_at = now + 5
            self._check_cancel()

    def _screen_chain_teams(self, settings: RosterSettings, hps, total: int, limit: int,
                            label: str, *, sample_limit: int) -> list[tuple[int, ...]]:
        sample_size = min(total, sample_limit, settings.chain_samples_per_unit * len(settings.pool))
        rng = Random(settings.seed)
        boundaries = [i * total // sample_size for i in range(sample_size + 1)]
        indices = iter(rng.randrange(start, end) for start, end in zip(boundaries, boundaries[1:]))
        next_index = next(indices, None)
        sample = []
        self.log(f"{label}，从 {total:,} 支合法队伍抽样 {sample_size:,} 支，全 SET 单种子试算。")
        for index, team in enumerate(iter_teams(settings)):
            if index % 4096 == 0:
                self._check_cancel()
            if index == next_index:
                sample.append(team)
                next_index = next(indices, None)
                if next_index is None:
                    break

        measured = {}
        batch_size = settings.batch_size * POST_WORKERS
        for offset in range(0, len(sample), batch_size):
            self._check_cancel()
            batch = sample[offset:offset + batch_size]
            seen_battles = self.evaluator.battles
            scores = self.evaluator.evaluate_from_hp(batch, hps, screen=True)
            self.battles_done += self.evaluator.battles - seen_battles
            measured.update((team, score.damage) for team, score in zip(batch, scores, strict=True))
            self.log(f"{label}，快筛试算 {len(measured):,}/{sample_size:,} 支。")

        mean = sum(measured.values()) / len(measured)
        unit_totals = defaultdict(float)
        unit_counts = defaultdict(int)
        for team, damage in measured.items():
            for unit in team:
                unit_totals[unit] += damage - mean
                unit_counts[unit] += 1
        unit_effects = {unit: unit_totals[unit] / (unit_counts[unit] + 4) for unit in settings.pool}
        pair_totals = defaultdict(float)
        pair_counts = defaultdict(int)
        for team, damage in measured.items():
            residual = damage - mean - sum(unit_effects[unit] for unit in team)
            for left, right in itertools.combinations(sorted(team), 2):
                pair_totals[left, right] += residual
                pair_counts[left, right] += 1
        pair_effects = {pair: value / (pair_counts[pair] + 4) for pair, value in pair_totals.items()}

        # 保留一部分实测强队，再用角色与搭档分数挑其余队伍。
        measured_slots = limit * settings.chain_measured_pct // 100
        if settings.chain_measured_pct:
            measured_slots = max(1, measured_slots)
        winners = set(nsmallest(measured_slots, measured, key=lambda team: (-measured[team], team)))

        def predicted_rank(team):
            score = sum(unit_effects[unit] for unit in team)
            score += sum(pair_effects.get(pair, 0.0) for pair in itertools.combinations(sorted(team), 2))
            return -score, team

        def unmeasured_candidates():
            for index, team in enumerate(iter_teams(settings)):
                if index % 4096 == 0:
                    self._check_cancel()
                if team not in winners:
                    yield team

        selected = nsmallest(limit - len(winners), unmeasured_candidates(), key=predicted_rank)
        self.log(f"{label}，快筛完成，从 {total:,} 支保留 {limit:,} 支精测"
                 f"（实测直通 {len(winners):,} 支）。")
        return sorted(winners) + selected

    def _chain_rank(self, state: dict) -> tuple[int, tuple[int, ...]]:
        return -self._chain_damage(state), tuple(state["used"])

    def _update_chain_best(self, states, terminal) -> None:
        options = [*terminal, *states]
        if not options:
            return
        best = max(options, key=self._chain_damage)
        if not best["teams"]:
            return
        damage = self._chain_damage(best)
        result = 0 if not self._chain_has_hp(best) else int(best["teams"][-1]["result"])
        self.best_chain = best["teams"]
        self.best_team = tuple(best["teams"][0]["team"])
        self.best_score = TeamScore(
            damage=damage, frames=best["frames"], result=result,
            toggles=tuple(best["teams"][0]["toggles"]),
            accessories=tuple(best["teams"][0]["accessories"]),
            final_hp_by_seed=tuple(dict(row) for row in best["hps"]),
            initial_hp_by_seed=tuple(dict(row) for row in best["teams"][0]["initial_hp_by_seed"]),
        )

    @staticmethod
    def _chain_has_hp(state: dict) -> bool:
        hps = state.get("hps") or ()
        return any(row is None or any(int(hp) > 0 for hp in row.values()) for row in hps)

    @staticmethod
    def _chain_damage(state: dict) -> int:
        teams = state.get("teams") or []
        if not teams:
            return 0
        initial_samples = teams[0].get("initial_hp_by_seed") or []
        final_samples = state.get("hps") or []
        if not initial_samples:
            return 0
        deltas = []
        for initial, final in zip(initial_samples, final_samples, strict=True):
            enemy_ids = set(initial) | set(final)
            deltas.append(sum(int(initial.get(enemy_id, 0)) - int(final.get(enemy_id, 0))
                              for enemy_id in enemy_ids))
        return sum(deltas) // len(deltas)

    def _remember_chain(self, state: dict) -> None:
        damage = self._chain_damage(state)
        entry = {
            "team": [unit for row in state["teams"] for unit in row["team"]],
            "teams": state["teams"],
            "damage": damage,
            "frames": state["frames"],
            "result": 0 if not self._chain_has_hp(state) else int(state["teams"][-1]["result"]),
            "final_hp_by_seed": [dict(row) for row in state["hps"]],
        }
        self.results.append(entry)
        self.results.sort(key=lambda item: -int(item["damage"]))
        del self.results[RESULT_LIMIT:]

    def _run_chunk(self, teams: list[tuple[int, ...]]) -> None:
        began = time.time()
        # 原始顺序也必须一致，才能在并列最高伤害时沿用同一组 O/X。
        reference_team = tuple(self.save.unit_ids) if self.reference is not None else ()
        pending = [team for team in teams if team != reference_team]
        fresh = iter(self.evaluator.evaluate(pending) if pending else ())
        scores = [self.reference if team == reference_team else next(fresh) for team in teams]
        spent = time.time() - began
        combos = len(self.evaluator.combos(TEAM_SIZE))
        seeds = max(1, int(self.settings.samples))
        actual_battles = sum(self.gear_count(team) for team in pending) * combos * seeds
        self.battles_done += actual_battles
        self.battle_seconds += spent
        self.chunks += 1
        if self.chunks <= 3 or spent >= 2.0:
            total = time.time() - (self._started or began)
            self.log(
                f"第 {self.chunks} 批 {len(teams)} 支队伍 / {actual_battles} 场"
                f"用了 {spent:.2f} 秒（累计 {total:.1f} 秒）"
            )
        for team, score in zip(teams, scores):
            self.teams_done += 1
            improved = self.best_score is None or score.damage > self.best_score.damage
            if improved:
                self.best_score = score
                self.best_team = tuple(int(unit) for unit in team)
            self._remember(team, score)
            self.log(
                f"[{self.teams_done}/{self.teams_total}] {self._team_text(team)} → "
                f"{int(score.damage):,}（{lineup_combo(team, score.toggles)}）"
                + ("  新的最优" if improved else "")
            )

    def _remember(self, team: Sequence[int], score: TeamScore) -> None:
        """只保留伤害最高的 ``RESULT_LIMIT`` 支队伍（结果表也只列这些）。"""
        entry = {
            "team": [int(unit) for unit in team],
            "damage": int(score.damage),
            "frames": int(score.frames),
            "result": int(score.result),
            "toggles": [bool(flag) for flag in score.toggles],
            "accessories": list(score.accessories),
        }
        if score.ex_equipment:
            entry["ex_equipment"] = [list(items) for items in score.ex_equipment]
        if len(self.results) < RESULT_LIMIT:
            self.results.append(entry)
            self.results.sort(key=lambda item: -int(item["damage"]))
            return
        if int(entry["damage"]) <= int(self.results[-1]["damage"]):
            return
        self.results[-1] = entry
        self.results.sort(key=lambda item: -int(item["damage"]))

    def _team_text(self, team: Sequence[int]) -> str:
        return lineup_names(team, self.names or {})

    def _log_progress(self) -> None:
        best = self.best_score
        text = f"{best.damage:,}" if best else "-"
        combo = f"（{lineup_combo(self.best_team, best.toggles)}）" if best and self.best_team else ""
        self.log(
            f"--- 进度 {self.teams_done}/{self.teams_total}：当前最优 {text}{combo} / 已打 {self.battles_done} 场"
        )

    # -------------------------------------------------------- 产物
    def summary(self, elapsed: float) -> dict:
        export = self.export or {}
        return {
            "mode": "roster",
            "teams": [dict(item) for item in self.results],
            "excel": str(self.save.path),
            "endpoint": self.settings.endpoint,
            "battle_time": int(self.settings.battle_time),
            "seed": int(self.settings.seed),
            "samples": int(self.settings.samples),
            "teams_total": int(self.teams_total),
            "teams_done": int(self.teams_done),
            "combos": len(self.evaluator.combos(TEAM_SIZE)),
            "every_combo": bool(self.settings.every_combo),
            "gear_policy": self.gear_policy(),
            "to_max_attr": bool(self.settings.to_max_attr),
            "groups": [group.to_dict() for group in self.settings.groups],
            "pool": list(self.settings.candidate_pool),
            "chain_teams": self.settings.chain_teams,
            "hp_source": "导入时间轴和当前敌人数据",
            "beam_width": self.settings.beam_width,
            "chain_shortlist": self.settings.chain_shortlist,
            "chain_samples_per_unit": self.settings.chain_samples_per_unit,
            "chain_measured_pct": self.settings.chain_measured_pct,
            "best_chain": self.best_chain,
            "configured_pool": list(self.settings.pool),
            "test_current_team": bool(self.settings.test_current_team),
            "reference": self.reference.to_dict() if self.reference else None,
            "best_team": list(export.get("team") or self.best_team or ()),
            "best_toggles": list(export.get("toggles") or (self.best_score.toggles if self.best_score else ())),
            "final": int(export.get("damage") or (self.best_score.damage if self.best_score else 0)),
            "final_frames": int(export.get("frames") or (self.best_score.frames if self.best_score else 0)),
            "final_result": int(export.get("result") if export.get("result") is not None else (self.best_score.result if self.best_score else -1)),
            "battles": int(self.battles_done),
            "cancelled": bool(self.cancelled_requested),
            "elapsed_s": round(float(elapsed), 1),
            "export": export,
        }

    def state_dict(self) -> dict:
        return {
            "mode": "roster",
            "cursor": int(self.teams_done),
            "enumeration_version": 2,
            "highest_replay": self._highest_replay(),
            "gear_policy": self.gear_policy(),
            "expected_damage": self.expected_damage,
            "teams": list(self.results),
            "battles": int(self.battles_done),
            "best_team": list(self.best_team or ()),
            "best_score": self.best_score.to_dict() if self.best_score else None,
            "reference": self.reference.to_dict() if self.reference else None,
            "export": self.export,
            "chain_config": self._chain_config(),
            "chain_checkpoint": self._chain_checkpoint,
            "best_chain": self.best_chain,
            "teams_total": self.teams_total,
        }

    def gear_policy(self):
        if self.save.is_clan_battle:
            if self.settings.clan_ex_locks:
                return {"clan_ex_locks": {str(u): list(s) for u, s in self.settings.clan_ex_locks}}
            return "会战 EX"
        return {"choices": sorted(self.settings.accessories or ("攻击",)),
                "locks": {str(u): k for u, k in self.settings.accessory_locks}}

    def _chain_config(self) -> dict:
        config = {
            "teams": self.settings.chain_teams,
            "hp_source": "timeline",
            "beam_width": self.settings.beam_width,
            "shortlist": self.settings.chain_shortlist,
        }
        if self.settings.chain_shortlist:
            config.update(samples_per_unit=self.settings.chain_samples_per_unit,
                          measured_pct=self.settings.chain_measured_pct)
        return config

    def apply_state(self, data: dict) -> None:
        policy = data.get("gear_policy")
        legacy_clan = policy is None and self.gear_policy() == "会战 EX" and self.settings.to_max_attr
        if not legacy_clan and policy != self.gear_policy():
            self.log("配装规则已变化，重新按本次 EX 装备设置评分。")
            return
        if fixed_groups(self.settings) and data.get("enumeration_version") != 2:
            self.log("旧版分组进度使用了不同的枚举顺序，本次将重新遍历符合最少人数的队伍。")
            return
        saved_chain_config = {"shortlist": 0, **(data.get("chain_config") or {})}
        if saved_chain_config["shortlist"]:
            saved_chain_config.setdefault("samples_per_unit", DEFAULT_CHAIN_SAMPLES_PER_UNIT)
            saved_chain_config.setdefault("measured_pct", DEFAULT_CHAIN_MEASURED_PCT)
        if self.settings.chain_teams > 1 and saved_chain_config != self._chain_config():
            self.log("连战队数、HP 来源、分支宽度或快筛参数已变化，本次连战从头搜索。")
            return
        self.expected_damage = bool(data.get("expected_damage", False))
        self._prior_replay = data.get("highest_replay")
        self.results = sorted(data.get("teams", ()), key=lambda item: -int(item["damage"]))[:RESULT_LIMIT]
        self.teams_done = int(data.get("cursor") or 0)
        self.battles_done = int(data.get("battles") or 0)
        team = data.get("best_team") or []
        if team:
            self.best_team = tuple(int(unit) for unit in team)
        score = data.get("best_score")
        if isinstance(score, dict):
            self.best_score = TeamScore.from_dict(score)
            if self.settings.chain_teams == 1 and self.best_team and not self.results:
                self._remember(self.best_team, self.best_score)
        reference = data.get("reference")
        if isinstance(reference, dict):
            self.reference = TeamScore.from_dict(reference)
        self.export = data.get("export") if isinstance(data.get("export"), dict) else None
        chain_checkpoint = data.get("chain_checkpoint")
        if self.settings.chain_teams > 1 and isinstance(chain_checkpoint, dict):
            self._chain_checkpoint = chain_checkpoint
            self.teams_done = int(chain_checkpoint.get("teams_done") or 0)
            self.teams_total = int(chain_checkpoint.get("teams_total") or 0)
            self.best_chain = data.get("best_chain") or (self.export or {}).get("teams")
        self._skip = self.teams_done

    def resume(self) -> dict:
        """续跑时跳过已经打完的队伍。"""
        if self._skip:
            self.log(f"续跑：跳过前 {self._skip} 支队伍（已完成 {self._skip}/{self.teams_total}）")
        return self.run()
