"""按实际 TP、出手和跳伤事件扩展可变刀数的帧轴。"""

from __future__ import annotations

from .recovery import keep_failed_candidate, verifying

from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import chain, combinations, islice, permutations, zip_longest
import os
from random import Random
from pathlib import Path
from threading import Event
from tempfile import TemporaryDirectory

from .client import DEFAULT_ENDPOINT, SimulatorClient, TuneError
from .bootstrap import disable_client_modes, materialize_saved_modes
from .frames import base_frame, text, with_frac
from .job import JobSettings
from .report import CONFIG, REPORT_JSON, REPORT_MD, STATE, write_json
from .savefile import read_save, write_tuned_save
from .search import FRAME_CEILING, FRAME_FLOOR
from .zero import tp_ready_frames
from .zero_anchor import skill_ready_frames


DEFENSE_DAMAGE_TYPES = {"DEF": "ATK", "MAGIC_DEF": "MGC"}
ATTACK_DAMAGE_TYPES = {
    "ATK": "ATK", "PHYSICAL_DAMAGE_UP_PERCENT": "ATK",
    "MAGIC_STR": "MGC", "MAGIC_DAMAGE_UP_PERCENT": "MGC",
}
RECEIVED_DAMAGE_TYPES = {
    "RECEIVE_PHYSICAL_DAMAGE_PERCENT": ("ATK",),
    "RECEIVE_MAGIC_DAMAGE_PERCENT": ("MGC",),
    "RECEIVE_PHYSICAL_AND_MAGIC_DAMAGE_PERCENT": ("ATK", "MGC"),
}
CRITICAL_DAMAGE_TYPES = {
    "PHYSICAL_CRITICAL_DAMAGE_RATE": "ATK",
    "MAGIC_CRITICAL_DAMAGE_RATE": "MGC",
}


@dataclass(frozen=True)
class CycleSettings:
    endpoint: str = DEFAULT_ENDPOINT
    battle_time: int = 90
    seed: int = 666
    samples: int = 1
    batch_size: int = 16
    timeout: float = 180
    depth: int = 4
    width: int = 4
    candidates: int = 64
    polish_stalls: int = 0
    review_seeds: int = 0
    flat_layers: int = 4
    timing_radius: int = 0
    sweep_step: int = 0
    lock_until: int = 0

    def __post_init__(self):
        if self.depth == 0 and self.polish_stalls == 0 and self.sweep_step == 0:
            raise ValueError("搜索层数为 0 时，请启用精调或全区间扫描。")
        if not 0 <= self.timing_radius <= 24:
            raise ValueError("容错复测半径须在 0 至 24 帧之间。")
        if not 0 <= self.sweep_step <= 120:
            raise ValueError("全区间扫描步长须在 0 至 120 帧之间。")
        if not 0 <= self.lock_until <= FRAME_CEILING:
            raise ValueError("锁定前缀结束帧须在 0 至 5399 帧之间。")

    @property
    def polish_limit(self):
        return max(self.polish_stalls, int(self.sweep_step > 0))


Axis = tuple[tuple[float, ...], ...]


def axis_key(rows) -> Axis:
    return tuple(tuple(row) for row in rows)


@dataclass(frozen=True)
class Branch:
    axis: Axis
    metric: float
    counts: tuple[int, ...]
    path: tuple[str, ...]
    actual_damage: int | None = None
    expected_damage: float | None = None

    @classmethod
    def restore(cls, data):
        return cls(axis_key(data["axis"]), data["metric"], tuple(data["counts"]), tuple(data["path"]),
                   data.get("actual_damage"), data.get("expected_damage"))

    @classmethod
    def measured(cls, axis, path, outcome):
        if len(outcome.ub_frames) < 5:
            raise TuneError("算器没有返回五人的实际 UB 帧，请检查算器版本。")
        return cls(axis, outcome.metric, tuple(map(len, outcome.ub_frames[:5])), path,
                   outcome.damage, outcome.first_expected)


@dataclass(frozen=True)
class Move:
    kind: str
    role: int
    old: float | None
    new: float | None
    reason: str

    def apply(self, axis, end):
        lane = list(axis[self.role])
        if self.old is not None:
            lane.remove(self.old)
        if self.new is not None:
            frame = base_frame(self.new)
            if not FRAME_FLOOR <= frame <= end or any(base_frame(v) == frame for v in lane):
                return None
            lane.append(self.new)
            lane.sort()
        return axis[:self.role] + (tuple(lane),) + axis[self.role + 1:]

    def describe(self, names):
        old = text(self.old) if self.old is not None else "空"
        new = text(self.new) if self.new is not None else "空"
        return f"{names[self.role]} {self.kind} {old}→{new}（{self.reason}）"


def interleave(groups):
    for row in zip_longest(*groups):
        yield from (item for item in row if item is not None)


class Trace:
    def __init__(self, stats, units, enemies=()):
        self.ready = tp_ready_frames({"Stats": stats})
        cast_ready = skill_ready_frames(stats)
        self.cast_ready = (cast_ready + ((),) * len(units))[:len(units)]
        self.actual = axis_key(stats.get("UBTime") or ())
        if len(self.actual) < 5 or "TpChangeEvents" not in stats:
            raise TuneError("循环搜索需要算器返回五人实际 UB 帧和 TP 变化事件。")
        slot = {u: i for i, u in enumerate(units)}
        self.charges = []
        self.charge_batches = defaultdict(set)
        self.energy = [0.] * 5
        self.hits = defaultdict(list)
        self.edges = [set() for _ in units]
        self.party_edges = set()
        settlements = defaultdict(set)
        for e in stats.get("TpChangeEvents") or ():
            r = slot.get(e.get("TargetUnitId"))
            if r is None:
                continue
            frame = int(e["Frame"])
            self.edges[r].add(frame)
            cap = e.get("EnergyCap") or 0
            if cap:
                self.energy[r] = e["EnergyAfter"] / cap
            src = slot.get(e.get("SourceUnitId"))
            if src is not None and e.get("IsIncrease"):
                skill = e.get("SkillId")
                settlements[src, skill].add(frame)
                if src != r or e.get("OverflowDelta", 0) > 0:
                    self.charges.append((frame, src, r, e.get("OverflowDelta", 0)))
                if src != r and skill:
                    key = (src, skill, e.get("ActionId"), e.get("SetEnergyTypeName"))
                    self.charge_batches[frame, key].add(r)
        self.damage_hits = {}
        self.damage_by_source = defaultdict(dict)
        self.critical_hits = defaultdict(dict)
        self.critical_by_source = defaultdict(dict)
        self.defense_windows = []
        self.attack_windows = []
        self.exposure_windows = []
        self.critical_windows = []
        self.critical_exposure_windows = []
        self.critical_suppression_windows = []
        self.suppression_windows = []
        self.armor_windows = []
        enemy_ids = {enemy["unitId"] for enemy in enemies if isinstance(enemy, dict) and "unitId" in enemy}
        self.incoming_hits = defaultdict(int)
        direct_hits = defaultdict(list)
        for e in stats.get("HitTraceEvents") or ():
            r = slot.get(e.get("SourceUnitId"))
            recipient = slot.get(e.get("TargetUnitId"))
            if (recipient is not None and e.get("SourceUnitId") in enemy_ids
                    and e.get("Damage", 0) > 0 and not e.get("IsSlipDamage")):
                self.incoming_hits[e["Frame"], recipient] += e["Damage"]
            if r is not None and e.get("Damage", 0) > 0:
                f = e["Frame"]
                self.edges[r].add(f)
                target = e.get("TargetUnitId")
                if target is not None and target not in slot:
                    damage_type = e.get("DamageTypeName")
                    hits = self.damage_hits.setdefault((target, damage_type), {})
                    hit_key = (f, r)
                    hits[hit_key] = hits.get(hit_key, 0) + e["Damage"]
                    source_hits = self.damage_by_source[r, damage_type]
                    source_hits[hit_key] = source_hits.get(hit_key, 0) + e["Damage"]
                    critical = e.get("IsCritical") is True
                    if critical:
                        for index, key in ((self.critical_hits, (target, damage_type)),
                                           (self.critical_by_source, (r, damage_type))):
                            ranked = index[key]
                            ranked[hit_key] = ranked.get(hit_key, 0) + e["Damage"]
                    if not e.get("IsSlipDamage"):
                        settlements[r, e.get("SkillId")].add(f)
                        direct_hits[r, e.get("SkillId")].append(
                            (f, target, damage_type, e.get("ActionId"), e.get("TargetPartsIndex"),
                             e["Damage"], critical)
                        )
                self.hits[r, e.get("SkillId"), e.get("ActionId")].append(f)
        for e in stats.get("BuffDebuffEvents") or ():
            source = slot.get(e.get("SourceUnitId"))
            target = e.get("TargetUnitId")
            recipient = slot.get(target)
            kind = e.get("BuffParamKindName")
            start, end = e.get("StartFrame", 0), e.get("EndFrame", -1)
            self.party_edges.update((start, end))
            for role in (source, recipient):
                if role is not None:
                    self.edges[role].update((start, end))
            if source is not None and start > 0 and e.get("Value", 0):
                settlements[source, e.get("SkillId")].add(start)
            if target is None or start <= 0 or 0 <= end <= start:
                continue
            debuff = e.get("IsBuff") is False and e.get("Value", 0) < 0
            buff = e.get("IsBuff") is True and e.get("Value", 0) > 0
            if recipient is None and source is not None and debuff and kind in DEFENSE_DAMAGE_TYPES:
                self.defense_windows.append((start, end, source, (target, DEFENSE_DAMAGE_TYPES[kind])))
            if target in enemy_ids and buff and kind in DEFENSE_DAMAGE_TYPES:
                self.armor_windows.append((start, end, (target, DEFENSE_DAMAGE_TYPES[kind])))
            if recipient is None and debuff and kind in RECEIVED_DAMAGE_TYPES:
                self.exposure_windows.extend(
                    (start, end, source, (target, damage_type))
                    for damage_type in RECEIVED_DAMAGE_TYPES[kind]
                )
            if recipient is None and debuff and kind == "RECEIVE_CRITICAL_DAMAGE_RATE":
                self.critical_exposure_windows.extend(
                    (start, end, source, (target, damage_type)) for damage_type in ("ATK", "MGC")
                )
            if recipient is not None and source is not None and buff and kind in ATTACK_DAMAGE_TYPES:
                self.attack_windows.append((start, end, source, (recipient, ATTACK_DAMAGE_TYPES[kind])))
            if recipient is not None and source is not None and buff and kind in CRITICAL_DAMAGE_TYPES:
                self.critical_windows.append((start, end, source, (recipient, CRITICAL_DAMAGE_TYPES[kind])))
            if recipient is not None and debuff and kind in (
                "ATK", "MAGIC_STR", "PHYSICAL_DAMAGE_UP_PERCENT", "MAGIC_DAMAGE_UP_PERCENT",
            ):
                self.suppression_windows.append((start, end, (recipient, ATTACK_DAMAGE_TYPES[kind])))
            if recipient is not None and debuff and kind in CRITICAL_DAMAGE_TYPES:
                self.critical_suppression_windows.append(
                    (start, end, (recipient, CRITICAL_DAMAGE_TYPES[kind]))
                )
        settlements = {key: sorted(frames) for key, frames in settlements.items()}
        casts = [{base_frame(v) for v in lane} for lane in self.actual]
        self.skill_windows = [[] for _ in units]
        self.interrupted_windows = [[] for _ in units]
        self.ub_hits = defaultdict(list)
        observed_delays = defaultdict(set)
        interrupted = []
        for e in stats.get("SkillExecEvents") or ():
            role = slot.get(e.get("UnitId"))
            start, end = e.get("StartFrame", 0), e.get("EndFrame", 0)
            self.party_edges.update((start, end))
            if role is None:
                continue
            self.edges[role].update((start, end))
            skill = e.get("SkillId")
            if not skill or start <= 0 or end <= start:
                continue
            if start in casts[role]:
                for frame, target, damage_type, action, part, damage, critical in direct_hits[role, skill]:
                    if start <= frame < end:
                        key = (role, start, skill, action, target, damage_type, part)
                        self.ub_hits[key].append((frame, damage, critical))
                continue
            frames = settlements.get((role, skill), ())
            last = bisect_left(frames, end) - 1
            if last >= 0 and frames[last] >= start:
                self.skill_windows[role].append((start, frames[last], end))
                if end not in casts[role]:
                    observed_delays[role, skill].add(frames[last] - start)
            if end in casts[role]:
                interrupted.append((role, skill, start, end))
        for role, skill, start, end in interrupted:
            later = [start + delay + 1 for delay in observed_delays.get((role, skill), ())
                     if end <= start + delay < end + 120]
            if later:
                self.interrupted_windows[role].append((end, min(later)))
        progress = stats.get("ActionProgress") or {}
        self.progress = dict(zip(progress.get("Frames", ()), progress.get("Progress", ())))

    def opportunities(self):
        # 末次实际 UB 后仍满过 TP 的角色，可以尝试补一发。
        return sum(any(f > max(actual, default=0) for f in ready)
                   for actual, ready in zip(self.actual, self.ready))

    def earlier_hits(self, prior):
        # 同一来源、技能、动作的同一次命中；再确认相同采样帧上的动作进度有分歧。
        if not any(prior.progress.get(f) != p for f, p in self.progress.items() if f in prior.progress):
            return 0
        return sum(a < b for key, times in self.hits.items()
                   for a, b in zip(times, prior.hits.get(key, ())))


@dataclass(frozen=True)
class Suffix:
    role: int
    start: int
    tail: tuple
    reason: str
    kind: str = "重排"

    def apply(self, axis, end):
        if any(not FRAME_FLOOR <= base_frame(v) <= end for v in self.tail):
            return None
        lane = tuple(v for v in axis[self.role] if v < self.start) + self.tail
        return axis[:self.role] + (lane,) + axis[self.role + 1:]

    def describe(self, names):
        return f"{names[self.role]} 从第 {self.start} 帧起重排为 {'、'.join(map(text, self.tail))}（{self.reason}）"


def suffix_moves(axis, trace, donors):
    by_role = []
    for r, lane in enumerate(axis[:5]):
        variants = []
        # 从每一发轮流切开。借用另一场的后段，或让这一段全部在本场满 TP 时开。
        cuts = [base_frame(v) for v in lane] or [FRAME_FLOOR]
        for cut in reversed(cuts):
            tails = [(trace.ready[r], "按满 TP 帧连续释放")]
            tails += [(d[r], "借用另一开场的后段循环") for d in donors]
            for values, reason in tails:
                tail = tuple(v for v in values if v >= cut)
                if tail:
                    variants.append(Suffix(r, cut, tail, reason))
        by_role.append(variants)
    return interleave(by_role)


@dataclass(frozen=True)
class GroupMove:
    edits: tuple[Move | Suffix, ...]
    kind: str = "联动"

    def apply(self, axis, end):
        for move in self.edits:
            axis = move.apply(axis, end)
            if axis is None:
                break
        return axis

    def describe(self, names):
        return "；".join(m.describe(names) for m in self.edits)


def joint_moves(axis, trace):
    # 同时调整充能者和一名受充队友。
    pairs = []
    for frame, src, dst, overflow in reversed(trace.charges):
        if src == dst or not axis[src] or not axis[dst]:
            continue
        giver = min(axis[src], key=lambda v: abs(v - frame))
        taker = min(axis[dst], key=lambda v: abs(v - frame))
        if abs(giver - frame) > 180 or abs(taker - frame) > 180:
            continue
        ready = [f for f in trace.ready[dst] if f <= frame]
        first = (ready[-1] if ready and frame - ready[-1] <= 180 else frame - 1)
        for landing in (first, frame + 1):
            edits = (Move("调帧", src, giver, with_frac(giver, frame + 1), "等充能落地"),
                     Move("调帧", dst, taker, with_frac(taker, landing), "联动受充角色"))
            pairs.append(GroupMove(edits))
    return pairs


def group_charge_moves(axis, trace):
    """从曾同时到账的受充者中找本次可提前消耗 TP 的组合。"""
    cohorts = defaultdict(set)
    for (_, key), recipients in trace.charge_batches.items():
        if len(recipients) >= 2:
            cohorts[key].add(tuple(sorted(recipients)))
    if not cohorts:
        return
    inputs = [tuple(map(base_frame, lane)) for lane in axis[:5]]
    actual = [tuple(map(base_frame, lane)) for lane in trace.actual[:5]]
    ready = [tuple(sorted(set(lane))) for lane in trace.ready]
    groups = []
    for (frame, key), recipients in sorted(trace.charge_batches.items(), key=lambda item: -item[0][0]):
        if frame <= FRAME_FLOOR or key not in cohorts:
            continue
        dest = frame - 1
        matching = [cohort for cohort in cohorts[key] if recipients.intersection(cohort)]
        eligible = {}
        for role in sorted({role for cohort in matching for role in cohort}):
            # 完全溢出的充能可能没有事件。用已观测的满 TP 和实放消费夹住操作窗。
            last_ready = bisect_left(ready[role], dest) - 1
            if last_ready < 0:
                continue
            at = ready[role][last_ready]
            consumed = bisect_right(actual[role], frame)
            if consumed and actual[role][consumed - 1] >= at:
                continue
            index = bisect_left(inputs[role], frame)
            if index == len(inputs[role]) or inputs[role][index] > frame + 180:
                continue
            if index and inputs[role][index - 1] >= at:
                continue
            eligible[role] = axis[role][index]
        if len(eligible) < 2:
            continue
        # 同帧多人按原输入顺序排，跳过已有 UB 占用的小数尾。
        occupied = {value for lane in axis[:5] for value in lane if base_frame(value) == dest}
        free = (round(dest + n / 1000, 3) for n in range(5)
                if round(dest + n / 1000, 3) not in occupied)
        edits = {role: Move("群充联动", role, old, new, f"在第 {frame} 帧群充前消耗满 TP")
                 for (role, old), new in zip(sorted(eligible.items(), key=lambda item: (item[1], item[0])), free)}
        subsets = {
            subset for cohort in matching
            for size in range(2, len(cohort) + 1)
            for subset in combinations((role for role in cohort if role in edits), size)
        }
        groups.append([
            GroupMove(tuple(edits[role] for role in roles), "群充联动")
            for roles in sorted(subsets, key=lambda roles: (-len(roles), roles))
        ])
    yield from interleave(groups)


def phase_moves(axis, trace):
    # 将一刀移到前后较远的真实技能边界，并把队友紧随的 UB 成组平移。
    per_role = []
    for role, lane in enumerate(axis[:5]):
        per_ub = []
        for old in lane:
            f = base_frame(old)
            edges = sorted(e for e in trace.edges[role] if 8 <= abs(e - f) <= 180)
            before = [e for e in edges if e < f]
            after = [e for e in edges if e > f]
            candidates = []
            for e in dict.fromkeys(before[-1:] + after[:1] + before[:1] + after[-1:]):
                shift = e + 1 - f
                anchor = Move("换循环", role, old, with_frac(old, f + shift), "跨技能结算点")
                candidates.append(anchor)
                nearby = [(abs(other - old), r, other) for r, row in enumerate(axis[:5]) if r != role
                          for other in row if 0 <= other - old <= 120]
                if nearby:
                    _, r, other = min(nearby)
                    follow = Move("调帧", r, other, with_frac(other, base_frame(other) + shift), "跟随队友换循环")
                    candidates.append(GroupMove((anchor, follow)))
            per_ub.append(candidates)
        per_role.append(interleave(per_ub))
    return interleave(per_role)


def burst_moves(axis, trace):
    """把高伤命中往效果窗口内移一帧，或尝试移动效果来源的 UB。"""
    def shift_ub(role, event, offset, reason):
        for old in reversed(axis[role]):
            if 0 <= event - base_frame(old) <= 240:
                return Move("对齐爆发", role, old, with_frac(old, base_frame(old) + offset), reason)

    proposals = {}
    for windows, indexed_hits, label in (
        (trace.defense_windows, trace.damage_hits, "减防"),
        (trace.exposure_windows, trace.damage_hits, "易伤"),
        (trace.attack_windows, trace.damage_by_source, "增伤"),
        (trace.critical_exposure_windows, trace.critical_hits, "暴击易伤"),
        (trace.critical_windows, trace.critical_by_source, "爆伤"),
    ):
        for start, end, source, key in windows:
            for (frame, attacker), damage in indexed_hits.get(key, {}).items():
                if 0 < start - frame < 90 and (end < 0 or start + 1 < end):
                    offset = start + 1 - frame
                elif end > 0 and 0 <= frame - end < 90:
                    offset = end - 1 - frame
                else:
                    continue
                attack = shift_ub(attacker, frame, offset, f"让伤害命中进入{label}窗口")
                support = (shift_ub(source, start, -offset, f"移动{label}窗口覆盖伤害命中")
                           if source is not None else None)
                candidates = [attack, support]
                if attack is not None and support is not None and attacker != source:
                    # 分摊帧差，给两处分别移满会断循环的情况保留一条路线。
                    half = offset // 2
                    if half and half != offset:
                        candidates.append(GroupMove((
                            Move(attack.kind, attacker, attack.old,
                                 with_frac(attack.old, base_frame(attack.old) + half), attack.reason),
                            Move(support.kind, source, support.old,
                                 with_frac(support.old, base_frame(support.old) + half - offset), support.reason),
                        )))
                for move in candidates:
                    if move is not None:
                        proposals[move] = max(damage, proposals.get(move, 0))
    for windows, indexed_hits, reason in (
        (trace.armor_windows, trace.damage_hits, "让命中避开敌方防御上升"),
        (trace.suppression_windows, trace.damage_by_source, "让命中避开攻击或伤害下降"),
        (trace.critical_suppression_windows, trace.critical_by_source, "让暴击命中避开爆伤下降"),
    ):
        for start, end, key in windows:
            for (frame, attacker), damage in indexed_hits.get(key, {}).items():
                if frame < start or (end > 0 and frame >= end):
                    continue
                offsets = (start - 1 - frame, end + 1 - frame) if end > 0 else (start - 1 - frame,)
                for offset in offsets:
                    if abs(offset) < 90:
                        move = shift_ub(attacker, frame, offset, reason)
                        if move is not None:
                            proposals[move] = max(damage, proposals.get(move, 0))
    return sorted(proposals, key=proposals.get, reverse=True)


def add_burst_choices(choices, axis, trace, end, limit):
    added = 0
    for move in interleave((burst_moves(axis, trace), common_burst_moves(axis, (trace,)))):
        candidate = move.apply(axis, end)
        if candidate is None or candidate == axis or candidate in choices:
            continue
        choices[candidate] = move
        added += 1
        if added >= limit:
            break


def common_burst_moves(axis, traces):
    """求同一段 UB 命中的叠层窗口与跨种子共同窗口。"""
    if not traces:
        return []

    def windows_by_target(trace):
        windows = defaultdict(list)
        for label, events in (
            ("减防", trace.defense_windows),
            ("易伤", trace.exposure_windows),
            ("增伤", trace.attack_windows),
            ("暴击易伤", trace.critical_exposure_windows),
            ("爆伤", trace.critical_windows),
        ):
            for start, end, _, key in events:
                windows[label, key].append((start, end if end > 0 else FRAME_CEILING + 1))
        for label, events in (("防御上升", trace.armor_windows), ("减益", trace.suppression_windows),
                              ("爆伤下降", trace.critical_suppression_windows)):
            for start, end, key in events:
                windows[label, key].append((start, end if end > 0 else FRAME_CEILING + 1))
        return windows

    windows = [windows_by_target(trace) for trace in traces]
    inputs = [{base_frame(value): value for value in lane} for lane in axis[:5]]
    ranked = {}
    for key, hits in traces[0].ub_hits.items():
        role, original, _, _, target, damage_type, _ = key
        old = inputs[role].get(original)
        aligned = [sorted(trace.ub_hits.get(key, ())) for trace in traces]
        if old is None or any(len(row) != len(hits) for row in aligned):
            continue
        for hit_group in zip(*aligned, strict=True):
            available = {}
            for label, target_key in (
                ("减防", (target, damage_type)),
                ("易伤", (target, damage_type)),
                ("增伤", (role, damage_type)),
                ("暴击易伤", (target, damage_type)),
                ("爆伤", (role, damage_type)),
            ):
                if label in ("暴击易伤", "爆伤") and not all(critical for _, _, critical in hit_group):
                    continue
                common = None
                for index, (frame, _, _) in enumerate(hit_group):
                    offsets = {
                        offset
                        for start, end in windows[index].get((label, target_key), ())
                        for offset in range(max(-89, start + 1 - frame), min(90, end - frame))
                    }
                    common = offsets if common is None else common & offsets
                    if not common:
                        break
                if common:
                    available[label] = common
            coverage = {}
            for labels in (("减防", "易伤", "增伤"), ("减防", "增伤"),
                           ("易伤", "增伤"), ("减防", "易伤")):
                if all(label in available for label in labels):
                    coverage["、".join(labels)] = set.intersection(*(available[label] for label in labels))
            if len(traces) >= 2:
                coverage.update(available)
                for label, target_key in (("防御上升", (target, damage_type)),
                                          ("减益", (role, damage_type)),
                                          ("爆伤下降", (role, damage_type))):
                    if label == "爆伤下降" and not all(critical for _, _, critical in hit_group):
                        continue
                    blocked = {
                        offset
                        for index, (frame, _, _) in enumerate(hit_group)
                        for start, end in windows[index].get((label, target_key), ())
                        for offset in range(max(-89, start - frame), min(90, end - frame))
                    }
                    if 0 in blocked:
                        coverage[f"避开{label}"] = set(range(-89, 90)) - blocked
            for label, common in coverage.items():
                if not common or 0 in common:
                    continue
                nearest = min(common, key=lambda offset: (abs(offset), offset))
                # 同时试靠近原帧的选择和该连续区间的中间帧。
                low = high = nearest
                while low - 1 in common:
                    low -= 1
                while high + 1 in common:
                    high += 1
                for offset in dict.fromkeys((nearest, (low + high) // 2)):
                    dest = original + offset
                    if any(min(original, dest) <= frame <= max(original, dest)
                           for frame in inputs[role] if frame != original):
                        continue
                    kind, description = (("世界线对齐", "多种子共同") if len(traces) >= 2
                                         else ("对齐爆发", "重叠"))
                    move = Move(kind, role, old, with_frac(old, dest), f"命中对齐{description}{label}窗口")
                    ranked[move] = max(ranked.get(move, 0), min(damage for _, damage, _ in hit_group))
    return sorted(ranked, key=ranked.get, reverse=True)


def skill_timing_moves(axis, trace):
    """比较保留小技能最后一次已观测结算之后的两个 UB 时机。"""
    by_role = []
    for role, lane in enumerate(axis[:5]):
        frames = tuple(map(base_frame, lane))
        choices = []
        for interrupted, frame in trace.interrupted_windows[role]:
            index = bisect_left(frames, interrupted)
            if (index < len(lane) and frames[index] == interrupted
                    and (index + 1 == len(lane) or frame < frames[index + 1])):
                old = lane[index]
                choices.append([Move("小技能衔接", role, old, with_frac(old, frame),
                                     "按本场同技能的结算偏移试放完小技能")])
        windows = sorted(trace.skill_windows[role], key=lambda w: (w[1] - w[2], w[0]))
        for start, settled, finish in windows:
            index = bisect_left(frames, start)
            if index == len(lane) or frames[index] > finish + 90:
                continue
            previous = frames[index - 1] if index else 0
            following = frames[index + 1] if index + 1 < len(lane) else FRAME_CEILING + 1
            openings = (
                (settled + 1, "保留最后一次已观测结算后开 UB"),
                (finish + 1, "在记录的技能结束帧后开 UB"),
            )
            edits = []
            for frame, reason in openings:
                if previous < frame < following and frame != frames[index]:
                    old = lane[index]
                    edits.append(Move("小技能衔接", role, old, with_frac(old, frame), reason))
            choices.append(edits)
        by_role.append(interleave(choices))
    return interleave(by_role)


def readiness_moves(axis, trace):
    """用可释放状态恢复时的实际帧改排 UB。"""
    by_role = []
    for role, lane in enumerate(axis[:5]):
        inputs = tuple(map(base_frame, lane))
        actual = tuple(map(base_frame, trace.actual[role]))
        ready = set(trace.ready[role])
        choices = []
        for frame in trace.cast_ready[role]:
            if frame in ready or frame in actual or frame in inputs:
                continue
            index = bisect_left(inputs, frame)
            if index < len(lane) and inputs[index] - frame <= 120:
                old = lane[index]
                choices.append(Move("恢复可放", role, old, with_frac(old, frame), "恢复可释放时提前原定 UB"))
            elif index == len(lane) and (not actual or frame > actual[-1]):
                choices.append(Move("补刀", role, None, frame, "末发之后恢复可释放"))
        by_role.append(choices)
    return interleave(by_role)


def incoming_hit_moves(axis, trace):
    """比较受击前开 UB 与受击后再开对 TP 和循环的影响。"""
    by_hit = []
    for (frame, role), _ in sorted(trace.incoming_hits.items(), key=lambda item: (-item[1], item[0])):
        lane = axis[role]
        inputs = tuple(map(base_frame, lane))
        ready = trace.cast_ready[role]
        index = bisect_left(inputs, frame)
        choices = []
        if index < len(lane) and inputs[index] - frame <= 120:
            old = lane[index]
            actual = tuple(map(base_frame, trace.actual[role]))
            consumed = bisect_left(actual, frame)
            previous = actual[consumed - 1] if consumed else 0
            last_ready = bisect_right(ready, frame - 1) - 1
            if last_ready >= 0 and previous < ready[last_ready] and (index == 0 or inputs[index - 1] < frame - 1):
                choices.append(Move("受击衔接", role, old, with_frac(old, frame - 1), "受击前消费 TP"))
        if index and frame - inputs[index - 1] <= 120:
            old = lane[index - 1]
            after = bisect_right(ready, frame)
            dest = ready[after] if after < len(ready) and ready[after] <= frame + 120 else frame + 1
            if index == len(lane) or dest < inputs[index]:
                choices.append(Move("受击衔接", role, old, with_frac(old, dest), "受击后再开 UB"))
        by_hit.append(choices)
    return interleave(by_hit)


def interval_moves(axis, trace, end, layer):
    """把满 TP 提前排入循环，再试移除后面的一次输入；也在相邻刀界内轮换取样。"""
    exchanges, scans = [], []
    for role, lane in enumerate(axis[:5]):
        for t in trace.ready[role]:
            if any(base_frame(v) == t for v in lane):
                continue
            following = [v for v in lane if v > t][:3]
            for distance, old in enumerate(following):
                # 靠近已排 UB 的满 TP 时机优先，后两刀也可能因提前消费而失效。
                exchanges.append((following[0] - t, distance, Move("换循环", role, old, t, "满 TP 补刀并撤后刀")))
        for i, old in enumerate(lane):
            f = base_frame(old)
            low = max(FRAME_FLOOR, f - 100, base_frame(lane[i-1]) + 1 if i else FRAME_FLOOR)
            high = min(end, f + 100, base_frame(lane[i+1]) - 1 if i+1 < len(lane) else end)
            for dest in (low, high, (low + f)//2, (high + f)//2):
                if dest != f:
                    scans.append(Move("调帧", role, old, with_frac(old, dest), "相邻 UB 间分段取样"))
    rng = Random(5323 + layer)
    rng.shuffle(scans)
    exchanges.sort(key=lambda v: v[:2])
    return interleave(([move for _, _, move in exchanges], scans))


def locus_moves(axis, trace, end, limit, layer=0):
    """Scan the small timing locus around real events before broad mutations.

    A good axis often differs from a recorded one by only a few frames.  The
    previous cycle expansion mostly visited TP-ready frames and the nearest
    event boundary, so it could miss the narrow window where a buff, hit, or
    skill settlement changes the whole rotation.  Keep this scan bounded and
    deterministic, and let the next simulator response rebuild the events.
    """
    if limit <= 0:
        return {}
    offsets = (-30, -15, -8, -4, -2, -1, 1, 2, 4, 8, 15, 30)
    micro = (-1, 0, 1)
    found = {}
    by_slot = []
    for role, lane in enumerate(axis[:5]):
        anchors = set(trace.edges[role]) | set(trace.party_edges)
        anchors.update(trace.actual[role])
        anchors.update(trace.ready[role])
        for old in lane:
            ranked = []
            frame = base_frame(old)
            values = {frame + offset for offset in offsets}
            for anchor in anchors:
                anchor = base_frame(anchor)
                if abs(anchor - frame) <= 240:
                    values.update(anchor + offset for offset in micro)
            for target in values:
                if target == frame or not FRAME_FLOOR <= target <= end:
                    continue
                distance = min((abs(target - base_frame(anchor)) for anchor in anchors), default=9999)
                reason = "事件边界附近局部坐标扫描" if distance <= 1 else "当前 UB 附近局部坐标扫描"
                ranked.append((distance, abs(target - frame), role, old, target, reason))
            by_slot.append(ranked)

    # First try values that sit on an observed boundary, then widen to the
    # fixed-radius neighbourhood.  The seed makes layer-to-layer exploration
    # change without making a resumed run nondeterministic.
    rng = Random(9473 + layer)
    boundary, nearby = [], []
    for slot in by_slot:
        slot.sort(key=lambda item: (item[0], item[1], item[4]))
        boundary.append([item for item in slot if item[0] <= 1])
        around = [item for item in slot if item[0] > 1]
        rng.shuffle(around)
        nearby.append(around)
    pair_limit = limit // 4
    single_limit = limit - pair_limit
    single_count = 0
    for item in (*interleave(boundary), *interleave(nearby)):
        _, _, role, old, target, reason = item
        move = Move("调帧", role, old, with_frac(old, target), reason)
        proposal = move.apply(axis, end)
        if proposal is not None and proposal != axis and proposal not in found:
            found[proposal] = move
            single_count += 1
            if single_count >= single_limit:
                break

    # A pair of actions landing near the same event can change the order of a
    # support window.  Reserve part of the budget so singles cannot crowd them out.
    if pair_limit > 0:
        slots = sorted((base_frame(value), role, value)
                       for role, row in enumerate(axis[:5]) for value in row)
        pair_count = 0
        for (left, role_a, old_a), (right, role_b, old_b) in combinations(slots, 2):
            if role_a == role_b or abs(right - left) > 12:
                continue
            for delta in (-2, -1, 1, 2):
                move = GroupMove((
                    Move("联动调帧", role_a, old_a, with_frac(old_a, left + delta), "相邻 UB 同步扫描"),
                    Move("联动调帧", role_b, old_b, with_frac(old_b, right + delta), "相邻 UB 同步扫描"),
                ))
                proposal = move.apply(axis, end)
                if proposal is not None and proposal != axis and proposal not in found:
                    found[proposal] = move
                    pair_count += 1
                    if pair_count >= pair_limit:
                        return found
    return found


def combined_axes(parent, branches, limit):
    """只合并从同一父轴实测得分的分支，重叠或会改变刀序的编辑交给下一层。"""
    seen = set()
    for left, right in combinations(branches, 2):
        rows = []
        for original, a, b in zip(parent.axis, left.axis, right.axis, strict=True):
            if a == b or b == original:
                merged = a
            elif a == original:
                merged = b
            elif len(original) == len(a) == len(b):
                if any(x != o and y != o and x != y for o, x, y in zip(original, a, b)):
                    break
                merged = tuple(y if x == o else x for o, x, y in zip(original, a, b))
                if any(base_frame(x) >= base_frame(y) for x, y in zip(merged, merged[1:])):
                    break
            else:
                break
            rows.append(merged)
        else:
            axis = tuple(rows)
            if axis not in seen and axis not in (parent.axis, left.axis, right.axis):
                seen.add(axis)
                yield axis, (left.path[-1], right.path[-1])
                if len(seen) >= limit:
                    return


def segment_moves(axis, trace, donors, rng, limit):
    """同时改一个时间段内数位角色，允许这一段整体换成另一次回放的出手次序。"""
    times = sorted({base_frame(v) for lane in axis[:5] for v in lane})
    if not times:
        return
    for _ in range(limit):
        start = rng.choice(times)
        stop = start + rng.choice((90, 240, 600, 1200))
        donor = rng.choice(donors) if donors and rng.randrange(2) else trace.ready
        changes = []
        for r in rng.sample(range(5), rng.randint(2, 4)):
            original = axis[r]
            old = [v for v in original if start <= v < stop]
            new = [v for v in donor[r] if start <= v < stop]
            if old != new:
                tail = tuple(new) + tuple(v for v in original if v >= stop)
                changes.append(Suffix(r, start, tail, "同段改用另一循环"))
        if len(changes) >= 2:
            yield GroupMove(tuple(changes), "换段")


def phase_segment_moves(axis, end, limit):
    """Shift multiple lanes from shared cycle boundaries to explore new phases."""
    if limit <= 0:
        return
    cuts = sorted({base_frame(value) for lane in axis[:5] for value in lane})
    role_sets = [
        roles
        for size in (2, 3, 4, 5)
        for roles in combinations(range(5), size)
    ]
    patterns = []
    for roles in role_sets:
        for offset in (1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, -32):
            patterns.append((roles, tuple(offset for _ in roles)))
            patterns.extend(
                (roles, tuple(-offset if index == pivot else offset
                              for index in range(len(roles))))
                for pivot in range(len(roles))
            )

    def for_pattern(roles, deltas):
        for cut in cuts:
            edits = []
            for role, delta in zip(roles, deltas, strict=True):
                original = axis[role]
                tail = tuple(
                    with_frac(value, base_frame(value) + delta)
                    for value in original if base_frame(value) >= cut
                )
                if not tail or any(not FRAME_FLOOR <= base_frame(value) <= end for value in tail):
                    break
                prefix = tuple(value for value in original if base_frame(value) < cut)
                lane = prefix + tail
                frames = tuple(base_frame(value) for value in lane)
                if any(left >= right for left, right in zip(frames, frames[1:])):
                    break
                edits.append(Suffix(role, cut, tail, "多角色循环相位", "相位换段"))
            if len(edits) == len(roles):
                yield GroupMove(tuple(edits), "相位换段")

    yield from islice(interleave([for_pattern(roles, deltas) for roles, deltas in patterns]), limit)


def evolution_moves(axis, trace, end, limit, rng):
    """Generate bounded random candidates that mutate two to four UB inputs."""
    slots = [
        (role, index, value)
        for role, lane in enumerate(axis[:5])
        for index, value in enumerate(lane)
    ]
    if len(slots) < 2 or limit <= 0:
        return

    seen = set()
    attempts = 0
    while len(seen) < limit and attempts < limit * 6:
        attempts += 1
        count = rng.randint(2, min(4, len(slots)))
        edits = []
        for role, index, original in rng.sample(slots, count):
            actual = trace.actual[role]
            anchor = actual[index] if index < len(actual) and rng.random() < 0.55 else original
            offset = rng.choice((-6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 9))
            target = with_frac(original, base_frame(anchor) + offset)
            edits.append(Move("协同调帧", role, original, target, "多刀联合变异"))

        move = GroupMove(tuple(edits), "协同变异")
        candidate = move.apply(axis, end)
        if candidate is not None and candidate != axis and candidate not in seen:
            seen.add(candidate)
            yield move


def moves(axis, trace, end, limit, donors=(), layer=0):
    inserts, deletes, adjustments, charges = [[] for _ in range(4)]
    for role, lane in enumerate(axis[:5]):
        ready = trace.ready[role]
        actual = {base_frame(v) for v in trace.actual[role]}
        inserts.append([Move("补刀", role, None, f, "TP 满")
                        for f in reversed(ready) if f not in lane and base_frame(f) not in actual])
        deletes.append([Move("删刀", role, v, None, "比较保留小技能的整场伤害") for v in reversed(lane)])
        by_ub = []
        for v in reversed(lane):
            f = base_frame(v)
            edges = sorted((e for e in trace.edges[role] if e > 0 and abs(e - f) <= 120),
                           key=lambda e: (abs(e - f), e))
            offsets = [e + delta for e in edges[:4] for delta in (1, -1, 0)]
            # 没有临近效果时仍可试帧差，下一轮据新回包重建队友动作。
            by_ub.append([Move("调帧", role, v, with_frac(v, n), "技能或增减益边界")
                          for n in dict.fromkeys(offsets) if n != f])
        adjustments.append(list(interleave(by_ub)))
    for frame, src, dst, overflow in sorted(trace.charges, key=lambda c: (-c[3], -c[0])):
        if overflow > 0:
            later = next((v for v in axis[dst] if v >= frame), None)
            if later is not None:
                charges.append(Move("调充能", dst, later, with_frac(later, frame - 1), "在溢出前消耗 TP"))
        if src != dst and axis[src]:
            v = min(axis[src], key=lambda n: abs(n - frame))
            if abs(v - frame) <= 150:
                for offset in (1, -1):
                    charges.append(Move("调充能", src, v, with_frac(v, frame + offset),
                                        f"跨过给 {dst + 1} 号位的充能帧 {frame}"))
    found = {}
    # 重复扩展相似的父轴时轮换刀位，避免各层永远只检查同一批收尾帧。
    rng = Random(6151 + layer)
    evolution = list(evolution_moves(axis, trace, end, max(1, limit // 4), Random(20261126 + layer)))
    groups = [evolution, charges, list(interleave(inserts)), list(interleave(deletes)), list(interleave(adjustments)),
              list(locus_moves(axis, trace, end, limit, layer).values()), list(suffix_moves(axis, trace, donors)),
              joint_moves(axis, trace), list(phase_moves(axis, trace)),
              list(window_order_moves(axis, end, limit).values())]
    if layer:
        for group in groups:
            rng.shuffle(group)
    groups.insert(2, group_charge_moves(axis, trace))
    groups.extend((skill_timing_moves(axis, trace), readiness_moves(axis, trace),
                   incoming_hit_moves(axis, trace)))
    groups.append(segment_moves(axis, trace, donors, rng, limit))
    for move in interleave(groups):
        key = move.apply(axis, end)
        if key is not None and key != axis:
            found.setdefault(key, move)
            if len(found) >= limit:
                break
    return found


def _generate_parent_choices(args):
    parent, trace, end, limit, donors, layer, is_best = args
    choices = moves(parent.axis, trace, end, limit, donors, layer)
    if layer:
        for move in islice(phase_segment_moves(parent.axis, end, max(1, limit // 8)), limit):
            candidate = move.apply(parent.axis, end)
            if candidate is not None and candidate != parent.axis:
                choices.setdefault(candidate, move)
    if is_best:
        probes = polish_moves(parent.axis, trace, end, max(1, limit // 8), layer)
        loci = locus_moves(parent.axis, trace, end, max(1, limit // 2), layer)
        targeted = islice(interval_moves(parent.axis, trace, end, layer), limit)
        add_burst_choices(choices, parent.axis, trace, end, max(1, limit // 4))
        for move in targeted:
            candidate = move.apply(parent.axis, end)
            if candidate is not None and candidate != parent.axis:
                choices.setdefault(candidate, move)
        for candidate, move in loci.items():
            choices.setdefault(candidate, move)
        sample = list(probes)
        if len(sample) > limit:
            sample = Random(2927 + layer).sample(sample, limit)
        for candidate in sample:
            choices.setdefault(candidate, probes[candidate])
    return parent, choices


def window_order_moves(axis, end, limit):
    """Permute up to five different roles whose UBs fall in the same short window."""
    if limit <= 0:
        return {}
    slots = sorted(
        (base_frame(value), role, value)
        for role, lane in enumerate(axis[:5])
        for value in lane
    )
    windows = []
    for start, first in enumerate(slots):
        window = [first]
        roles = {first[1]}
        for slot in slots[start + 1:]:
            if slot[0] - first[0] > 12:
                break
            if slot[1] not in roles:
                window.append(slot)
                roles.add(slot[1])
            if len(window) == 5:
                break
        if len(window) >= 2 and window[-1][0] != first[0]:
            windows.append(window)

    def permutations_for(window):
        destinations = sorted(item[2] for item in window)
        for order in permutations(window):
            edits = tuple(
                Move("换序", role, old, destination, "短窗多角色出手顺序")
                for (_, role, old), destination in zip(order, destinations, strict=True)
                if old != destination
            )
            if edits:
                yield GroupMove(edits, "重排")

    found = {}
    for move in interleave([permutations_for(window) for window in windows]):
        proposal = move.apply(axis, end)
        if proposal is not None:
            found.setdefault(proposal, move)
            if len(found) >= limit:
                break
    return found


def segment_rescan_moves(axis, parent, trace, end):
    """复扫换段改到的 UB，并试它与附近队友的联动。"""
    slots = sorted(
        (base_frame(value), role, value)
        for role, (lane, original) in enumerate(zip(axis[:5], parent[:5], strict=True))
        for value in set(lane).difference(original)
    )
    by_slot = []
    for frame, role, old in slots:
        anchors = trace.edges[role] | trace.party_edges | set(trace.ready[role])
        near = sorted((anchor for anchor in anchors if abs(anchor - frame) <= 12),
                      key=lambda anchor: (abs(anchor - frame), anchor))
        targets = dict.fromkeys((frame - 1, frame + 1,
                                 *(base_frame(anchor) + delta for anchor in near for delta in (0, -1, 1))))
        options = []
        for target in targets:
            if target == frame:
                continue
            move = Move("调帧", role, old, with_frac(old, target), "分段交叉后逐帧复扫")
            proposal = move.apply(axis, end)
            if proposal is not None:
                options.append((proposal, move))
        by_slot.append(options)
    nearby_pairs = {}
    for frame, role, old in slots:
        for other_role, lane in enumerate(axis[:5]):
            if role == other_role:
                continue
            for other in lane:
                distance = abs(base_frame(other) - frame)
                if distance <= 120:
                    pair = tuple(sorted(((role, old), (other_role, other))))
                    nearby_pairs.setdefault(pair, (frame, distance))

    def pair_options(pair):
        for offsets in ((-1, 1), (1, -1), (-1, -1), (1, 1)):
            move = GroupMove(tuple(
                Move("调帧", role, old, with_frac(old, base_frame(old) + offset), "换段后联动复扫")
                for (role, old), offset in zip(pair, offsets, strict=True)
            ), "分段复扫")
            proposal = move.apply(axis, end)
            if proposal is not None:
                yield proposal, move

    pairs = sorted(nearby_pairs, key=lambda pair: (nearby_pairs[pair], pair))
    yield from interleave((interleave(by_slot), chain.from_iterable(map(pair_options, pairs))))


def polish_moves(axis, trace, end, limit, round_no):
    """分别给单刀、双人联动、连开换序和增删刀留出预算。"""
    rng = Random(8017 + round_no)
    slots = sorted((base_frame(v), role, v) for role, row in enumerate(axis[:5]) for v in row)
    fine, singles, pairs, orders, structure = [], [], [], [], []

    def shift(role, old, offset):
        return Move("调帧", role, old, with_frac(old, base_frame(old) + offset), "实放时机精调")

    for frame, role, old in slots:
        fine.extend(shift(role, old, d) for d in (-1, 1))
        singles.extend(shift(role, old, d) for d in (-90, -30, -8, -2, 2, 8, 30, 90))
        structure.append(Move("删刀", role, old, None, "比较保留小技能"))
    for (f, i, a), (g, j, b) in combinations(slots, 2):
        if i == j or g - f > 180:
            continue
        for d in (-1, 1):
            fine.append(GroupMove((shift(i, a, d), shift(j, b, d))))
        for d in (-8, -2, 2, 8):
            pairs.append(GroupMove((shift(i, a, d), shift(j, b, d))))
        if 0 < g - f <= 12:
            for t in (f, g):
                for first, second in (((i, a), (j, b)), ((j, b), (i, a))):
                    # 不占用第三人的同帧顺序。
                    if any(k not in (i, j) and h == t for h, k, _ in slots):
                        continue
                    orders.append(GroupMove(tuple(
                        Move("换序", r, v, t + n / 1000, "相邻两人连开")
                        for n, (r, v) in enumerate((first, second)))))
    for t in sorted({f for f, _, _ in slots}):
        group = [(role, v) for frame, role, v in slots if frame == t]
        if len(group) < 2 or len({r for r, _ in group}) != len(group):
            continue
        tails = sorted(v for _, v in group)
        if len(set(tails)) != len(tails):
            tails = [t + n / 1000 for n in range(len(group))]
        for order in permutations(group):
            orders.append(GroupMove(tuple(Move("换序", r, v, dest, "同帧释放顺序")
                                          for (r, v), dest in zip(order, tails) if v != dest)))
    for role, row in enumerate(trace.ready):
        for t in row:
            structure.append(Move("补刀", role, None, t, "TP 到账时试加一发"))
        structure.append(Move("补刀", role, None, end - 1, "收尾试加一发"))
    groups = [singles, pairs, orders, list(window_order_moves(axis, end, limit).values()), structure, joint_moves(axis, trace),
              list(phase_moves(axis, trace)), list(suffix_moves(axis, trace, ()))]
    # 一帧联动不依赖单刀预筛，完整覆盖每一对相邻队友。
    found = {}
    for move in fine:
        proposal = move.apply(axis, end)
        if proposal is not None and proposal != axis:
            found.setdefault(proposal, move)
    for group in groups:
        rng.shuffle(group)
    for group in (*groups, group_charge_moves(axis, trace), skill_timing_moves(axis, trace),
                  readiness_moves(axis, trace), incoming_hit_moves(axis, trace)):
        added = 0
        for move in group:
            proposal = move.apply(axis, end)
            if proposal is None or proposal == axis or proposal in found:
                continue
            found[proposal] = move
            added += 1
            if added >= limit:
                break
    return found


def scan_frames(start, stop, step):
    if start <= stop:
        yield from range(start, stop + 1, step)
        if (stop - start) % step:
            yield stop


def coordinate_scan(axis, role, slot, first, end, step):
    lane = axis[role]
    old = lane[slot]
    if base_frame(old) < first:
        return
    start = max(first, base_frame(lane[slot - 1]) + 1) if slot else first
    stop = min(end, base_frame(lane[slot + 1]) - 1) if slot + 1 < len(lane) else end
    for frame in scan_frames(start, stop, step):
        if frame != base_frame(old):
            yield Move("全区间移刀", role, old, with_frac(old, frame), "相邻排定 UB 之间")


def structure_scan(axis, role, first, end, step):
    lane = axis[role]
    cuts = tuple(map(base_frame, lane))
    for left, right in zip((first - 1, *cuts), (*cuts, end + 1), strict=True):
        for frame in scan_frames(max(first, left + 1), min(end, right - 1), max(8, step)):
            yield Move("区间插刀", role, None, frame, "相邻排定 UB 之间")
    for old in lane:
        if base_frame(old) >= first:
            yield Move("逐刀消融", role, old, None, "删除单个 UB")
    for frame in dict.fromkeys(cuts[:-1]):
        if frame >= first:
            yield Suffix(role, frame, (), "比较截断后的整场伤害", "尾段消融")


def tail_scan(axis, first, end, step):
    cut = max(first, (end + 1) // 2)
    tails = []
    start, stop = first - end, end - first
    for role, lane in enumerate(axis[:5]):
        index = bisect_left(lane, cut)
        if index == len(lane):
            continue
        tails.append((role, lane[index:]))
        earliest = max(first, base_frame(lane[index - 1]) + 1) if index else first
        start = max(start, earliest - base_frame(lane[index]))
        stop = min(stop, end - base_frame(lane[-1]))
    if tails:
        for offset in scan_frames(start, stop, step):
            if offset:
                yield GroupMove(tuple(
                    Suffix(role, cut, tuple(with_frac(value, base_frame(value) + offset) for value in tail),
                           f"整体偏移 {offset:+d} 帧")
                    for role, tail in tails
                ), "后半场平移")


class CycleClient(SimulatorClient):
    def timing_review(self, axis, end, radius, cancelled):
        baseline = self._post_cached([self.request_for(axis, seed) for seed in self.seeds])
        reference = [self._outcome(row, seed, 1) for seed, row in zip(self.seeds, baseline, strict=True)]
        if any(len(out.ub_frames) < 5 for out in reference):
            raise TuneError("容错复测需要算器返回五人的实际 UB 帧。")
        actual_frames = [set(map(base_frame, lane)) for lane in reference[0].ub_frames[:5]]
        slots = sorted((raw, role, index)
                       for role, lane in enumerate(axis[:5]) for index, raw in enumerate(lane)
                       if base_frame(raw) in actual_frames[role])
        patterns = [((role, index, 1),) for _, role, index in slots]
        for (frame, role, index), (other, r, i) in zip(slots, slots[1:]):
            if role != r and base_frame(other) - base_frame(frame) <= 12:
                patterns.extend((((role, index, 1), (r, i, 1)), ((role, index, 1), (r, i, -1))))

        passed = {axis: True}
        size = max(1, self.batch_size // len(self.seeds))
        rows = []
        for pattern in patterns:
            if cancelled():
                break
            shifted = {}
            for offset in range(-radius, radius + 1):
                lanes = list(axis)
                for role, index, direction in pattern:
                    lane = list(lanes[role])
                    dest = base_frame(lane[index]) + direction * offset
                    if (not FRAME_FLOOR <= dest <= end
                            or (index > 0 and dest <= base_frame(lane[index - 1]))
                            or (index + 1 < len(lane) and dest >= base_frame(lane[index + 1]))):
                        break
                    lane[index] = with_frac(lane[index], dest)
                    lanes[role] = tuple(lane)
                else:
                    shifted[offset] = tuple(lanes)
            pending = [candidate for candidate in dict.fromkeys(shifted.values()) if candidate not in passed]
            for start in range(0, len(pending), size):
                if cancelled():
                    return rows
                batch = pending[start:start + size]
                requests = [self.request_for(candidate, seed) for candidate in batch for seed in self.seeds]
                responses = iter(self._post_cached(requests))
                for candidate in batch:
                    outcomes = [self._outcome(next(responses), seed, 1) for seed in self.seeds]
                    passed[candidate] = all(
                        out.metric >= ref.metric and out.result == ref.result
                        and (out.result == 0 or out.battle_frames >= ref.battle_frames)
                        and len(out.ub_frames) >= 5
                        and tuple(map(len, out.ub_frames[:5])) == tuple(map(len, ref.ub_frames[:5]))
                        and set(out.warnings) <= set(ref.warnings)
                        for ref, out in zip(reference, outcomes, strict=True)
                    )
            low = high = 0
            while passed.get(shifted.get(low - 1), False):
                low -= 1
            while passed.get(shifted.get(high + 1), False):
                high += 1
            rows.append(dict(
                operations=[
                    dict(role=role + 1, ub=index + 1, frame=axis[role][index], direction=direction)
                    for role, index, direction in pattern
                ],
                min_offset=low,
                max_offset=high,
            ))
        return rows

    def paired_review(self, original, best, seeds, cancelled):
        rows = []
        size = max(1, self.batch_size // 2)
        for pos in range(0, len(seeds), size):
            if cancelled():
                break
            requests = [self.request_for(axis, seed) for seed in seeds[pos:pos + size]
                        for axis in (original, best)]
            results = self._post_cached(requests)
            for j, seed in enumerate(seeds[pos:pos + size]):
                pair = results[2*j:2*j + 2]
                a, b = (self._outcome(r, seed, k + 1) for k, r in enumerate(pair))
                rows.append(dict(seed=seed, original_metric=a.metric, best_metric=b.metric,
                                 original_damage=a.damage, best_damage=b.damage,
                                 original_frames=a.battle_frames, best_frames=b.battle_frames,
                                 original_warnings=(pair[0].get("OnceResult") or {}).get("warnings") or [],
                                 best_warnings=(pair[1].get("OnceResult") or {}).get("warnings") or []))
        return rows

    def verify_export(self, exported, settings):
        # 从刚读回的文件重新取队伍、Boss、练度、世界线和种子。
        if exported.battle_seed != settings.seed:
            raise TuneError("导出文件中的种子与搜索种子不符。")
        context = exported.request_context(battle_time=settings.battle_time, battle_seed=exported.battle_seed)
        with SimulatorClient(context=context, endpoint=settings.endpoint, seeds=self.seeds,
                             batch_size=self.batch_size, timeout=settings.timeout, log=self.log) as replay:
            outcome = replay.evaluate_one(exported.frames)
            self.battles += replay.battles
            return outcome


    def trace(self, axis, units, duration, seed=None):
        seed = self.seeds[0] if seed is None else seed
        request = self.request_for(axis, seed)
        request.update(CalcStats=1 | 2 | 4 | 16 | 32 | 64 | 256, ActionProgressFrames=list(range(30, duration * 60, 30)))
        row = self._post_cached([request])[0]
        self._outcome(row, seed, 1)
        return Trace(row["Stats"], units, row.get("EnemyList") or ())

    def trace_other_seeds(self, axis, units, duration, cancelled):
        for seed in self.seeds[1:3]:
            if cancelled():
                break
            yield self.trace(axis, units, duration, seed)

    def openings(self, boss):
        flags = [(False,) * 5, (True,) * 5, (True, False, True, False, True),
                 (False, True, False, True, False)]
        requests = [dict(self.request_for([[] for _ in range(5)] + list(boss) if boss else [], self.seeds[0]), IsAutoMode=True, SetToggles=list(t)) for t in flags]
        for t, response in zip(flags, self._post_cached(requests), strict=True):
            outcome = self._outcome(response, self.seeds[0], 1)
            if len(outcome.ub_frames) >= 5:
                yield "".join("O" if v else "X" for v in t), outcome.ub_frames[:5]


class CycleJob:
    def __init__(self, save, settings, client, log, state=None):
        self.save, self.settings, self.client, self.log = save, settings, client, log
        self.names = [save.names.get(u, f"{i + 1} 号位") for i, u in enumerate(save.unit_ids)]
        self.stop = Event()
        self.best = self.baseline = None
        self.frontier = []
        self.expanded = set()
        self.history = []
        self.behavior = {}
        self.results = {}
        self.prior_battles = 0
        self.traces = {}
        self.common_burst_cache = None
        self.polish_history = []
        self.donors = []
        self.by_count = {}
        self._candidate_pool = None
        self.parallel_candidates = True
        self.progress_stage = "准备"
        if state and state.get("mode") != "cycle":
            raise ValueError("续跑状态与循环搜索模式不匹配。")
        if state and state.get("baseline") and state.get("best"):
            self.best = Branch.restore(state["best"])
            self.baseline = Branch.restore(state["baseline"])
            self.frontier = [Branch.restore(v) for v in state["frontier"]]
            self.expanded = {axis_key(v) for v in state["expanded"]}
            self.history = list(state["history"])
            self.polish_history = list(state.get("polish_history", []))
            self.donors = [axis_key(d) for d in state.get("donors", ())]
            self.by_count = {int(k): Branch.restore(v) for k,v in state.get("by_count", {}).items()}
            self.prior_battles = state["battles"]

    def cancel(self):
        self.stop.set()

    def recovery_axis(self):
        from .recovery import RecoveryAxis
        branch = self.best or self.baseline
        if branch:
            return RecoveryAxis(branch.metric, branch.axis, branch.actual_damage,
                                branch.expected_damage, notes=branch.path)
        if self.results:
            axis, out = max(self.results.items(), key=lambda item: item[1].metric)
            return RecoveryAxis(out.metric, axis, out.damage, out.first_expected,
                                notes=("开场候选已评分，尚未独立复核。",))
        return None

    @property
    def simulations(self):
        return self.prior_battles + self.client.battles

    def checkpoint(self):
        return dict(mode="cycle", baseline=asdict(self.baseline) if self.baseline else None,
                    best=asdict(self.best) if self.best else None, frontier=[asdict(b) for b in self.frontier],
                    expanded=sorted(self.expanded), history=self.history, polish_history=self.polish_history, battles=self.simulations, donors=self.donors,
                    by_count={k: asdict(v) for k, v in self.by_count.items()})

    def evaluate(self, proposals):
        keys = [axis for axis in proposals if self.preserves_prefix(axis)]
        result = []
        width = max(1, self.settings.batch_size // self.settings.samples)
        missing = [axis for axis in keys if axis not in self.results]
        for start in range(0, len(missing), width):
            if self.stop.is_set():
                return []
            batch = missing[start:start + width]
            for axis, out in zip(batch, self.client.evaluate(batch), strict=True):
                if len(out.ub_frames) < 5:
                    raise TuneError("算器没有返回五人的实际 UB 帧，请检查算器版本。")
                self.results[axis] = out
        for axis in keys:
            out = self.results[axis]
            self.behavior[axis] = out.ub_frames[:5]
            result.append(Branch.measured(axis, proposals[axis], out))
        if len(self.results) > 12000:
            self.results = {axis: self.results[axis] for axis in keys}
        return result

    def preserves_prefix(self, axis):
        if not self.settings.lock_until or self.baseline is None:
            return True
        cut = self.settings.lock_until + 1
        return all(row[:bisect_left(row, cut)] == original[:bisect_left(original, cut)]
                   for row, original in zip(axis[:5], self.baseline.axis[:5], strict=True))

    def confirmed_ranking(self, branches, incumbent):
        ranked = sorted(branches, key=lambda b: -b.metric)
        for index, candidate in enumerate(ranked):
            if self.stop.is_set():
                return []
            if candidate.metric <= incumbent.metric:
                return ranked[index:]
            evaluate_fresh = getattr(self.client, "evaluate_fresh", self.client.evaluate)
            out = evaluate_fresh([candidate.axis])[0]
            replay = Branch.measured(candidate.axis, candidate.path, out)
            if replay == candidate and out.ub_frames[:5] == self.behavior[candidate.axis]:
                return ranked[index:]
            self.results.pop(candidate.axis, None)
            self.log(f"候选未通过独立复核，跳过本次成绩。搜索 {candidate.metric:,.0f}，"
                     f"复核 {out.metric:,.0f}，{candidate.path[-1]}")
        return []

    def initialize(self):
        axis = axis_key(self.save.frames)
        axis += ((),) * max(0, 5 - len(axis))
        seeds = {}
        if self.save.has_frames:
            seeds[axis] = ("原帧轴",)
        if self.settings.lock_until and not seeds:
            raise TuneError("锁定前缀需要可回放的起始帧轴。")
        if (not self.settings.lock_until and (self.settings.depth or not seeds)
                and not getattr(self.client, "imported_modes_materialized", False)):
            for name, rows in self.client.openings(axis[5:]):
                key = axis_key(rows) + axis[5:]
                seeds.setdefault(key, (f"{name} 开场转为手动帧轴",))
        if not seeds:
            raise TuneError("算器没有返回可用于起轴的实际 UB 帧。")
        starts = self.evaluate(seeds)
        if self.stop.is_set():
            return
        self.donors = list(seeds)
        first = starts[0]
        evaluate_fresh = getattr(self.client, "evaluate_fresh", self.client.evaluate)
        out = evaluate_fresh([first.axis])[0]
        self.results[first.axis] = out
        self.baseline = Branch.measured(first.axis, first.path, out)
        ranked = self.confirmed_ranking([self.baseline, *starts[1:]], self.baseline)
        self.best = self.baseline
        if self.stop.is_set():
            return
        self.record_counts(ranked)
        self.best = ranked[0]
        self.frontier = ranked[:self.settings.width]
        self.log(f"基线 {self.baseline.path[0]} 评分 {self.baseline.metric:,.0f}，"
                 f"首种子实伤 {self.baseline.actual_damage:,}，实放 UB {self.baseline.counts}")

    def record_counts(self, branches):
        for b in branches:
            count = sum(b.counts)
            if count not in self.by_count or self.by_count[count].metric < b.metric:
                self.by_count[count] = b

    def refresh_legacy_scores(self):
        # 旧检查点只存了批量评分。先用原始请求帧重新测量保留的分支。
        branches = [self.baseline, self.best, *self.frontier, *self.by_count.values()]
        measured = {}
        for b in branches:
            if self.stop.is_set():
                return
            if b.axis not in measured:
                evaluate_fresh = getattr(self.client, "evaluate_fresh", self.client.evaluate)
                out = evaluate_fresh([b.axis])[0]
                measured[b.axis] = Branch.measured(b.axis, b.path, out)
                self.results[b.axis] = out
        previous = self.best.metric
        self.baseline = measured[self.baseline.axis]
        self.best = max(measured.values(), key=lambda b: b.metric)
        self.frontier = [measured[b.axis] for b in self.frontier]
        self.by_count.clear()
        self.record_counts(measured.values())
        self.log(f"旧检查点最高评分 {previous:,.0f}，独立复核后最高 {self.best.metric:,.0f}，"
                 f"首种子实伤 {self.best.actual_damage:,}")

    def trace(self, b):
        if b.axis not in self.traces:
            self.traces[b.axis] = self.client.trace(b.axis, self.save.unit_ids, self.settings.battle_time)
        return self.traces[b.axis]

    def add_common_bursts(self, choices, parent, end):
        additional_traces = getattr(self.client, "trace_other_seeds", None)
        if self.settings.samples < 2 or additional_traces is None or self.stop.is_set():
            return
        if self.common_burst_cache is None or self.common_burst_cache[0] != parent.axis:
            traces = [self.trace(parent), *additional_traces(
                parent.axis, self.save.unit_ids, self.settings.battle_time, self.stop.is_set
            )]
            if self.stop.is_set():
                return
            self.common_burst_cache = (parent.axis, common_burst_moves(parent.axis, traces))
        limit = max(1, self.settings.candidates // 8)
        added = 0
        for move in self.common_burst_cache[1]:
            candidate = move.apply(parent.axis, end)
            if candidate is not None and candidate not in choices:
                choices[candidate] = move
                added += 1
                if added == limit:
                    break
        if added:
            self.log(f"多种子共同爆发窗口新增 {added} 条候选。")

    def advance(self):
        proposals, sources = {}, {}
        end = min(FRAME_CEILING, self.settings.battle_time * 60 - 1)
        parents = {b.axis for b in self.frontier}
        donors = tuple(dict.fromkeys((*self.donors, *(b.axis for b in self.frontier), self.best.axis)))
        tasks = []
        for index, b in enumerate(self.frontier, 1):
            if self.stop.is_set():
                return
            self.progress_stage = f"生成第 {index}/{len(self.frontier)} 个分支候选"
            trace = self.trace(b)
            tasks.append((b, trace, end, self.settings.candidates, donors, len(self.history),
                          b.axis == self.best.axis))
        parallel = self.parallel_candidates and type(self.client) is CycleClient and len(tasks) > 1
        if parallel:
            workers = min(len(tasks), max(1, (os.cpu_count() or 2) - 1))
            if self._candidate_pool is None:
                self._candidate_pool = ProcessPoolExecutor(max_workers=workers)
            generated = self._candidate_pool.map(_generate_parent_choices, tasks)
        else:
            generated = map(_generate_parent_choices, tasks)
        self.progress_stage = "并行生成候选" if parallel else "生成候选"
        for b, choices in generated:
            if b.axis == self.best.axis:
                self.add_common_bursts(choices, b, end)
            for axis, move in choices.items():
                if axis in self.expanded or axis in parents or axis in proposals:
                    continue
                proposals[axis] = (*b.path, move.describe(self.names))
                sources[axis] = b, move.kind
        self.progress_stage = f"模拟 {len(proposals)} 条候选"
        ranked = sorted(self.evaluate(proposals), key=lambda b: -b.metric)
        if self.stop.is_set():
            return
        width = self.settings.width
        self.progress_stage = "筛选分支"
        rescan = {}
        segment_branches = [
            branch for branch in ranked
            if sources[branch.axis][1] in ("相位换段", "换段")
        ][:min(width, 2)]
        per_segment = max(1, self.settings.candidates // 16)
        for branch in segment_branches:
            if self.stop.is_set():
                return
            parent, _ = sources[branch.axis]
            local = segment_rescan_moves(branch.axis, parent.axis, self.trace(branch), end)
            added = 0
            for axis, move in local:
                if axis in proposals or axis in parents or axis in self.expanded or axis in rescan:
                    continue
                rescan[axis] = (*branch.path, move.describe(self.names))
                sources[axis] = branch, "分段复扫"
                added += 1
                if added >= per_segment:
                    break
        if rescan:
            self.progress_stage = f"复扫 {len(rescan)} 条候选"
            ranked.extend(self.evaluate(rescan))
            if self.stop.is_set():
                return
            proposals.update(rescan)
            ranked.sort(key=lambda branch: -branch.metric)
            self.log(
                f"分段交叉后逐帧复扫：选取 {len(segment_branches)} 条实测分段轴，"
                f"生成 {len(rescan)} 条相邻帧、事件边界或双人联动候选。"
            )
        # 用已测成绩快速组合两处相容改动；父轴不同时不能直接拼接。
        extra = {}
        for parent in self.frontier:
            picks = []
            behaviors = set()
            for branch in ranked:
                if sources[branch.axis][0] != parent or branch.metric < parent.metric:
                    continue
                key = self.behavior[branch.axis]
                if key not in behaviors:
                    picks.append(branch)
                    behaviors.add(key)
                if len(picks) == 12:
                    break
            for axis, reasons in combined_axes(parent, picks, max(1, self.settings.candidates // 4)):
                if axis in proposals or axis in extra or axis in parents or axis in self.expanded:
                    continue
                extra[axis] = (*parent.path, "组合高分分支：" + "；".join(reasons))
                sources[axis] = parent, "组合"
        if extra:
            self.progress_stage = f"评估 {len(extra)} 条组合候选"
            ranked.extend(self.evaluate(extra))
            if self.stop.is_set():
                return
            ranked.sort(key=lambda b: -b.metric)
            proposals.update(extra)
        ranked = self.confirmed_ranking(ranked, self.best)
        if self.stop.is_set():
            return
        if ranked:
            self.progress_stage = "提取入围分支事件"
            if ranked[0].metric > self.best.metric:
                self.best = ranked[0]
                delta = self.best.actual_damage - self.baseline.actual_damage
                change = f"较基线 {delta:+,}" if delta else "与基线持平"
                self.log(f"复核后整场评分新高 {self.best.metric:,.0f}，首种子实伤 {self.best.actual_damage:,}"
                         f"（{change}），实放 UB {self.best.counts}，分支末步：{self.best.path[-1]}")
            # 同分同实放帧通常只是输入表中多了一个没有放出的 UB。
            # 只折叠本层父代名额，下一层仍可由不同循环生成该输入。
            representatives = {}
            for b in ranked:
                key = (b.metric, self.behavior[b.axis])
                representatives.setdefault(key, b)
            ranked = list(representatives.values())
            # 低伤的前置改动也有独立的复跑名额。
            self.record_counts(ranked)
            shortlist = list(ranked[:width])
            # 给已多开 UB 的新循环留独立名额，即使刚改完时还没把伤害调好。
            variants = {}
            for b in ranked:
                variants.setdefault(b.counts, b)
            more = sorted(variants.values(), key=lambda b: (sum(b.counts), b.metric), reverse=True)
            shortlist.extend(more[:width])
            # 每个操作家族先选评分最高的代表，只为可能入围的轴请求大回放。
            for kind in ("调充能", "群充联动", "删刀", "补刀", "调帧", "重排", "联动", "小技能衔接", "恢复可放", "受击衔接",
                         "换循环", "换段", "相位换段", "分段复扫", "对齐爆发", "世界线对齐", "组合"):
                representative = next((b for b in ranked if sources[b.axis][1] == kind), None)
                if representative:
                    shortlist.append(representative)
            distinct = list(dict.fromkeys(shortlist))
            evidence = {}
            for b in distinct if width > 1 else ():
                if self.stop.is_set():
                    return
                parent, _ = sources[b.axis]
                t, prior = self.trace(b), self.trace(parent)
                earlier = sum(a < prev for lane, old in zip(t.ready, prior.ready) for a, prev in zip(lane, old))
                evidence[b] = (t.opportunities(), earlier, t.earlier_hits(prior), max(t.energy), b.metric)
            picks = [ranked[0]]
            if width >= 3 and more[0] != picks[0] and sum(more[0].counts) > sum(picks[0].counts):
                picks.append(more[0])
            for kind in ("相位换段",):
                representative = next(
                    (branch for branch in distinct if sources[branch.axis][1] == kind),
                    None,
                )
                if representative is not None and representative not in picks and len(picks) < width:
                    picks.append(representative)
            for idx in range(4):
                if len(picks) >= width:
                    break
                remaining = [b for b in distinct if b not in picks and evidence[b][idx] > 0]
                if remaining:
                    picks.append(max(remaining, key=lambda b: (evidence[b][idx], b.metric)))
            if len(picks) < width:
                diverse = [b for b in more if b.counts not in {p.counts for p in picks}]
                if diverse:
                    picks.append(max(diverse, key=lambda b: b.metric))
            picks.extend(b for b in distinct if b not in picks)
            next_frontier = picks[:width]
        else:
            next_frontier = []
        self.behavior.clear()
        self.expanded.update(parents)
        # 在探索其它循环的同时给历史最高轴留一个名额。每层轮换取样。
        if width > 1 and next_frontier and all(b.axis != self.best.axis for b in next_frontier):
            next_frontier[-1] = self.best
        self.frontier = next_frontier
        self.traces = {b.axis: self.traces[b.axis] for b in next_frontier if b.axis in self.traces}
        self.history.append(dict(damage=self.best.metric, simulations=self.simulations))
        self.log(f"第 {len(self.history)} 层测试 {len(proposals)} 条轴，保留 {len(next_frontier)} 个分支。")
        self.progress_stage = "等待下一层"

    def close(self):
        if self._candidate_pool is not None:
            self._candidate_pool.shutdown(wait=True, cancel_futures=True)
            self._candidate_pool = None


    def polish(self):
        parent = self.best
        round_no = len(self.polish_history)
        end = min(FRAME_CEILING, self.settings.battle_time * 60 - 1)
        tested = self._local_polish(parent, end, round_no) if self.settings.polish_stalls else 0
        if self.stop.is_set():
            return
        self.polish_history.append(dict(damage=self.best.metric, gain=self.best.metric - parent.metric,
                                        candidates=tested, sweep_candidates=0,
                                        sweep_complete=not bool(self.settings.sweep_step)))
        scanned = self._full_interval_sweep(end) if self.settings.sweep_step else 0
        gain = self.best.metric - parent.metric
        self.polish_history[-1].update(damage=self.best.metric, gain=gain, candidates=tested + scanned,
                                       sweep_candidates=scanned, sweep_complete=not self.stop.is_set())
        self.log(f"精调第 {round_no + 1} 轮，测试 {tested + scanned} 条候选，整场提升 {gain:,.0f}。")

    def _local_polish(self, parent, end, round_no):
        trace = self.trace(parent)
        proposals = polish_moves(parent.axis, trace, end, self.settings.candidates, round_no)
        add_burst_choices(proposals, parent.axis, trace, end, max(1, self.settings.candidates // 4))
        self.add_common_bursts(proposals, parent, end)
        loci = locus_moves(parent.axis, trace, end, max(1, self.settings.candidates // 3), round_no)
        for axis, move in loci.items():
            proposals.setdefault(axis, move)
        paths = {axis: (*parent.path, move.describe(self.names)) for axis, move in proposals.items()}
        return self._polish_candidates(paths, end)

    def _polish_candidates(self, paths, end, *, exact=False):
        paths = {axis: path for axis, path in paths.items() if self.preserves_prefix(axis)}
        ranked = self.evaluate(paths)
        if not self.stop.is_set():
            if not exact:
                self.record_counts(ranked)
            for candidate in sorted(ranked, key=lambda branch: -branch.metric):
                if self.stop.is_set() or candidate.metric <= self.best.metric:
                    break
                actual = self.behavior[candidate.axis] + candidate.axis[5:]
                if (exact and actual != candidate.axis) or not self.preserves_prefix(actual):
                    continue
                evaluate_fresh = getattr(self.client, "evaluate_fresh", self.client.evaluate)
                replay = evaluate_fresh([actual])[0]
                if (replay.metric == candidate.metric and replay.damage == candidate.actual_damage
                        and replay.first_expected == candidate.expected_damage
                        and replay.ub_frames[:5] == actual[:5] and not replay.warnings
                        and (replay.result == 0 or replay.battle_frames >= end)):
                    self.best = Branch.measured(actual, candidate.path, replay)
                    self.record_counts([self.best])
                    self.traces = {axis: trace for axis, trace in self.traces.items() if axis == actual}
                    break
        self.behavior.clear()
        return len(ranked)

    def _scan_group(self, parent, moves, end, *, exact=False):
        chunk_size = max(1, self.settings.batch_size // self.settings.samples)
        tested = 0
        while not self.stop.is_set() and (batch := list(islice(moves, chunk_size))):
            paths = {}
            for move in batch:
                axis = move.apply(parent.axis, end)
                if axis is not None and axis != parent.axis:
                    paths.setdefault(axis, (*parent.path, move.describe(self.names)))
            tested += self._polish_candidates(paths, end, exact=exact)
        return tested

    def _full_interval_sweep(self, end):
        first = max(FRAME_FLOOR, self.settings.lock_until + 1)
        step = self.settings.sweep_step
        tested = 0
        for role in range(5):
            self.progress_stage = f"全区间扫描：{self.names[role]}"
            for slot in range(len(self.best.axis[role])):
                if self.stop.is_set():
                    return tested
                parent = self.best
                tested += self._scan_group(parent, coordinate_scan(parent.axis, role, slot, first, end, step),
                                           end, exact=True)
            parent = self.best
            tested += self._scan_group(parent, structure_scan(parent.axis, role, first, end, step), end)
        self.progress_stage = "扫描后半场整体平移"
        parent = self.best
        tested += self._scan_group(parent, tail_scan(parent.axis, first, end, step), end, exact=True)
        if self.polish_history:
            self.polish_history[-1]["sweep_complete"] = not self.stop.is_set()
        return tested

    def needs_polish(self):
        n = self.settings.polish_limit
        return n > 0 and (len(self.polish_history) < n
                          or any(row["gain"] > 0 or not row.get("sweep_complete", True)
                                 for row in self.polish_history[-n:]))


class CycleSession:
    def __init__(self, save, settings, run_dir, *, log=print, resume_state=None, client=None):
        self.save, self.settings, self.log = save, settings, log
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.workbook = None
        self.summary = {}
        client = client or CycleClient(
            context=save.request_context(battle_time=settings.battle_time, battle_seed=settings.seed),
            endpoint=settings.endpoint, seeds=JobSettings(seed=settings.seed, samples=settings.samples).seeds(),
            timeout=settings.timeout, batch_size=settings.batch_size, log=log,
        )
        self.job = CycleJob(save, settings, client, log, resume_state)
        write_json(self.run_dir / CONFIG, dict(mode="cycle", excel=str(save.path), settings=asdict(settings)))

    @property
    def cancelled_requested(self):
        return self.job.stop.is_set()

    def cancel(self):
        self.job.cancel()

    def close(self):
        self.job.close()
        self.job.client.close()

    def _save_stopped_best(self):
        job = self.job
        best = job.best if job.best and job.best.actual_damage is not None else None
        if job.results:
            axis, out = max(job.results.items(), key=lambda item: item[1].metric)
            if best is None or out.metric > best.metric:
                try:
                    evaluate_fresh = getattr(job.client, "evaluate_fresh", job.client.evaluate)
                    replay = evaluate_fresh([axis])[0]
                    if best is None or replay.metric > best.metric:
                        best = Branch.measured(axis, ("停止前候选独立复核",), replay)
                except TuneError as error:
                    self.log(f"停止时复核失败，保存已确认的结果。{error}")
        if best:
            metric, frames, path = best.metric, best.axis, best.path
            damage, expected_damage = best.actual_damage, best.expected_damage
        else:
            metric = 0.0
            path = ("没有完成候选评估，保存原始轴",)
            frames = self.save.frames
            damage = int(self.save.raw.get("totalDamage") or 0)
            expected_damage = (self.save.raw.get("exceptDamage") or 0) * 10000
        workbook = self.run_dir / "停止时最高结果.xlsx"
        write_tuned_save(
            workbook, self.save, frames, battle_seed=self.settings.seed, damage=damage,
            expected_damage=expected_damage,
            summary=[["循环搜索停止结果"], ["最高评分伤害", f"{metric:,.0f}"],
                     ["首种子实战伤害", f"{damage:,}"],
                     ["首种子期望伤害", f"{expected_damage:,.0f}" if expected_damage is not None else "算器未返回"],
                     ["候选来源", "；".join(path)],
                     ["运行状态", "已停止，保存停止前已评估的最高候选。"]],
        )
        self.workbook = workbook
        self.summary = dict(
            mode="cycle", cancelled=True, baseline=job.baseline.metric if job.baseline else None,
            final=metric, battles=job.simulations, path=list(path), result_workbook=str(workbook),
        )
        write_json(self.run_dir / REPORT_JSON, self.summary)
        (self.run_dir / REPORT_MD).write_text(
            "# 循环搜索\n\n"
            f"已停止，停止前已确认的最高评分为 {metric:,.0f}，实战伤害为 {damage:,}。\n\n"
            f"候选来源：{'；'.join(path)}\n\n结果表：{workbook}\n",
            encoding="utf8",
        )
        self.log(f"已停止，当前最高结果已保存：{workbook}")

    @keep_failed_candidate
    def run(self):
        job = self.job
        materialized = materialize_saved_modes(
            self.save, endpoint=self.settings.endpoint, battle_time=self.settings.battle_time,
            seed=self.settings.seed, timeout=self.settings.timeout, log=self.log,
            resume=job.baseline is not None,
        )
        disable_client_modes(job.client)
        if materialized:
            job.client.imported_modes_materialized = True
        if not self.cancelled_requested:
            if job.baseline is None:
                job.initialize()
            elif job.baseline.actual_damage is None:
                job.refresh_legacy_scores()
        while job.frontier and len(job.history) < self.settings.depth and not self.cancelled_requested:
            n = self.settings.flat_layers
            if n and self.settings.polish_stalls and len(job.history) >= n:
                previous = job.history[-n-1]["damage"] if len(job.history) > n else job.baseline.metric
                if job.history[-1]["damage"] <= previous:
                    self.log(f"连续 {n} 层没有新高，转入最高轴精调。")
                    break
            job.advance()
            write_json(self.run_dir / STATE, job.checkpoint())
        write_json(self.run_dir / STATE, job.checkpoint())
        if self.cancelled_requested:
            self._save_stopped_best()
            return 130
        while job.needs_polish() and not self.cancelled_requested:
            job.polish()
            write_json(self.run_dir / STATE, job.checkpoint())
        if self.cancelled_requested:
            self._save_stopped_best()
            return 130
        best, base = job.best, job.baseline
        paired = []
        if self.settings.review_seeds:
            seeds = JobSettings(seed=self.settings.seed, samples=self.settings.review_seeds).seeds()
            with verifying(best.axis, best.metric):
                paired = job.client.paired_review(base.axis, best.axis, seeds, job.stop.is_set)
            if self.cancelled_requested:
                self._save_stopped_best()
                return 130
        timing = []
        if self.settings.timing_radius:
            end = min(FRAME_CEILING, self.settings.battle_time * 60 - 1)
            self.log(f"复测成品 UB 的操作容错，每组测试前后各 {self.settings.timing_radius} 帧。")
            with verifying(best.axis, best.metric):
                timing = job.client.timing_review(best.axis, end, self.settings.timing_radius, job.stop.is_set)
            if self.cancelled_requested:
                self._save_stopped_best()
                return 130
        lines = [f"起点评分 {base.metric:,.0f}，首种子实伤 {base.actual_damage:,}，实放 UB {base.counts}",
                 f"最终评分 {best.metric:,.0f}，首种子实伤 {best.actual_damage:,}，实放 UB {best.counts}",
                 f"实际 UB 次数按首个种子统计，位号顺序为 {'、'.join(job.names)}。",
                 *best.path, "实放总次数及各自最高整场期望伤害",
                 *(f"{n} 发　{b.metric:,.0f}　{b.counts}" for n,b in sorted(job.by_count.items()))]
        if job.polish_history:
            lines.append(f"精调 {len(job.polish_history)} 轮，连续 {self.settings.polish_stalls} 轮持平。")
            if self.settings.sweep_step:
                lines.append(f"精调后逐刀扫描相邻实放 UB 间隔，步长 {self.settings.sweep_step} 帧。")
        if paired:
            for key, label in (("metric", "评分（优先蓝字）"), ("damage", "黑字")):
                gains = [r[f"best_{key}"] - r[f"original_{key}"] for r in paired]
                lines.append(f"{label}配对 {len(gains)} 组，胜 {sum(g > 0 for g in gains)} 组，"
                             f"平均差 {sum(gains)/len(gains):+,.1f}，范围 {min(gains):+,.0f} 至 {max(gains):+,.0f}。")
            lines.append(f"成品出现释放警告 {sum(bool(r['best_warnings']) for r in paired)} 场。")
        if timing:
            lines.append(f"操作容错复测半径 {self.settings.timing_radius} 帧，"
                         "按首种子同帧实放选点，使用全部评分种子复测。")
            for group in timing:
                names = "、".join(
                    f"{job.names[op['role'] - 1]} UB{op['ub']}（{text(op['frame'])} 帧，偏移 × {op['direction']:+d}）"
                    for op in group["operations"]
                )
                lines.append(f"{names}，连续通过 {group['min_offset']:+d} 至 {group['max_offset']:+d} 帧。")
        winners = {"循环搜索结果.xlsx": best}
        extra = [b for n, b in job.by_count.items() if n > sum(base.counts)]
        if extra:
            for b in (max(extra, key=lambda x: x.metric), max(extra, key=lambda x: sum(x.counts))):
                if b != best:
                    winners[f"{sum(b.counts)}发分支.xlsx"] = b
        # 先在临时目录验证全套结果，中断或复核不一致时不发布候选。
        with TemporaryDirectory(dir=self.run_dir) as staging:
            for name, b in winners.items():
                if self.cancelled_requested:
                    self._save_stopped_best()
                    return 130
                with verifying(b.axis, b.metric, notes=[["分支", name], *[[step] for step in b.path]]):
                    out = job.client.evaluate([b.axis])[0]
                    rows = lines if b == best else [f"期望伤害 {b.metric:,.0f}，实际 UB {b.counts}", *b.path]
                    pending = Path(staging) / name
                    write_tuned_save(pending, self.save, b.axis, battle_seed=self.settings.seed,
                                     damage=out.damage, expected_damage=out.first_expected, summary=[["循环搜索"]] + [[line] for line in rows])
                    exported = read_save(pending, require_frames=False, allow_empty=True)
                    check = job.client.verify_export(exported, self.settings)
                    if (out.metric != b.metric or check.metric != b.metric or check.ub_frames[:5] != out.ub_frames[:5]
                            or check.damage != out.damage or check.damage != b.actual_damage
                            or check.first_expected != out.first_expected or check.first_expected != b.expected_damage
                            or check.battle_frames != out.battle_frames
                            or tuple(map(len, check.ub_frames[:5])) != b.counts):
                        raise TuneError(f"{name} 读回复核与搜索成绩或实放 UB 次数不一致，请检查算器和数据版本。")
            if self.cancelled_requested:
                self._save_stopped_best()
                return 130
            for name in winners:
                (Path(staging) / name).replace(self.run_dir / name)
        self.workbook = self.run_dir / "循环搜索结果.xlsx"
        self.summary = dict(mode="cycle", baseline=base.metric, final=best.metric, ub_before=base.counts,
                            baseline_actual_damage=base.actual_damage, final_actual_damage=best.actual_damage,
                            ub_after=best.counts, path=best.path, branches=list(winners)[1:],
                            best_by_count={n: b.metric for n, b in job.by_count.items()},
                            battles=job.simulations, cache_hits=getattr(job.client, "cache_hits", 0),
                            cache_misses=getattr(job.client, "cache_misses", 0),
                            polish_history=job.polish_history,
                            sweep_step=self.settings.sweep_step,
                            paired_review=paired, timing_radius=self.settings.timing_radius,
                            timing_review=timing, result_workbook=str(self.workbook))
        write_json(self.run_dir / REPORT_JSON, self.summary)
        (self.run_dir / REPORT_MD).write_text("# 循环搜索\n\n" + "\n\n".join(lines), encoding="utf8")
        self.log(f"读回复核通过，结果轴 {self.workbook}")
        return 0
