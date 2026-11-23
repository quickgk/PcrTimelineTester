"""用明确的 UB 帧模拟 O/X 操作，并寻找队友 UB、Boss UB 锚点。"""
from collections import OrderedDict
from dataclasses import replace
from itertools import zip_longest
from math import ceil
from random import Random

from .zero import TEAM_SIZE, STATS_BITS, ub_frames

TIE_ORDERS = tuple(
    tuple((start + offset) % TEAM_SIZE for offset in range(TEAM_SIZE))
    for start in range(TEAM_SIZE)
) + tuple(
    tuple((start - offset) % TEAM_SIZE for offset in range(TEAM_SIZE))
    for start in range(TEAM_SIZE)
)


def cast_order(lanes):
    return tuple(sorted((float(value), role) for role, row in enumerate(lanes[:TEAM_SIZE]) for value in row))


def skill_ready_frames(stats):
    ready_frames = []
    for lane in stats.get("SkillReadyCrossingFrames") or ():
        frames = set()
        for frame in lane or ():
            try:
                frame = int(frame)
            except (TypeError, ValueError):
                continue
            if frame > 0:
                frames.add(frame)
        ready_frames.append(tuple(sorted(frames)))
    return tuple(ready_frames)


def player_lanes(casts):
    rows = [[] for _ in range(TEAM_SIZE)]
    for frame, role in casts:
        rows[role].append(frame)
    return tuple(map(tuple, rows))


def boss_casts(stats, enemies):
    # SkillExecEvents 同时包含召唤物、普通技能及开场配置。只取实际敌人的 UB。
    ids = {enemy["unitId"] for enemy in enemies if isinstance(enemy, dict) and "unitId" in enemy}
    return {e["StartFrame"] for e in stats.get("SkillExecEvents") or ()
            if e.get("UnitId") in ids and e.get("SkillId") == e["UnitId"] * 10 + 1
            and e.get("StartFrame", 0) > 0}


def next_operations(prefix, stats, units, boss_frames=()):
    """只发前缀，观察没有下一发 UB 打断时的 TP 状态和技能自然结束帧。"""
    last = int(prefix[-1][0]) if prefix else 0
    next_order = sum(int(at) == last for at, _ in prefix)
    choices = {}
    ready_crossings = skill_ready_frames(stats)
    tp = [[] for _ in units]
    skills = {uid: [] for uid in units}
    for event in stats.get("TpChangeEvents") or ():
        role = event.get("TargetLaneIndex", -1)
        if 0 <= role < len(units):
            tp[role].append(event)
    for event in stats.get("SkillExecEvents") or ():
        if event["UnitId"] in skills:
            skills[event["UnitId"]].append((event["StartFrame"], event["EndFrame"]))
    def full(events, frame):
        for event in reversed(events):
            if event["Frame"] <= frame:
                return event.get("IsReadyAfter", False) or (
                    event.get("EnergyCap", 0) > 0 and event.get("EnergyAfter", 0) >= event["EnergyCap"])
        return False

    for role, events in enumerate(tp):
        triggers = [(int(at), source) for at, source in prefix if source != role]
        triggers += [(at, TEAM_SIZE) for at in sorted(boss_frames)]
        triggers += [(e["Frame"], None) for e in events if e.get("CrossedReady")]
        for at, source in triggers:
            if not full(events, at):
                continue
            origin = ("自身 TP 满" if source is None else
                      f"{at} 帧 Boss UB" if source == TEAM_SIZE else f"{at} 帧 {source + 1} 号位 UB")
            end = next((b for a, b in skills[units[role]] if a <= at and (b < 0 or at < b)), at)
            for dest, flag in ((at, True), (end, False)):
                if dest < last or dest <= 0 or not full(events, dest):
                    continue
                # 同一角色不能在一个逻辑帧重复消费 TP。
                if any(r == role and int(t) == dest for t, r in prefix):
                    continue
                frame = round(dest + (next_order / 1000 if dest == last else 0), 3)
                if not flag and any(at < e["Frame"] <= dest and not e.get("IsReadyAfter", True)
                                    for e in events):
                    continue
                operation = "立即释放" if flag else "等待收招"
                choices.setdefault((frame, role), (flag, f"{origin} → {role + 1} 号位"
                                                f" {operation}（{dest} 帧）"))
        if role < len(ready_crossings):
            for dest in ready_crossings[role]:
                if dest < last or any(r == role and int(t) == dest for t, r in prefix):
                    continue
                frame = round(dest + (next_order / 1000 if dest == last else 0), 3)
                choices.setdefault((frame, role), (True, f"{role + 1} 号位恢复可释放（{dest} 帧）"))
    return choices


class AnchorSearch:
    def __init__(self, evaluator, save):
        self.evaluator = evaluator
        self.tail = tuple(map(tuple, save.frames[TEAM_SIZE:]))
        self.cache = OrderedDict()
        self.ready_frames = {}
        self.skill_boundaries = {}
        self.party_boundaries = {}
        self.tried = OrderedDict()
        self.neighbor_key = None
        self.remaining = []

    def request(self, prefix, seed, trace):
        body = self.evaluator.request_for(player_lanes(prefix) + self.tail, seed=seed)
        calc_stats = STATS_BITS | 64
        if trace:
            calc_stats |= 4 | 16 | 32
        body.update(IsAutoMode=False, IsSetMode=False, SetToggles=[False] * TEAM_SIZE,
                    CalcStats=calc_stats)
        return body

    def warm(self, prefixes, seed):
        unit_roles = {unit: role for role, unit in enumerate(self.evaluator.units)}
        missing = list(dict.fromkeys(p for p in prefixes if (seed, p) not in self.cache))
        for start in range(0, len(missing), 12):
            part = missing[start:start + 12]
            requests = [self.request(p, seed, True) for p in part]
            for p, body, row in zip(part, requests, self.evaluator._post(requests), strict=True):
                self.evaluator._score(row, body)
                stats = row.get("Stats") or {}
                self.ready_frames[seed, p] = skill_ready_frames(stats)
                boundaries = [[] for _ in self.evaluator.units]
                party_boundaries = set()
                for event in stats.get("TpChangeEvents") or ():
                    role = event.get("TargetLaneIndex", -1)
                    if 0 <= role < len(boundaries) and event.get("Frame", 0) > 0:
                        boundaries[role].append(event["Frame"])
                for event in stats.get("HitTraceEvents") or ():
                    frame = event.get("Frame", 0)
                    for unit_id in (event.get("SourceUnitId"), event.get("TargetUnitId")):
                        role = unit_roles.get(unit_id)
                        if role is not None and frame > 0:
                            boundaries[role].append(frame)
                for event in stats.get("SkillExecEvents") or ():
                    frames = (event.get("StartFrame"), event.get("EndFrame"))
                    party_boundaries.update(frame for frame in frames if isinstance(frame, (int, float)) and frame > 0)
                    role = unit_roles.get(event.get("UnitId"))
                    if role is None:
                        continue
                    boundaries[role].extend(
                        frame for frame in frames
                        if isinstance(frame, (int, float)) and frame > 0
                    )
                for event in stats.get("BuffDebuffEvents") or ():
                    frames = (event.get("StartFrame"), event.get("EndFrame"))
                    party_boundaries.update(frame for frame in frames if isinstance(frame, (int, float)) and frame > 0)
                    for unit_id in (event.get("SourceUnitId"), event.get("TargetUnitId")):
                        role = unit_roles.get(unit_id)
                        if role is not None:
                            boundaries[role].extend(
                                frame for frame in frames
                                if isinstance(frame, (int, float)) and frame > 0
                            )
                for role, actual in enumerate(ub_frames(row)):
                    boundaries[role].extend(actual)
                self.skill_boundaries[seed, p] = tuple(tuple(sorted(set(row))) for row in boundaries)
                self.party_boundaries[seed, p] = tuple(sorted(party_boundaries))
                actual = cast_order(ub_frames(row))
                bosses = boss_casts(stats, row.get("EnemyList") or ())
                self.cache[seed, p] = (next_operations(p, stats, self.evaluator.units, bosses)
                                       if actual == p else {})

    def evaluate_plans(self, candidates):
        """把每人逐刀 O/X 计划转换为显式 UB 帧，再按这些帧整场复核。"""
        if not candidates:
            return []
        seed = self.evaluator.settings.seed
        contexts = []
        for candidate_index, (plan, slots) in enumerate(candidates):
            normalized = tuple(tuple(bool(flag) for flag in row) for row in plan[:TEAM_SIZE])
            normalized += ((),) * (TEAM_SIZE - len(normalized))
            for tie_order in TIE_ORDERS:
                contexts.append({
                    "candidate_index": candidate_index,
                    "tie_order": tie_order,
                    "plan": normalized,
                    "slots": tuple(tuple(row) for row in slots),
                    "casts": (),
                    "counts": [0] * TEAM_SIZE,
                })

        active = list(range(len(contexts)))
        while active:
            self.warm([contexts[index]["casts"] for index in active], seed)
            next_active = []
            for index in active:
                context = contexts[index]
                prefix = context["casts"]
                choices = self.cache[seed, prefix]
                eligible = []
                for cast, (is_set, _label) in choices.items():
                    _frame, role = cast
                    count = context["counts"][role]
                    row = context["plan"][role]
                    if count >= len(row) or bool(row[count]) != bool(is_set):
                        continue
                    eligible.append(cast)
                if not eligible:
                    context["done"] = True
                    continue
                earliest = min(eligible)
                same_frame = [cast for cast in eligible if int(cast[0]) == int(earliest[0])]
                priority = {role: index for index, role in enumerate(context["tie_order"])}
                cast = min(same_frame, key=lambda item: priority[item[1]])
                context["casts"] = tuple(sorted((*prefix, cast)))
                context["counts"][cast[1]] += 1
                next_active.append(index)
            active = next_active

        paths = list(dict.fromkeys(context["casts"] for context in contexts))
        lanes = [player_lanes(path) + self.tail for path in paths]
        seeds = self.evaluator.settings.seeds()
        requests = [self.request(cast_order(lane), current_seed, False)
                    for lane in lanes for current_seed in seeds]
        replies = self.evaluator._post(requests)
        scores_by_path = {}
        for path_index, casts in enumerate(paths):
            lane = lanes[path_index]
            group_start = path_index * len(seeds)
            group = replies[group_start:group_start + len(seeds)]
            group_requests = requests[group_start:group_start + len(seeds)]
            scores = [self.evaluator._score(reply, request)
                      for reply, request in zip(group, group_requests, strict=True)]
            matches = all(cast_order(ub_frames(reply)) == casts
                          for reply in group)
            if not matches:
                score = replace(scores[0], damage=-1e30, result=3,
                                lanes=lane, steps=("指定 UB 帧未能逐刀复现，此方案无效",))
                scores_by_path[casts] = score
                continue
            steps = self.validate(casts, seed)
            if steps is None or any(self.validate(casts, other_seed) != steps for other_seed in seeds[1:]):
                score = replace(scores[0], damage=-1e30, result=3,
                                lanes=lane, steps=("指定 UB 帧无法映射为 O/X 操作，此方案无效",))
                scores_by_path[casts] = score
                continue
            damage = sum(score.damage for score in scores) / len(scores)
            scores_by_path[casts] = replace(
                scores[0], damage=damage, lanes=lane,
                actual=ub_frames(group[0]),
                steps=tuple(label for _flag, label in steps),
                presses=0,
            )
        best = [None] * len(candidates)
        for context in contexts:
            score = scores_by_path[context["casts"]]
            index = context["candidate_index"]
            prior = best[index]
            if prior is None or (score.is_win, score.damage, score.frames) > (
                prior.is_win, prior.damage, prior.frames
            ):
                best[index] = replace(score, plan=context["plan"], input_windows=context["slots"])
        return best

    def validate(self, casts, seed, *, allow_manual=False):
        prefixes = [casts[:i] for i in range(len(casts))]
        self.warm(prefixes, seed)
        steps = []
        prior_casts = []
        for prefix, cast in zip(prefixes, casts):
            role = cast[1]
            tp_frames = self.ready_frames.get((seed, prefix), ())
            role_ready_frames = tp_frames[role] if role < len(tp_frames) else ()
            same_frame_after_ally = any(
                prior_role != role and int(prior_frame) == int(cast[0])
                for prior_frame, prior_role in prior_casts
            )
            ready_at_cast = int(cast[0]) in role_ready_frames
            if same_frame_after_ally or ready_at_cast:
                reason = "同帧队友 UB 后 SET" if same_frame_after_ally else "服务端 UB 可释放帧 SET"
                steps.append((False, f"{cast[0]:g} 帧{reason}"))
                prior_casts.append(cast)
                continue
            choices = self.cache[seed, prefix]
            operation = choices.get(cast)
            if operation is None:
                operation = next((
                    value for (frame, role), value in choices.items()
                    if role == cast[1] and int(frame) == int(cast[0])
                ), None)
            if operation is not None:
                steps.append(operation)
            elif not allow_manual:
                return None
            else:
                steps.append((None, f"{cast[0]:g} 帧 {cast[1]+1} 号位手动目押"))
            prior_casts.append(cast)
        while len(self.cache) > 512:
            key, _value = self.cache.popitem(last=False)
            self.ready_frames.pop(key, None)
            self.skill_boundaries.pop(key, None)
            self.party_boundaries.pop(key, None)
        return steps

    def reduce_reference(self, baseline, cancelled, previous=None):
        """在可回放的参照上替换目押，逐步保留仍满足伤害、实放刀数的路线。"""
        settings = self.evaluator.settings
        seeds = settings.seeds()
        casts = cast_order(baseline["reference_casts"])
        floor = baseline["reference_damage"] * (1 - settings.damage_drop_pct / 100)
        min_count = ceil(len(casts) * settings.min_ub_ratio_pct / 100)
        limit = settings.max_presses

        def replay(variants):
            requests = [self.request(v, seed, False) for v in variants for seed in seeds]
            replies = self.evaluator._post(requests)
            for i, path in enumerate(variants):
                offset = i * len(seeds)
                group = replies[offset:offset + len(seeds)]
                scores = [self.evaluator._score(row, req) for row, req in
                          zip(group, requests[offset:offset + len(seeds)], strict=True)]
                damage = sum(s.damage for s in scores) / len(scores)
                if (damage >= floor and len(path) >= min_count
                        and all(cast_order(ub_frames(p)) == path for p in group)):
                    yield damage, path

        def describe(path):
            steps = self.validate(path, seeds[0], allow_manual=True)
            for seed in seeds[1:]:
                other = self.validate(path, seed, allow_manual=True)
                if steps != other:
                    return None
            return steps

        if previous:
            casts = cast_order(previous["lanes"])
        seen = {casts}
        initial = list(replay([casts]))
        if not initial or cancelled():
            return None
        steps = describe(casts)
        if steps is None:
            return None
        score = initial[0][0]
        initial_presses = (previous["reference_presses"] if previous else
                           sum(flag is None for flag, _ in steps))
        tested = previous["tested"] if previous else 0
        def rank(presses, damage):
            return -max(0, presses - limit), damage, -presses

        while not cancelled():
            presses = sum(flag is None for flag, _ in steps)
            current_rank = rank(presses, score)
            moves = {}
            prefixes = [casts[:i] for i in range(len(casts))]
            self.warm(prefixes, seeds[0])
            for i, ((frame, role), (flag, _)) in enumerate(zip(casts, steps, strict=True)):
                suffix = casts[i+1:]
                choices = self.cache[seeds[0], prefixes[i]]
                targets = {v for v in choices if v[1] == role}
                if flag is None and presses <= limit:
                    targets.update((round(frame + offset, 3), role) for offset in (-1, 1) if frame + offset > 0)
                # 目标前的队友/Boss UB 可能早于上一位队友出手。退回其所在前缀，
                # 在那里检查 TP 和顺序，后续所有刀仍须整场重放。
                for j in range(i-1, -1, -1):
                    if casts[j][0] < frame - settings.anchor_window:
                        break
                    targets.update(v for v in self.cache[seeds[0], prefixes[j]]
                                   if v[1] == role and v[0] <= frame)
                # 稍晚于目标的队友 UB 要先经过它，再在同一帧 SET。
                for at, ally in suffix:
                    if at > frame + settings.anchor_window:
                        break
                    if ally != role:
                        order = 1 + max((round((t-int(t))*1000) for t, _ in casts if int(t)==int(at)), default=0)
                        targets.add((round(int(at) + order/1000, 3), role))
                for target in targets:
                    distance = abs(target[0] - frame)
                    if not 0 < distance <= settings.anchor_window or target in casts:
                        continue
                    path = tuple(sorted((*casts[:i], target, *suffix)))
                    if path not in seen:
                        moves[path] = min(distance, moves.get(path, float("inf")))
                if len(casts) > min_count:
                    path = casts[:i] + suffix
                    if path not in seen:
                        moves[path] = settings.anchor_window + 1
            best = None
            ordered = sorted(moves, key=lambda path: (moves[path], path))
            for start in range(0, len(ordered), 16):
                if cancelled():
                    break
                part = ordered[start:start+16]
                seen.update(part)
                tested += len(part)
                for damage, path in sorted(replay(part), reverse=True):
                    if presses <= limit and damage < (best[1] if best else score):
                        continue
                    new_steps = describe(path)
                    if new_steps is None:
                        continue
                    count = sum(flag is None for flag, _ in new_steps)
                    candidate_rank = rank(count, damage)
                    if candidate_rank > current_rank and (best is None or candidate_rank > best[0]):
                        best = (candidate_rank, damage, path, new_steps)
            if best is None:
                break
            _, score, casts, steps = best
        return dict(damage=score, ub_count=len(casts), presses=sum(f is None for f, _ in steps),
                    reference_presses=initial_presses, tested=tested,
                    steps=[s for _, s in steps],
                    complete=not cancelled(), auto_mode=False,
                    lanes=player_lanes(casts) + self.tail)

    def evaluate(self, variants, floor=float("-inf"), *, max_presses=None, min_presses=None,
                 parent=None, return_all=False):
        seeds = self.evaluator.settings.seeds()
        max_presses = (
            self.evaluator.settings.max_presses if max_presses is None else int(max_presses)
        )
        variants = list(dict.fromkeys(c for c in variants if c))
        requests = [self.request(casts, seed, False) for casts in variants for seed in seeds]
        replies = self.evaluator._post(requests)
        ranked = []
        repairs = []
        parent_casts = set(cast_order(parent.lanes)) if parent else set()
        for i, casts in enumerate(variants):
            start = i * len(seeds)
            group = replies[start:start + len(seeds)]
            scores = [self.evaluator._score(row, body) for row, body in
                      zip(group, requests[start:start + len(seeds)], strict=True)]
            damage = sum(s.damage for s in scores) / len(scores)
            actual = cast_order(ub_frames(group[0]))
            if damage >= floor and actual == casts and all(
                cast_order(ub_frames(row)) == casts for row in group[1:]
            ):
                ranked.append((damage, casts, scores[0]))
            elif parent and actual != casts and actual:
                changed = set(casts) - parent_casts
                if changed and changed.issubset(actual):
                    repairs.append(actual)
        candidates = []
        for damage, casts, score in sorted(ranked, key=lambda x: (not x[2].is_win, -x[0], -x[2].frames)):
            steps = self.validate(casts, seeds[0], allow_manual=bool(max_presses))
            if steps is None:
                continue
            presses = sum(flag is None for flag, _ in steps)
            if (presses > max_presses
                    or (min_presses is not None and presses < int(min_presses))
                    or any(
                        self.validate(casts, seed, allow_manual=bool(max_presses)) != steps
                        for seed in seeds[1:]
                    )):
                continue
            flags = [[] for _ in range(TEAM_SIZE)]
            for (_, role), (flag, _) in zip(casts, steps):
                flags[role].append(bool(flag))
            candidates.append(replace(
                score,
                damage=damage,
                lanes=player_lanes(casts) + self.tail,
                plan=tuple(map(tuple, flags)),
                steps=tuple(label for _, label in steps),
                presses=presses,
            ))
            if not return_all:
                break
        if repairs:
            candidates.extend(self.evaluate(
                repairs,
                floor,
                max_presses=max_presses,
                min_presses=min_presses,
                return_all=True,
            ))
        if not candidates:
            return [] if return_all else None
        ranked_candidates = sorted(
            {score.lanes: score for score in candidates}.values(),
            key=lambda score: (score.is_win, score.damage, -int(score.presses or 0), score.frames),
            reverse=True,
        )
        return ranked_candidates if return_all else ranked_candidates[0]

    def beam_neighbors(self, score, limit):
        """按固定顺序交替试技能边界与自动时机，续跑时可跳过已尝试帧轴。"""
        casts = cast_order(score.lanes)
        rng = Random(self.evaluator.settings.seed)
        borrowed = self._borrow_ally_windows(casts)
        manual = self._manual_neighbors(casts)
        automatic = list(dict.fromkeys(self._neighbors_for(casts, limit)))
        rng.shuffle(automatic)
        swaps = []
        operations = self.validate(casts, self.evaluator.settings.seed, allow_manual=True)
        if (self.evaluator.settings.max_presses
                and sum(flag is None for flag, _label in operations)
                >= self.evaluator.settings.max_presses):
            swaps = self._pressure_swap_neighbors(casts, operations, borrowed, manual, automatic)
        return list(dict.fromkeys(
            path for pair in zip_longest(borrowed, swaps, manual, automatic) for path in pair
            if path is not None and path != casts
        ))

    def _borrow_ally_windows(self, casts):
        """试把目押 UB 放到队友先放 UB 后的同帧 SET 窗口。"""
        settings = self.evaluator.settings
        if not settings.max_presses:
            return []
        steps = self.validate(casts, settings.seed, allow_manual=True)
        proposals = {}
        for index, ((frame, role), (operation, _label)) in enumerate(zip(casts, steps, strict=True)):
            if operation is not None:
                continue
            later_allies = [
                ally_frame
                for ally_frame, ally_role in casts
                if ally_role != role
                and abs(int(ally_frame) - int(frame)) <= settings.anchor_window
            ]
            for ally_frame in later_allies:
                base = int(ally_frame)
                order = 1 + max(
                    (round((at - int(at)) * 1000) for at, _ in casts if int(at) == base),
                    default=0,
                )
                target = round(base + order / 1000, 3)
                previous = next((at for at, other_role in reversed(casts[:index])
                                 if other_role == role), None)
                following = next((at for at, other_role in casts[index + 1:]
                                 if other_role == role), None)
                if (target == frame or (previous is not None and target <= previous)
                        or (following is not None and target >= following)):
                    continue
                path = tuple(sorted((*casts[:index], (target, role), *casts[index + 1:])))
                proposals[path] = None
        return list(proposals)

    def _pressure_swap_neighbors(self, casts, operations, borrowed, manual, automatic):
        def change(candidate):
            removed = set(casts).difference(candidate)
            added = set(candidate).difference(casts)
            if len(added) != 1 or len(removed) > 1:
                return None
            new = next(iter(added))
            if not removed:
                return new[1], None, new
            old = next(iter(removed))
            return (old[1], old, new) if old[1] == new[1] else None

        demotions = {}
        for candidate in (*borrowed, *automatic):
            edit = change(candidate)
            if edit is None:
                continue
            role, old, new = edit
            if old is None:
                continue
            if operations[casts.index(old)][0] is None:
                demotions[role, old, new] = None

        promotions = {}
        for candidate in manual:
            edit = change(candidate)
            if edit is None:
                continue
            role, old, new = edit
            if old is None or operations[casts.index(old)][0] is not None:
                promotions[role, old, new] = None

        proposals = {}
        limit = max(64, int(self.evaluator.settings.batch) * 32)
        for demotion_role, old_demotion, new_demotion in demotions:
            for promotion_role, old_promotion, new_promotion in promotions:
                if promotion_role == demotion_role:
                    continue
                removed = {old_demotion}
                if old_promotion is not None:
                    removed.add(old_promotion)
                candidate = tuple(sorted((set(casts) - removed)
                                         | {new_demotion, new_promotion}))
                if candidate != casts:
                    proposals[candidate] = None
                    if len(proposals) >= limit:
                        return list(proposals)
        return list(proposals)

    def neighbors(self, score, rng, limit, count, *, add_press=False):
        casts = cast_order(score.lanes)
        key = (casts, limit, bool(add_press))
        if key != self.neighbor_key:
            variants = self._borrow_ally_windows(casts)
            variants.extend(self._manual_neighbors(casts) if add_press
                            else self._neighbors_for(casts, limit))
            self.remaining = [c for c in dict.fromkeys(variants)
                              if c != casts and c not in self.tried]
            self.neighbor_key = key
        selected = rng.sample(self.remaining, min(count, len(self.remaining)))
        used = set(selected)
        self.remaining = [candidate for candidate in self.remaining if candidate not in used]
        self.tried.update((c, None) for c in selected)
        while len(self.tried) > 2048:
            self.tried.popitem(last=False)
        return selected

    def _manual_neighbors(self, casts):
        """Build event-focused timing variants; replay classifies them as AUTO, SET, or manual."""
        settings = self.evaluator.settings
        seed = settings.seed
        steps = self.validate(casts, seed, allow_manual=True)

        prefixes = [casts[:index] for index in range(len(casts) + 1)]
        self.warm(prefixes, seed)
        variants = {}
        window = max(1, int(settings.anchor_window))
        last_frame = int(settings.battle_time) * 60
        event_offsets = (0, -1, 1, -2, 2, -4, 4, -8, 8, -15, 15, -30, 30)
        locus_offsets = (-30, -15, -8, -4, -2, -1, 1, 2, 4, 8, 15, 30)

        def add_target(targets, seen, value, frame):
            value = round(float(value), 3)
            if (value != frame and 0 < value <= last_frame
                    and abs(value - frame) <= window and value not in seen):
                targets.append(value)
                seen.add(value)

        for index, ((frame, role), (flag, _label), prefix) in enumerate(
                zip(casts, steps, prefixes[:-1], strict=True)):
            boundaries = self.skill_boundaries.get((seed, prefix), ())
            ready = self.ready_frames.get((seed, prefix), ())
            anchors = set(boundaries[role] if role < len(boundaries) else ())
            anchors.update(self.party_boundaries.get((seed, prefix), ()))
            anchors.update(ready[role] if role < len(ready) else ())
            anchors.update(candidate_frame for candidate_frame, candidate_role
                           in self.cache[seed, prefix] if candidate_role == role)
            event_anchors = sorted(anchor for anchor in anchors
                                   if abs(anchor - frame) <= window)
            targets = []
            seen_targets = set()
            for anchor in event_anchors:
                for offset in event_offsets:
                    add_target(targets, seen_targets, anchor + offset, frame)
            for offset in locus_offsets:
                add_target(targets, seen_targets, int(frame) + offset, frame)
            # Complete the locus after event-focused candidates so distant frames
            # remain searchable when none of the known event offsets improve damage.
            broad = sorted(range(max(1, int(frame) - window), min(last_frame, int(frame) + window) + 1),
                           key=lambda target: (abs(target - frame), target))
            for target in broad:
                add_target(targets, seen_targets, target, frame)
            suffix = casts[index + 1:]
            occupied = (*casts[:index], *suffix)
            for target in targets:
                if (target, role) not in occupied:
                    variants[tuple(sorted((*casts[:index], (target, role), *suffix)))] = None

        # A new UB can consume TP earned between two existing casts. Include
        # each ready interval so extra manual UB opportunities can join the beam.
        for split, prefix in enumerate(prefixes):
            suffix = casts[split:]
            for role in range(TEAM_SIZE):
                if sum(other == role for _at, other in casts) >= settings.ub_limit:
                    continue
                previous = next((at for at, other in reversed(prefix) if other == role), None)
                following = next((at for at, other in suffix if other == role), None)
                role_ready = self.ready_frames.get((seed, prefix), ())
                ready_frames = role_ready[role] if role < len(role_ready) else ()
                eligible = [ready for ready in ready_frames
                            if (previous is None or ready > previous)
                            and (following is None or ready < following)][:2]
                boundaries = self.skill_boundaries.get((seed, prefix), ())
                role_boundaries = boundaries[role] if role < len(boundaries) else ()
                party = self.party_boundaries.get((seed, prefix), ())
                for ready in eligible:
                    end = min(last_frame, int(ready) + window)
                    targets = [float(ready)]
                    event_frames = sorted({frame for frame in (*role_boundaries, *party)
                                           if ready <= frame <= end})
                    for event_frame in event_frames:
                        for offset in event_offsets:
                            target = round(event_frame + offset, 3)
                            if ready <= target <= end:
                                targets.append(target)
                    targets.extend(range(int(ready) + 1, end + 1))
                    for ally_frame, ally_role in suffix:
                        if ally_role == role or not ready <= ally_frame <= end:
                            continue
                        base = int(ally_frame)
                        order = 1 + max(
                            (round((at - int(at)) * 1000) for at, _ in (*prefix, *suffix)
                             if int(at) == base),
                            default=0,
                        )
                        targets.append(round(base + order / 1000, 3))
                    for target in dict.fromkeys(targets):
                        if ((previous is not None and target <= previous)
                                or (following is not None and target >= following)
                                or (target, role) in prefix or (target, role) in suffix):
                            continue
                        variants[tuple(sorted((*prefix, (target, role), *suffix)))] = None
        return list(variants)

    def _neighbors_for(self, casts, limit):
        seed = self.evaluator.settings.seed
        self.warm([casts[:i] for i in range(len(casts) + 1)], seed)
        variants = []
        for i in range(len(casts) + 1):
            prefix = casts[:i]
            choices = self.cache[seed, prefix]
            for candidate in choices:
                frame, role = candidate
                if i < len(casts) and casts[i] == candidate:
                    continue
                # 调整一人的下一刀或在收尾补刀，保留其他队友的操作供整场复核。
                suffix = list(casts[i:])
                old = next((v for v in suffix if v[1] == role), None)
                if old:
                    if (candidate < old and candidate not in suffix
                            and sum(r == role for _, r in casts) < limit):
                        # 保留原来的下一刀，交给整场回包判断后续充能能否补回。
                        variants.append(tuple(sorted((*prefix, candidate, *suffix))))
                    suffix.remove(old)
                elif sum(r == role for _, r in casts) >= limit:
                    continue
                if (frame, role) not in suffix:
                    variants.append(tuple(sorted((*prefix, candidate, *suffix))))
        while len(self.cache) > 512:
            key, _value = self.cache.popitem(last=False)
            self.ready_frames.pop(key, None)
            self.skill_boundaries.pop(key, None)
            self.party_boundaries.pop(key, None)
        return variants

