"""界面确认用的战斗场次估算。"""

import math

from . import modes
from .roster import RESULT_LIMIT, TEAM_SIZE, _allocations, accessory_options, team_count


def roster_team_battles(save, settings, team):
    combinations = 2 ** TEAM_SIZE if settings.every_combo else 1
    return combinations * settings.samples * math.prod(
        map(len, accessory_options(settings, team, save.is_clan_battle))
    )


def roster_battles(save, settings, *, state=None):
    state = state or {}
    if settings.test_current_team:
        team = settings.current_team
        source = tuple(save.unit_ids)
        reference = len(source) == TEAM_SIZE and set(source) == set(team)
        evaluate_team = not state.get("cursor") and (not reference or source != team)
        evaluate_reference = reference and not state.get("reference")
        evaluations = int(evaluate_team) + int(evaluate_reference)
        return evaluations * roster_team_battles(save, settings, team) + 1

    teams = team_count(settings)
    sample_combos = (2 ** TEAM_SIZE if settings.every_combo else 1) * settings.samples
    gear_options = 1 if save.is_clan_battle else len(settings.accessories or ("攻击",))
    if settings.chain_teams > 1:
        count = settings.chain_teams
        estimate, branches = 0, 1
        for depth in range(count):
            units = len(settings.candidate_pool) - depth * TEAM_SIZE
            available = teams if depth == 0 else math.comb(units, TEAM_SIZE)
            shortlisted = available * branches
            if settings.chain_shortlist:
                limit = max(settings.chain_shortlist, RESULT_LIMIT if depth == count - 1 else settings.beam_width)
                estimate += branches * min(available, limit, settings.chain_samples_per_unit * units)
                budget = max(limit, branches) if depth == 1 and count == 3 else branches * limit
                shortlisted = min(shortlisted, budget)
            estimate += shortlisted * sample_combos * gear_options ** TEAM_SIZE
            branches = min(settings.beam_width, shortlisted)
        return max(0, estimate - (state.get("battles") or 0)) + count

    if gear_options == 1:
        plans = teams
    else:
        locked = dict(settings.accessory_locks)
        plans = 0
        for allocation in _allocations(settings):
            ways = 1
            for units, seats in allocation:
                fixed = sum(unit in locked for unit in units)
                free = len(units) - fixed
                ways *= sum(math.comb(fixed, n) * math.comb(free, seats - n) * gear_options ** (seats - n)
                            for n in range(max(0, seats - free), min(fixed, seats) + 1))
            plans += ways
    reference = (
        sample_combos * settings.samples
        if len(save.unit_ids) == TEAM_SIZE and all(unit in settings.candidate_pool for unit in save.unit_ids)
        else 0
    )
    return max(0, (plans * sample_combos + reference) - (state.get("battles") or 0)) + 1


def search_battles(mode, settings, *, targets=0, ub_count=0):
    """根据搜索规模估算。实际场次会随候选生成、缓存和提前停止变化。"""
    if mode == modes.FRAME:
        scan = 2 * (math.ceil(settings.search.max_offset / settings.search.step)
                    + settings.search.step + settings.search.outer_probes)
        return (targets * settings.job.passes * scan + 2) * settings.job.samples
    if mode == modes.GA:
        return ((settings.generations + 1) * settings.population * settings.islands * settings.restarts
                * settings.samples + 2)
    if mode == modes.CYCLE:
        polish = settings.polish_limit * max(settings.candidates * 3, 10 * ub_count)
        sweep = math.ceil(settings.battle_time * 60 / settings.sweep_step) * 5 if settings.sweep_step else 0
        return ((settings.depth * settings.width * settings.candidates * 2 + polish + sweep + 4)
                * settings.samples + 2 * settings.review_seeds + 2 * settings.timing_radius * ub_count)
    if mode == modes.ANNEAL:
        return (settings.iterations + 1) * (settings.restarts or 4) * settings.samples + 2
    if settings.algorithm == "ga":
        size = settings.population * settings.islands
    elif settings.algorithm == "anchor_beam":
        size = settings.beam_width * settings.ub_limit * TEAM_SIZE
    else:
        size = settings.batch
    return ((settings.iterations + 1) * size + 2) * settings.samples


def batch_battles(save, settings, mode, selected):
    if mode == modes.ROSTER:
        return sum(batch_roster_team_battles(save, settings, item) for item in selected)
    defaults = modes.get(mode).from_values({"battle_time": settings.battle_time, "seed": settings.seed}, save)
    return (len(selected) * search_battles(mode, defaults, ub_count=sum(map(len, save.frames[:5])))
            + sum(not item.get("workbook") for item in selected))


def batch_roster_team_battles(save, settings, item):
    team = tuple(item["team"])
    if item.get("workbook"):
        # 读取各队的结果轴后，按存档里的角色顺序计算是否能复用参考评分。
        return roster_team_battles(save, settings, team) * 2 + 1
    settings = settings.with_changes(test_current_team=True, current_team=team, chain_teams=1)
    return roster_battles(save, settings)
