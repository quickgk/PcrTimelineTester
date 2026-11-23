"""Materialize imported execution modes before frame-based optimizer requests."""

from __future__ import annotations

from typing import Callable

from .client import DEFAULT_CALC_STATS, DEFAULT_ENDPOINT, FULL_CALC_STATS, SimulatorClient, TuneError
from .frames import base_frame, frac_of
from .savefile import SaveFile


def disable_saved_modes(save: SaveFile) -> None:
    group = save.group
    group["useAutoMode"] = False
    group["useSetMode"] = False
    group["useSemanMode"] = False
    group["useSequenceUB"] = False


def disable_client_modes(client) -> None:
    for name in ("context", "_context"):
        context = getattr(client, name, None)
        if isinstance(context, dict):
            context.update(IsAutoMode=False, IsSetMode=False, SetToggles=[])


def prepare_semantic_axis(
    save: SaveFile,
    evaluator,
    *,
    semantic_usable: bool,
    profile,
    semantic_frames: list[list[float]] | None = None,
    log: Callable[[str], None] = print,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...] | None, list[list[float]]]:
    """Resolve a semantic-search start, converting a frame axis only when needed."""
    if save.semantic and (semantic_usable or not save.has_frames):
        lanes = tuple(tuple(lane) for lane in save.semantic)
        roles = save.sequence
        if semantic_frames is not None:
            frames = [list(row) for row in semantic_frames]
        elif save.has_frames:
            frames = evaluator.lanes_to_frames(lanes, roles, profile=profile)
        else:
            frames = save.frames_copy()
    else:
        if not save.has_frames:
            raise TuneError("这条轴没有可转换的帧轴或有效语义轴。")
        if save.semantic:
            log("提示：这条轴自带的语义数据和帧轴对不上，起点改成用帧轴重新推出语义轴。")
        axis = evaluator.convert(save.frames_copy())
        lanes = tuple(tuple(lane) for lane in axis.lanes)
        roles = axis.sequence
        frames = save.frames_copy()
        save.semantic = [list(lane) for lane in lanes]
        save.sequence = roles
        save.group["SemanUBExecTimeData"] = [list(lane) for lane in lanes]
        save.group["SemanUBSequenceData"] = list(roles) if roles is not None else []
        log("帧轴已转换为语义 UB 起点。")

    save.group["useSemanMode"] = True
    save.group["useSequenceUB"] = roles is not None
    return lanes, roles, frames


def _preserve_frame_order(frames, original_frames):
    """Restore same-frame ordering tails that Stats.UBTime omits."""
    restored = []
    for row_index, row in enumerate(frames):
        original = original_frames[row_index] if row_index < len(original_frames) else []
        tails_by_frame: dict[int, list[float]] = {}
        for raw in original:
            tails_by_frame.setdefault(base_frame(raw), []).append(frac_of(raw))

        seen_by_frame: dict[int, int] = {}
        restored_row = []
        for raw in row:
            frame = base_frame(raw)
            occurrence = seen_by_frame.get(frame, 0)
            seen_by_frame[frame] = occurrence + 1
            tails = tails_by_frame.get(frame, [])
            tail = tails[occurrence] if occurrence < len(tails) else 0.0
            restored_row.append(frame + tail if frac_of(raw) == 0.0 and tail > 0.0 else raw)
        restored.append(restored_row)
    return restored


def _apply_battle_order_tails(frames, unit_ids, stats):
    """Restore observable hit order when UBTime omitted the tail."""
    team = set(unit_ids)
    hit_events = stats.get("HitTraceEvents") or []

    def event_order(events, frame_key: str, frame: int, *, unit_id: int | None = None,
                    enemy: bool = False) -> int | None:
        for index, event in enumerate(events):
            if not isinstance(event, dict):
                continue
            event_unit = event.get("UnitId")
            if event_unit is None:
                event_unit = event.get("SourceUnitId")
            if not isinstance(event_unit, int):
                continue
            if enemy == (event_unit in team):
                continue
            if unit_id is not None and event_unit != unit_id:
                continue
            event_frame = event.get(frame_key)
            if isinstance(event_frame, (int, float)) and base_frame(event_frame) == frame:
                return index
        return None

    def happened_after_enemy(row_index: int, frame: int) -> bool:
        unit_id = unit_ids[row_index]
        player_order = event_order(hit_events, "Frame", frame, unit_id=unit_id)
        enemy_order = event_order(hit_events, "Frame", frame, enemy=True)
        return player_order is not None and enemy_order is not None and player_order > enemy_order

    adjusted = []
    for row_index, row in enumerate(frames):
        adjusted.append([
            frame + 0.001
            if frac_of(frame) == 0.0 and happened_after_enemy(row_index, base_frame(frame))
            else frame
            for frame in row
        ])
    return adjusted


def materialize_saved_modes(
    save: SaveFile,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    battle_time: int = 90,
    seed: int = 666,
    timeout: float = 180.0,
    log: Callable[[str], None] = print,
    resume: bool = False,
    require_frames: bool = True,
) -> bool:
    """Replay saved modes once, then replace them with explicit UB frames."""
    if resume:
        disable_saved_modes(save)
        return False

    auto_mode = bool(save.group.get("useAutoMode", False))
    set_mode = bool(save.group.get("useSetMode", False))
    semantic_mode = bool(save.group.get("useSemanMode", False))
    materialize_semantic = semantic_mode and require_frames
    if not (auto_mode or set_mode or materialize_semantic):
        return False

    original_frames = save.frames_copy()
    context = save.request_context(battle_time=int(battle_time), battle_seed=int(seed))
    if materialize_semantic:
        if not save.semantic:
            raise TuneError("导入轴启用了语义模式，但没有有效的五行语义轴，无法转换成帧轴。")
        from .ga.evaluator import GaEvaluator
        from .ga.semantics import SemanticConversionProfile, SemanSequenceType

        log("导入轴启用了语义模式，先按原语义轴回放一次以读取实放 UB 帧。")
        with GaEvaluator(
            context=context,
            endpoint=endpoint,
            battle_time=int(battle_time),
            battle_seed=int(seed),
            profile=SemanticConversionProfile(
                sequence_type=(
                    SemanSequenceType.SEQUENCE if save.sequence else SemanSequenceType.LANES
                ),
            ),
            seeds=(int(seed),),
            batch_size=1,
            timeout=float(timeout),
            unit_ids=save.unit_ids,
            log=log,
        ) as evaluator:
            outcome, replayed_frames, response = evaluator.replay_with_details(
                tuple(tuple(lane) for lane in save.semantic),
                save.sequence,
                auto=auto_mode,
                set_mode=set_mode,
                calc_stats=FULL_CALC_STATS,
            )

        if len(replayed_frames) < len(save.unit_ids):
            raise TuneError(
                f"原语义轴回放只返回 {len(replayed_frames)} 行实放 UB，"
                f"队伍有 {len(save.unit_ids)} 人，无法安全转换为帧轴。"
            )
        player_frames = [list(row) for row in replayed_frames[:len(save.unit_ids)]]
        player_frames = _apply_battle_order_tails(
            player_frames, save.unit_ids, response.get("Stats") or {},
        )
        damage = outcome.actual_damage
        mode_label = "语义模式"
    else:
        log(
            "导入轴启用了"
            + (" AUTO" if auto_mode else "")
            + (" SET" if set_mode else "")
            + "，先按原设置回放一次以读取完整实放 UB 帧。"
        )
        with SimulatorClient(
            context=context,
            endpoint=endpoint,
            seeds=(int(seed),),
            timeout=float(timeout),
            calc_stats=DEFAULT_CALC_STATS,
            log=log,
        ) as client:
            outcome = client.evaluate_one(save.frames_copy())

        if len(outcome.ub_frames) < len(save.unit_ids):
            raise TuneError(
                f"原 AUTO/SET 回放只返回 {len(outcome.ub_frames)} 行实放 UB，"
                f"队伍有 {len(save.unit_ids)} 人，无法安全转换为帧轴。"
            )
        if outcome.unit_ids and tuple(outcome.unit_ids) != tuple(save.unit_ids):
            if len(outcome.unit_ids) != len(outcome.ub_frames):
                raise TuneError("原 AUTO/SET 回放的角色顺序与实放 UB 行数不匹配。")
            rows_by_unit = dict(zip(outcome.unit_ids, outcome.ub_frames, strict=True))
            if any(unit not in rows_by_unit for unit in save.unit_ids):
                raise TuneError("原 AUTO/SET 回放缺少队伍角色的实放 UB 帧。")
            player_frames = [list(rows_by_unit[unit]) for unit in save.unit_ids]
        else:
            player_frames = [list(row) for row in outcome.ub_frames[:len(save.unit_ids)]]
        damage = outcome.damage
        mode_label = "AUTO/SET"

    player_frames = _preserve_frame_order(player_frames, original_frames)
    extra_rows = [list(row) for row in save.frames[len(save.unit_ids):]]
    save.frames = player_frames + extra_rows
    save.group["UBExecTimeData"] = [list(row) for row in save.frames]
    save.raw["UBExecTime"] = [list(row) for row in save.frames]
    save.group["SemanUBExecTimeData"] = [[] for _ in save.unit_ids]
    save.group["SemanUBSequenceData"] = []
    save.semantic = []
    save.sequence = None
    disable_saved_modes(save)

    close_modes = [
        label for enabled, label in (
            (materialize_semantic, "语义模式"),
            (auto_mode, "AUTO"),
            (set_mode, "SET"),
        ) if enabled
    ]
    if auto_mode and set_mode and not materialize_semantic:
        close_modes = ["AUTO/SET"]
    log(
        f"{mode_label}回放完成：完整帧轴共 {sum(map(len, player_frames))} 发玩家 UB，"
        f"实战伤害 {damage:,}，之后请求关闭 {'、'.join(close_modes)}。"
    )
    return True
