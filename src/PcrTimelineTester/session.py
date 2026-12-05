"""One tuning session: the job plus the files it leaves behind.

Both front ends (the console and the Tk GUI) drive exactly this class, so a run
started from a window behaves like a run started from a terminal: same
``config.json`` / ``state.json`` / ``report.json`` / ``报告.md`` / ``调帧结果.xlsx``,
same "write the axis once at the end" rule, same exit codes.
"""

from __future__ import annotations

from .recovery import keep_failed_candidate

from pathlib import Path
import time
from dataclasses import replace
from typing import Any, Callable, Sequence

from .frames import text
from .client import TuneError
from .job import JobSettings, TuneJob
from .roster import accessory_text, lineup_names, lineup_text
from .report import (
    CONFIG, LOG, REPORT_JSON, REPORT_MD, RESULT_WORKBOOK, STATE, write_json, write_report,
)
from .savefile import SaveFile, write_tuned_save
from .search import SearchSettings

OK = 0
CANCELLED = 130
STOP_WORKBOOK = "停止时最高结果.xlsx"


def _number_text(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return str(value)


def _source_damage(save: SaveFile) -> int:
    try:
        return int(save.raw.get("totalDamage") or save.raw.get("TotalDamage") or 0)
    except (TypeError, ValueError):
        return 0


def _write_stop_workbook(
    run_dir: Path,
    save: SaveFile,
    frames: Sequence[Sequence[Any]],
    damage: int,
    rows: list[list[Any]],
    *,
    seed: int,
    sheet_name: str,
    filename: str = STOP_WORKBOOK,
    semantic: Sequence[Sequence[int]] | None = None,
    sequence: Sequence[int] | None = None,
    expected_damage: float | None = None,
    auto_mode: bool = False,
) -> Path:
    workbook = Path(run_dir) / filename
    write_tuned_save(
        workbook, save, [list(row) for row in frames], battle_seed=seed, damage=damage,
        summary=[*rows, [], ["运行状态", "已停止，保存停止前已评估的最高候选。"]],
        semantic=None if semantic is None else [list(lane) for lane in semantic],
        sequence=None if sequence is None else tuple(sequence),
        sheet_name=sheet_name, expected_damage=expected_damage, auto_mode=auto_mode,
    )
    return workbook


def _semantic_best_export(job: Any, log: Callable[[str], None]) -> dict | None:
    prepared = getattr(job, "prepared", None)
    state = getattr(job, "state", None)
    best = getattr(state, "best", None)
    if prepared is None:
        return None
    if best is not None:
        lanes = tuple(
            tuple(prefix) + tuple(lane)
            for prefix, lane in zip(prepared.prefix, best.genome, strict=True)
        )
        try:
            replay, frames = job.evaluator.replay(lanes, prepared.roles)
        except Exception as exc:  # noqa: BLE001 - keep the stop path usable if replay fails
            log(f"停止结果重放失败：{exc}，将保存原始轴。")
            return None
    else:
        replay = getattr(job, "baseline", None)
        if replay is None or not prepared.frames:
            return None
        lanes = prepared.seed_lanes
        frames = prepared.frames
    return {
        "lanes": [list(lane) for lane in lanes],
        "sequence": list(prepared.roles) if prepared.roles is not None else None,
        "frames": [list(row) for row in frames],
        "damage": round(replay.mean_damage),
        "actual_damage": replay.actual_damage,
        "expected_damage": replay.expected_damage,
        "frames_count": int(replay.frames),
        "result": int(replay.result),
        "ub_counts": list(replay.ub_counts),
    }


def workbook_summary(summary: dict, job: TuneJob) -> list[list[Any]]:
    """Human readable sheet that ships next to the tuned axis."""
    baseline = summary.get("baseline") or {}
    final = summary.get("final") or {}
    rows: list[list[Any]] = [
        ["PCR 调帧结果", summary.get("excel")],
        ["接口", f"{summary.get('endpoint')}（{summary.get('battle_time')} 秒 / 种子 {summary.get('seed')}）"],
        ["搜索参数", summary.get("search_text")],
        ["循环轮数", summary.get("passes") or 1],
        ["基线期望伤害", _number_text(baseline.get("metric"))],
        ["调帧后期望伤害", _number_text(final.get("metric"))],
        ["实战伤害（基线 → 最终）", f"{_number_text(baseline.get('damage'))} → {_number_text(final.get('damage'))}"],
        ["写回 / 跳过 / 失败", f"{job.written} / {job.skipped} / {job.failed}"],
        [],
        ["项", "轮", "原帧 → 新帧", "期望伤害（基线 → 本项最优）"],
    ]
    for item in job.accepted:
        rows.append([
            item.label,
            item.pass_no,
            f"{text(item.old_raw)} → {text(item.new_raw)}",
            f"{item.old_metric:,.0f} → {item.new_metric:,.0f}",
        ])
    rows.append([])
    rows.append(["生成时间", time.strftime("%Y-%m-%d %H:%M:%S")])
    rows.append(["说明", "本文件由 PcrTimelineTester 生成；导入 PCRCalculator 即可使用（saveSheet 为隐藏数据页）。"])
    return rows


class TuneSession:
    """Create the job, run it, and write the run folder."""

    def __init__(
        self,
        save: SaveFile,
        settings: JobSettings,
        search: SearchSettings,
        run_dir: Path,
        *,
        log: Callable[[str], None] = print,
        resume_state: dict | None = None,
        client: Any = None,
    ) -> None:
        self.save = save
        self.settings = settings
        self.search = search
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.summary: dict = {}
        self.workbook: Path | None = None
        write_json(self.run_dir / CONFIG, {
            "excel": str(save.path),
            "settings": settings.to_dict(),
            "search": search.to_dict(),
            "header": save.header,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.job = TuneJob(
            save, settings, search, log=log, client=client,
        )
        if resume_state:
            self.job.apply_state(resume_state)
            log(f"续跑：已完成 {len(self.job.done)} 项，已有写回 {self.job.written} 项")

    # ---------------------------------------------------------------- control

    def cancel(self) -> None:
        self.job.cancel()

    @property
    def cancelled_requested(self) -> bool:
        return self.job.cancelled_requested

    @property
    def log_path(self) -> Path:
        return self.run_dir / LOG

    @property
    def report_path(self) -> Path:
        return self.run_dir / REPORT_MD

    # --------------------------------------------------------------------- run

    @keep_failed_candidate
    def run(self) -> int:
        """Blocking: returns ``OK`` or ``CANCELLED``; nothing is raised for cancels."""
        summary = self.job.run()
        summary["run_dir"] = str(self.run_dir)
        self.summary = summary
        write_json(self.run_dir / STATE, self.job.state())
        if self.job.cancelled:
            metric = float(self.job.current_metric or self.job.last_best_metric or 0.0)
            damage = round(metric)
            summary["final"] = {"damage": damage, "metric": metric}
            workbook = _write_stop_workbook(
                self.run_dir, self.save, self.job.frames, damage,
                workbook_summary(summary, self.job), seed=self.settings.seed,
                sheet_name="停止结果", expected_damage=metric,
            )
            summary["result_workbook"] = str(workbook)
            self.workbook = workbook
            write_json(self.run_dir / REPORT_JSON, summary)
            write_report(self.run_dir / REPORT_MD, summary, self.job.items)
            self.log(f"已停止，当前最高结果已保存：{workbook}")
            self.log(f"续跑：PcrTimelineTester resume \"{self.run_dir}\"")
            return CANCELLED
        damage = int((summary.get("final") or {}).get("damage") or 0)
        workbook = self.run_dir / RESULT_WORKBOOK
        write_tuned_save(
            workbook, self.save, self.job.frames,
            battle_seed=self.settings.seed, damage=damage, summary=workbook_summary(summary, self.job),
        )
        summary["result_workbook"] = str(workbook)
        self.workbook = workbook
        write_json(self.run_dir / REPORT_JSON, summary)
        write_report(self.run_dir / REPORT_MD, summary, self.job.items)
        self.log(f"结果轴 {workbook}")
        self.log(f"报告 {self.run_dir / REPORT_MD}")
        self.log(f"日志 {self.run_dir / LOG}")
        return OK

    def close(self) -> None:
        self.job.close()

    def __enter__(self) -> "TuneSession":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def ga_workbook_summary(summary: dict) -> list[list[Any]]:
    """Human readable sheet that ships next to the optimized semantic axis."""
    profile = summary.get("semantic") or {}
    rows: list[list[Any]] = [
        ["PCR 语义 UB 优化结果", summary.get("excel")],
        ["优化模式", "语义 GA"],
        ["接口", f"{summary.get('endpoint')}（{summary.get('battle_time')} 秒 / 种子 {summary.get('seed')}）"],
        ["转换口径", f"UB类型 {profile.get('ub_type')} / 技能类型 {profile.get('skill_type')} / 序列类型 {profile.get('sequence_type')}"],
        ["种群 / 代数", f"{summary.get('population')} 个体 × {summary.get('generations')} 代（岛屿 {summary.get('islands')}）"],
        ["基线期望伤害", _number_text(summary.get("baseline"))],
        ["最优期望伤害", _number_text(summary.get("final"))],
        ["模拟场次", f"{summary.get('simulations'):,} 场（重复 {summary.get('exact_duplicates', 0) + summary.get('behavior_duplicates', 0)} 次）"],
        ["最优来自", f"第 {summary.get('best_generation')} 代"],
        [],
        ["角色", "UB 序列"],
    ]
    for index, lane in enumerate((summary.get("export") or {}).get("lanes") or []):
        rows.append([f"角色{index + 1}", "、".join(str(gene) for gene in lane)])
    rows.append([])
    rows.append(["生成时间", time.strftime("%Y-%m-%d %H:%M:%S")])
    rows.append(["说明", "本文件由 PcrTimelineTester 生成；导入 PCRCalculator 即可使用（saveSheet 为隐藏数据页，已开启语义 UB）。"])
    return rows


class GaSession:
    """语义 GA 模式的会话：同一套运行目录与产物，结果轴叫「优化结果.xlsx」。"""

    workbook_name = "优化结果.xlsx"

    def __init__(
        self,
        save: SaveFile,
        settings: "GaSettings",
        run_dir: Path,
        *,
        log: Callable[[str], None] = print,
        resume_state: dict | None = None,
        evaluator: Any = None,
    ) -> None:
        from .ga.job import GaJob  # 延迟导入：帧模式不应该为 GA 付导入成本

        self.save = save
        self.settings = settings
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.summary: dict = {}
        self.workbook: Path | None = None
        write_json(self.run_dir / CONFIG, {
            "excel": str(save.path),
            "mode": "ga",
            "settings": settings.to_dict(),
            "header": save.header,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.job = GaJob(save, settings, log=log, evaluator=evaluator)
        if resume_state:
            self.job.apply_state(resume_state)

    # ---------------------------------------------------------------- control

    def cancel(self) -> None:
        self.job.cancel_run()

    @property
    def cancelled_requested(self) -> bool:
        return self.job.cancelled_requested

    @property
    def log_path(self) -> Path:
        return self.run_dir / LOG

    @property
    def report_path(self) -> Path:
        return self.run_dir / REPORT_MD

    # --------------------------------------------------------------------- run

    @keep_failed_candidate
    def run(self) -> int:
        from .ga.job import GaCancelled
        from .report import write_ga_report

        started = time.perf_counter()
        try:
            summary = self.job.run()
        except GaCancelled:
            summary = self.job.summary(time.perf_counter() - started)
            self.log("已停止：没有导出任何结果轴（原存档保持原样）。")
        summary["run_dir"] = str(self.run_dir)
        self.summary = summary
        write_json(self.run_dir / STATE, self.job.state_dict())
        cancelled = bool(summary.get("cancelled"))
        write_json(self.run_dir / REPORT_JSON, summary)
        write_ga_report(self.run_dir / REPORT_MD, summary)
        if cancelled:
            export = _semantic_best_export(self.job, self.log)
            summary["export"] = export
            if export:
                summary["final"] = export["damage"]
                frames = export["frames"]
                damage = export["damage"]
                semantic = export["lanes"]
                sequence = export["sequence"]
            else:
                frames = self.save.frames
                damage = _source_damage(self.save)
                semantic = sequence = None
            workbook = _write_stop_workbook(
                self.run_dir, self.save, frames, damage,
                ga_workbook_summary({**summary, **self._spread()}),
                seed=self.settings.seed, sheet_name="停止结果",
                semantic=semantic, sequence=sequence,
            )
            summary["result_workbook"] = str(workbook)
            self.workbook = workbook
            write_json(self.run_dir / REPORT_JSON, summary)
            write_ga_report(self.run_dir / REPORT_MD, summary)
            self.log(f"已停止，当前最高结果已保存：{workbook}")
            self.log(f"续跑：PcrTimelineTester resume \"{self.run_dir}\"")
            return CANCELLED
        export = summary.get("export") or {}
        workbook = self.run_dir / self.workbook_name
        write_tuned_save(
            workbook, self.save, export.get("frames") or [],
            battle_seed=self.settings.seed,
            damage=int(summary.get("final") or 0),
            summary=ga_workbook_summary({**summary, **self._spread()}),
            sheet_name="优化结果",
            semantic=export.get("lanes"),
            sequence=export.get("sequence"),
        )
        summary["result_workbook"] = str(workbook)
        self.workbook = workbook
        write_json(self.run_dir / REPORT_JSON, summary)
        write_ga_report(self.run_dir / REPORT_MD, summary)
        self.log(f"结果轴 {workbook}")
        self.log(f"报告 {self.run_dir / REPORT_MD}")
        self.log(f"日志 {self.run_dir / LOG}")
        return OK

    def _spread(self) -> dict:
        """把 GAConfig 的字段摊平进 summary，方便写表格。"""
        config = self.settings.ga_config()
        data = config.to_dict()
        data.pop("seed", None)
        return data

    def close(self) -> None:
        self.job.close()

    def __enter__(self) -> "GaSession":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def anneal_workbook_summary(summary: dict) -> list[list[Any]]:
    """退火模式的结果表：和 GA 一样带语义序列，另加温度与接受率。"""
    profile = summary.get("profile") or {}
    export = summary.get("export") or {}
    anneal = summary.get("anneal") or {}
    accepted = int(summary.get("accepted") or 0)
    rejected = int(summary.get("rejected") or 0)
    rows: list[list[Any]] = [
        ["PCR 语义 UB 退火结果", summary.get("excel")],
        ["优化模式", "退火（模拟退火）"],
        ["接口", f"{summary.get('endpoint')}（{summary.get('battle_time')} 秒 / 种子 {summary.get('seed')}）"],
        ["转换口径", f"UB类型 {profile.get('ub_type')} / 技能类型 {profile.get('skill_type')} / 序列类型 {profile.get('sequence_type')}"],
        ["温度", f"{anneal.get('initial_temperature')} → {anneal.get('final_temperature')}（几何降温）"],
        ["迭代 / 重启", f"{summary.get('iterations')} / {summary.get('total_iterations')} 次 × {summary.get('restarts')} 轮"],
        ["接受 / 拒绝", f"{accepted:,} / {rejected:,}"],
        ["基线评分伤害均值", _number_text(summary.get("baseline"))],
        ["最终评分伤害均值", _number_text(summary.get("final"))],
        ["存档种子实伤", _number_text(export.get("actual_damage"))],
        ["存档种子期望伤害", _number_text(export.get("expected_damage"))],
        ["模拟场次", f"{summary.get('simulations'):,} 场"],
        ["最优来自", f"第 {summary.get('best_iteration')} 次迭代"],
        [],
        ["角色", "UB 序列"],
    ]
    for index, lane in enumerate((summary.get("export") or {}).get("lanes") or []):
        rows.append([f"角色{index + 1}", "、".join(str(gene) for gene in lane)])
    rows.append([])
    rows.append(["生成时间", time.strftime("%Y-%m-%d %H:%M:%S")])
    rows.append(["说明", "本文件由 PcrTimelineTester 生成；导入 PCRCalculator 即可使用（saveSheet 为隐藏数据页，已开启语义 UB）。"])
    return rows


class AnnealSession:
    """退火模式的会话：产物与 GA 一致，结果轴叫「退火结果.xlsx」。"""

    workbook_name = "退火结果.xlsx"

    def __init__(
        self,
        save: SaveFile,
        settings: "AnnealSettings",
        run_dir: Path,
        *,
        log: Callable[[str], None] = print,
        resume_state: dict | None = None,
        evaluator: Any = None,
    ) -> None:
        from .anneal import AnnealJob

        self.save = save
        self.settings = settings
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.summary: dict = {}
        self.workbook: Path | None = None
        write_json(self.run_dir / CONFIG, {
            "excel": str(save.path),
            "mode": "anneal",
            "settings": settings.to_dict(),
            "header": save.header,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.job = AnnealJob(save, settings, log=log, evaluator=evaluator)
        if resume_state:
            self.job.apply_state(resume_state)

    # ---------------------------------------------------------------- control

    def cancel(self) -> None:
        self.job.cancel_run()

    @property
    def cancelled_requested(self) -> bool:
        return self.job.cancelled_requested

    @property
    def log_path(self) -> Path:
        return self.run_dir / LOG

    @property
    def report_path(self) -> Path:
        return self.run_dir / REPORT_MD

    # --------------------------------------------------------------------- run

    @keep_failed_candidate
    def run(self) -> int:
        from .anneal import AnnealCancelled
        from .report import write_anneal_report

        started = time.perf_counter()
        try:
            summary = self.job.run()
        except AnnealCancelled:
            summary = self.job.summary(time.perf_counter() - started)
            self.log("已停止，正在保存候选轴。")
        summary["run_dir"] = str(self.run_dir)
        self.summary = summary
        write_json(self.run_dir / STATE, self.job.state_dict())
        cancelled = bool(summary.get("cancelled"))
        write_json(self.run_dir / REPORT_JSON, summary)
        write_anneal_report(self.run_dir / REPORT_MD, summary)
        if cancelled:
            export = _semantic_best_export(self.job, self.log)
            summary["export"] = export
            if export:
                summary["final"] = export["damage"]
                frames = export["frames"]
                damage = export["actual_damage"]
                expected = export["expected_damage"]
                semantic = export["lanes"]
                sequence = export["sequence"]
            else:
                frames = self.save.frames
                damage = _source_damage(self.save)
                expected = (self.save.raw.get("exceptDamage") or 0) * 10000
                semantic = sequence = None
            workbook = _write_stop_workbook(
                self.run_dir, self.save, frames, damage,
                anneal_workbook_summary(summary), seed=self.settings.seed,
                sheet_name="停止结果", semantic=semantic, sequence=sequence, expected_damage=expected,
            )
            summary["result_workbook"] = str(workbook)
            self.workbook = workbook
            write_json(self.run_dir / REPORT_JSON, summary)
            write_anneal_report(self.run_dir / REPORT_MD, summary)
            self.log(f"已停止，当前最高结果已保存：{workbook}")
            self.log(f"续跑：PcrTimelineTester resume \"{self.run_dir}\"")
            return CANCELLED
        export = summary.get("export") or {}
        workbook = self.run_dir / self.workbook_name
        write_tuned_save(
            workbook, self.save, export.get("frames") or [],
            battle_seed=self.settings.seed,
            damage=export["actual_damage"], expected_damage=export["expected_damage"],
            summary=anneal_workbook_summary(summary),
            sheet_name="退火结果",
            semantic=export.get("lanes"),
            sequence=export.get("sequence"),
        )
        summary["result_workbook"] = str(workbook)
        self.workbook = workbook
        write_json(self.run_dir / REPORT_JSON, summary)
        write_anneal_report(self.run_dir / REPORT_MD, summary)
        self.log(f"结果轴 {workbook}")
        self.log(f"报告 {self.run_dir / REPORT_MD}")
        self.log(f"日志 {self.run_dir / LOG}")
        return OK

    def close(self) -> None:
        self.job.close()

    def __enter__(self) -> "AnnealSession":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


# --------------------------------------------------------------------------- 阵容搜索
def roster_workbook_summary(summary: dict, *, names: dict[int, str] | None = None) -> list[list[Any]]:
    """阵容搜索的结果表：最优阵容一行，带角色名与每人的 AUTO/SET。"""
    names = names or {}
    policy = summary.get("gear_policy")
    clan_locks = policy.get("clan_ex_locks", {}) if isinstance(policy, dict) else {}
    export = summary.get("export") or {}
    combos = int(summary.get("combos") or 1)
    groups = summary.get("groups") or []
    rows: list[list[Any]] = [
        ["PCR 阵容搜索结果", summary.get("excel")],
        ["优化模式", "阵容搜索（把所有队伍组合排完）"],
        ["接口", f"{summary.get('endpoint')}（{summary.get('battle_time')} 秒 / 种子 {summary.get('seed')}）"],
        ["候选角色", f"{len(summary.get('pool') or [])} 个，队伍固定 5 人"],
        ["分组", "；".join(str(group.get("label") or group.get("name")) for group in groups) or "没有分组"],
        ["队伍 / 操作", f"{int(summary.get('teams_total') or 0):,} 支，每套配装 {combos} 种 AUTO/SET"],
        ["属性", "满级满 Rank" if summary.get("to_max_attr") else "沿用轴里的练度"],
        ["参考伤害", _number_text((summary.get("reference") or {}).get("damage"))],
        ["最优期望伤害", _number_text(summary.get("final"))],
        ["模拟场次", f"{int(summary.get('battles') or 0):,} 场"],
        [],
        ["队伍", "角色", "操作", "伤害", "EX 装备"],
    ]
    team = export.get("team") or []
    toggles = export.get("toggles") or []
    if team:
        rows.append(
            [
                "最优阵容（按站位）",
                lineup_names(team, names),
                lineup_text(team, toggles, names), summary.get("final"),
                accessory_text(team, export.get("accessories"), names, clan_ex_locks=clan_locks),
            ]
        )
    rows.append([])
    rows.append(["生成时间", time.strftime("%Y-%m-%d %H:%M:%S")])
    teams = summary.get("teams") or []
    if teams:
        rows.append([])
        rows.append([f"前 {len(teams)} 支队伍", "", ""])
        for rank, item in enumerate(teams, start=1):
            members = item.get("team") or []
            flags = item.get("toggles") or []
            rows.append(
                [
                    f"第 {rank} 名",
                    lineup_names(members, names),
                    lineup_text(members, flags, names), int(item.get("damage") or 0),
                    accessory_text(members, item.get("accessories"), names, clan_ex_locks=clan_locks),
                ]
            )
    rows.append(["说明", "本文件由 PcrTimelineTester 生成；导入 PCRCalculator 即可使用（savePage 为隐藏数据页，角色已换成最优阵容）。"])
    return rows


class RosterSession:
    """阵容搜索的会话：结果轴叫「阵容结果.xlsx」，角色表换成最优阵容。"""

    workbook_name = "阵容结果.xlsx"

    def __init__(
        self,
        save: SaveFile,
        settings: "RosterSettings",
        run_dir: Path,
        *,
        log: Callable[[str], None] = print,
        resume_state: dict | None = None,
        evaluator: Any = None,
        names: dict[int, str] | None = None,
    ) -> None:
        from .roster import RosterJob

        self.save = save
        self.settings = settings
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.summary: dict = {}
        self.workbook: Path | None = None
        self.names = {**(names or {}), **save.names}
        write_json(self.run_dir / CONFIG, {
            "excel": str(save.path),
            "mode": "roster",
            "settings": settings.to_dict(),
            "header": save.header,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.job = RosterJob(save, settings, log=log, evaluator=evaluator)
        self.job.names = dict(self.names)
        if resume_state:
            self.job.apply_state(resume_state)

    # ---------------------------------------------------------------- control

    def cancel(self) -> None:
        self.job.cancel_run()

    @property
    def cancelled_requested(self) -> bool:
        return self.job.cancelled_requested

    @property
    def log_path(self) -> Path:
        return self.run_dir / LOG

    @property
    def report_path(self) -> Path:
        return self.run_dir / REPORT_MD

    # --------------------------------------------------------------------- run

    @keep_failed_candidate
    def run(self) -> int:
        from .report import write_roster_report
        from .roster import NORMAL_EX

        started = time.perf_counter()
        summary = self.job.run()
        summary["run_dir"] = str(self.run_dir)
        self.summary = summary
        write_json(self.run_dir / STATE, self.job.state_dict())
        cancelled = bool(summary.get("cancelled"))
        write_json(self.run_dir / REPORT_JSON, summary)
        write_roster_report(self.run_dir / REPORT_MD, summary, names=self.names)
        chain = (summary.get("export") or {}).get("teams") or summary.get("best_chain") or []
        if chain:
            self._write_chain_workbooks(summary, chain, stopped=cancelled)
            write_json(self.run_dir / REPORT_JSON, summary)
            write_roster_report(self.run_dir / REPORT_MD, summary, names=self.names)
            return CANCELLED if cancelled else OK
        if cancelled:
            export = summary.get("export") or {}
            team = tuple(int(unit) for unit in (export.get("team") or self.job.best_team or ()))
            score = self.job.best_score
            if team and score is not None:
                export = {
                    "team": list(team),
                    "toggles": list(score.toggles),
                    "accessories": list(score.accessories),
                    "damage": int(score.damage),
                    "frames": int(score.frames),
                    "result": int(score.result),
                }
                summary["export"] = export
                summary["final"] = int(score.damage)
                tuned = self.job.evaluator.result_save(team, score.toggles, score.accessories)
                tuned = replace(tuned, names={**tuned.names, **self.names})
                rows = roster_workbook_summary(summary, names=self.names)
                rows.append(["EX 配装", "会战 EX" if self.save.is_clan_battle else NORMAL_EX,
                             "帧轴记录首个种子下该配装和操作的实放 UB。"])
                frames = tuned.frames
                source = tuned
                damage = _source_damage(tuned)
            else:
                source = self.save
                frames = self.save.frames
                damage = _source_damage(self.save)
                rows = roster_workbook_summary(summary, names=self.names)
            workbook = _write_stop_workbook(
                self.run_dir, source, frames, damage, rows, seed=self.settings.seed,
                sheet_name="停止结果",
            )
            summary["result_workbook"] = str(workbook)
            self.workbook = workbook
            write_json(self.run_dir / REPORT_JSON, summary)
            write_roster_report(self.run_dir / REPORT_MD, summary, names=self.names)
            self.log(f"已停止，当前最高结果已保存：{workbook}")
            self.log(f"续跑：PcrTimelineTester resume \"{self.run_dir}\"")
            return CANCELLED
        export = summary.get("export") or {}
        team = tuple(int(unit) for unit in (export.get("team") or self.job.best_team or ()))
        rows = roster_workbook_summary(summary, names=self.names)
        tuned = self.job.evaluator.result_save(team, export["toggles"], export.get("accessories", ()))
        tuned = replace(tuned, names={**tuned.names, **self.names})
        rows.append(["EX 配装", "会战 EX" if self.save.is_clan_battle else NORMAL_EX,
                     "帧轴记录首个种子下该配装和操作的实放 UB。"])
        workbook = self.run_dir / self.workbook_name
        write_tuned_save(
            workbook, tuned, tuned.frames,
            battle_seed=self.settings.seed,
            damage=_source_damage(tuned),
            expected_damage=int(tuned.raw.get("exceptDamage") or 0) * 10000,
            summary=rows,
            sheet_name="阵容结果",
        )
        summary["result_workbook"] = str(workbook)
        self.workbook = workbook
        if self.settings.save_web and self.settings.chain_teams == 1:
            from .roster_web import write_roster_web

            try:
                web_path = self.run_dir / "阵容结果.html"
                if write_roster_web(web_path, self.save, summary["teams"], self.names, log=self.log):
                    summary["result_web"] = str(web_path)
                    self.log(f"阵容网页 {web_path}")
            except (OSError, ValueError) as exc:
                self.log(f"阵容网页保存失败：{exc}")
        write_json(self.run_dir / REPORT_JSON, summary)
        write_roster_report(self.run_dir / REPORT_MD, summary, names=self.names)
        self.log(f"结果轴 {workbook}")
        self.log(f"报告 {self.run_dir / REPORT_MD}")
        self.log(f"日志 {self.run_dir / LOG}")
        return OK

    def _write_chain_workbooks(self, summary: dict, chain: list[dict], *, stopped: bool) -> None:
        from .roster import NORMAL_EX

        workbooks = []
        for index, team_data in enumerate(chain, start=1):
            team = tuple(int(unit) for unit in team_data["team"])
            toggles = tuple(bool(flag) for flag in team_data.get("toggles") or ())
            accessories = tuple(team_data.get("accessories") or ())
            initial_hps = team_data.get("initial_hp_by_seed") or []
            if not initial_hps:
                raise TuneError("连战结果缺少 HP 快照，无法生成可复现的结果轴")
            team_seeds = self.settings.seeds()
            seed_index = next(
                (position for position, hp in enumerate(initial_hps)
                 if any(int(value) > 0 for value in hp.values())), 0
            )
            battle_seed = team_seeds[min(seed_index, len(team_seeds) - 1)]
            tuned = self.job.evaluator.result_save(
                team, toggles, accessories, seed=battle_seed,
                boss_hps=initial_hps[seed_index] if index > 1 else None,
            )
            tuned = replace(tuned, names={**tuned.names, **self.names})
            enemy_hps = initial_hps[seed_index]
            final_hps = (team_data.get("final_hp_by_seed") or [{}])[seed_index]
            if index > 1:
                tuned.group["bossHpByEnemyId"] = {str(enemy_id): int(hp) for enemy_id, hp in enemy_hps.items()}
            rows = roster_workbook_summary(summary, names=self.names)
            rows.extend((
                [f"连战第 {index} 队", f"{int(team_data.get('damage') or 0):,}"],
                ["敌方总剩余 HP", f"{sum(map(int, enemy_hps.values())):,} → "
                                  f"{sum(map(int, final_hps.values())):,}"],
                ["各敌人 HP（ID：起始 → 剩余）", "；".join(
                    f"{enemy_id}：{int(hp):,} → {int(final_hps.get(enemy_id, 0)):,}"
                    for enemy_id, hp in enemy_hps.items()
                )],
                ["队伍操作", "、".join("O" if flag else "X" for flag in toggles)],
                ["EX 配装", "会战 EX" if self.save.is_clan_battle else NORMAL_EX],
            ))
            if index > 1:
                rows.append(["导入要求", "需使用支持 bossHpByEnemyId 的 PCRCalculator 才能还原逐敌人起始 HP。"])
            if stopped:
                workbook = _write_stop_workbook(
                    self.run_dir, tuned, tuned.frames, int(team_data.get("damage") or 0), rows,
                    seed=battle_seed, sheet_name=f"停止结果{index}",
                    filename=f"停止时最高结果-第{index}队.xlsx",
                )
            else:
                workbook = self.run_dir / (
                    self.workbook_name if index == 1 else f"阵容结果-第{index}队.xlsx"
                )
                write_tuned_save(
                    workbook, tuned, tuned.frames, battle_seed=battle_seed,
                    damage=int(team_data.get("damage") or 0), summary=rows,
                    sheet_name=f"第{index}队结果",
                )
            workbooks.append(str(workbook))
        summary["result_workbooks"] = workbooks
        summary["result_workbook"] = workbooks[0] if workbooks else None
        self.workbook = Path(workbooks[0]) if workbooks else None
        for workbook in workbooks:
            self.log(f"连战队伍结果轴 {workbook}")


    # ------------------------------------------------------------------ 收尾
    def close(self) -> None:
        self.job.close()


# --------------------------------------------------------------------------- 低押
def zero_workbook_summary(summary: dict, *, names: dict[int, str] | None = None) -> list[list[Any]]:
    """低押结果表：最优逐刀操作、押数和刷新记录。"""
    from .zero import zero_search_scale

    names = names or {}
    best = summary.get("best") or {}
    units = [int(unit) for unit in (summary.get("units") or [])]
    rows: list[list[Any]] = [
        ["PCR 低押结果", summary.get("excel")],
        ["优化模式", "低押（程序展开完整 UB 帧，PCRCalculator AUTO/SET 均关闭）"],
        ["最高押数", int(summary.get("max_presses") or 0)],
        ["实际押数", int(best.get("presses") or 0)],
        [
            "接口",
            f"{summary.get('endpoint')}（{summary.get('battle_time')} 秒 / 种子 {summary.get('seed')}）",
        ],
        ["站位", lineup_names(tuple(units), names) if units else ""],
        [
            "搜索规模",
            f"{zero_search_scale(summary)}，"
            f"{max(1, int(summary.get('samples') or 1))} 个种子；实际模拟 "
            f"{int(summary.get('battles') or 0):,} 场",
        ],
        ["最多几刀", f"每个角色最多排 {int(summary.get('ub_limit') or 0)} 刀（实际刀数跟着回包的 TP 满帧走）"],
        [
            "基线",
            "全立即释放 {} ／ 全等待收招 {}".format(
                _number_text((summary.get("baseline") or {}).get("set_damage")),
                _number_text((summary.get("baseline") or {}).get("auto_damage")),
            ),
        ],
        [
            "TP 满帧",
            "、".join(
                "{} {}".format(index + 1, len(row))
                for index, row in enumerate(summary.get("opportunities") or ())
            ) or "",
        ],
        ["属性", "沿用轴里的练度"],
        ["最优期望伤害", _number_text(best.get("damage"))],
        ["存档种子实伤", _number_text(best.get("actual_damage"))],
        ["首种子期望伤害", _number_text(best.get("expected_damage"))],
        ["首种子实放 UB", best.get("ub_count")],
        ["战斗帧 / 结果", f"{int(best.get('frames') or 0)} / {_result_text(best.get('result'))}"],
        [],
        ["站位", "角色", "逐刀设定（O=立即释放、X=等待收招）"],
    ]
    plan = best.get("plan") or []
    for index, unit in enumerate(units if not best.get("steps") else ()):
        flags = plan[index] if index < len(plan) else []
        body = "".join("O" if flag else "X" for flag in flags) or "X"
        tail = "O" if flags and flags[-1] else "X"
        rows.append([f"{index + 1}", names.get(unit, str(unit)), f"{body}（之后一律 {tail}）"])
    rows.append([])
    if best.get("steps"):
        rows.append(["按时间执行的 UB 操作"])
        rows.extend([[step] for step in best["steps"]])
    step = "代数" if summary.get("algorithm") == "ga" else "轮次"
    rows.append(["刷新记录", step, "逐刀设定", "期望伤害"])
    for item in summary.get("history") or ():
        rows.append(
            [
                "",
                int(item.get("round") or 0),
                item.get("text") or "",
                _number_text(item.get("damage")),
            ]
        )
    rows.append([])
    rows.append(
        [
            "说明",
            "锚点轴按上表操作时机逐刀展开为显式 UB 帧。",
        ]
    )
    rows.append(["生成时间", time.strftime("%Y-%m-%d %H:%M:%S")])
    return rows


def _lineup_or_blank(units: Sequence[int], flags: Sequence[bool], names: dict[int, str] | None) -> str:
    if not units or not flags:
        return ""
    return lineup_text(units, flags, names or {})


def _result_text(value: Any) -> str:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return ""
    return {0: "胜利", 1: "失败", 2: "超时", 3: "撤退"}.get(result, str(result))


class ZeroSession:
    """导出已评分的帧轴及其 AUTO 设置和操作清单。"""

    workbook_name = "低押结果.xlsx"
    reduced_workbook_name = "低押参照结果.xlsx"

    def __init__(
        self,
        save: SaveFile,
        settings: "ZeroSettings",
        run_dir: Path,
        *,
        log: Callable[[str], None] = print,
        resume_state: dict | None = None,
        evaluator: Any = None,
        names: dict[int, str] | None = None,
    ) -> None:
        from .zero import ZeroJob

        self.save = save
        self.settings = settings
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.summary: dict = {}
        self.workbook: Path | None = None
        self.names = dict(names or getattr(save, "names", None) or {})
        write_json(self.run_dir / CONFIG, {
            "excel": str(save.path),
            "mode": "zero",
            "settings": settings.to_dict(),
            "header": save.header,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.job = ZeroJob(save, settings, log=log, evaluator=evaluator)
        self.job.names = dict(self.names)
        if resume_state:
            self.job.apply_state(resume_state)

    # ---------------------------------------------------------------- control
    def cancel(self) -> None:
        self.job.cancel_run()

    @property
    def cancelled_requested(self) -> bool:
        return self.job.cancelled_requested

    @property
    def log_path(self) -> Path:
        return self.run_dir / LOG

    @property
    def report_path(self) -> Path:
        return self.run_dir / REPORT_MD

    # --------------------------------------------------------------------- run
    @keep_failed_candidate
    def run(self) -> int:
        from .report import write_zero_report

        started = time.perf_counter()
        summary = self.job.run()
        summary["elapsed"] = round(time.perf_counter() - started, 1)
        summary["run_dir"] = str(self.run_dir)
        self.summary = summary
        write_json(self.run_dir / STATE, self.job.state_dict())
        cancelled = bool(summary.get("cancelled"))
        write_json(self.run_dir / REPORT_JSON, summary)
        write_zero_report(self.run_dir / REPORT_MD, summary, names=self.names)
        if cancelled:
            export = summary.get("export")
            if export is None and self.job.best is not None:
                from .zero import build_lanes

                best = self.job.best
                lanes = best.actual or best.lanes or build_lanes(best.plan, best.opportunities or self.job.opportunities)
                export = {
                    "plan": [list(row) for row in best.plan],
                    "damage": int(best.damage),
                    "actual_damage": best.first_damage,
                    "first_expected": best.first_expected,
                    "steps": list(best.steps),
                    "frames": int(best.frames),
                    "result": int(best.result),
                    "lanes": [list(lane) for lane in lanes],
                }
                summary["export"] = export
                summary["best"]["damage"] = int(best.damage)
                summary["best"]["actual_damage"] = best.first_damage
                summary["best"]["expected_damage"] = best.first_expected
            if export:
                by_unit = dict(zip(self.job.units, export["lanes"][:5], strict=True))
                frames = [by_unit[unit] for unit in self.save.unit_ids] + export["lanes"][5:]
                damage = export.get("actual_damage")
                if damage is None:
                    damage = int(export["damage"])
                expected_damage = export.get("first_expected", export["damage"])
                auto_mode = False
            else:
                frames = self.save.frames
                damage = _source_damage(self.save)
                expected_damage = None
                auto_mode = False
            workbook = _write_stop_workbook(
                self.run_dir, self.save, frames, damage,
                zero_workbook_summary(summary, names=self.names),
                seed=self.settings.seed, sheet_name="停止结果",
                expected_damage=expected_damage, auto_mode=auto_mode,
            )
            summary["result_workbook"] = str(workbook)
            self.workbook = workbook
            write_json(self.run_dir / REPORT_JSON, summary)
            write_zero_report(self.run_dir / REPORT_MD, summary, names=self.names)
            self.log(f"已停止，当前最高结果已保存：{workbook}")
            self.log(f"续跑：PcrTimelineTester resume \"{self.run_dir}\"")
            return CANCELLED
        workbook = self.run_dir / self.workbook_name
        export = summary["export"]
        by_unit = dict(zip(self.job.units, export["lanes"][:5], strict=True))
        export_frames = [by_unit[u] for u in self.save.unit_ids] + export["lanes"][5:]
        from .recovery import verifying

        best = self.job.best
        auto_mode = False
        with verifying(export_frames, best.damage, auto_mode=auto_mode,
                       damage=best.first_damage or 0, expected_damage=best.first_expected,
                       notes=[["操作", step] for step in export["steps"]]):
            tuned, replay = self.job.evaluator.replay_for_export(
                export["lanes"], auto_mode=auto_mode,
            )
            if (replay.frames != best.frames or replay.result != best.result
                    or (best.actual and replay.actual != best.actual)
                    or (best.first_damage is not None and replay.first_damage != best.first_damage)
                    or (best.first_expected is not None and replay.first_expected != best.first_expected)
                    or (self.settings.samples == 1 and abs(replay.damage - best.damage) >= 0.5)):
                raise ValueError("首种子回放的伤害、战斗结果或实放 UB 与获胜候选不一致。")
        export["actual_damage"] = replay.first_damage
        export["first_expected"] = replay.first_expected
        summary["best"]["actual_damage"] = replay.first_damage
        summary["best"]["expected_damage"] = replay.first_expected
        write_tuned_save(
            workbook, tuned, export_frames,
            battle_seed=self.settings.seed,
            damage=int(replay.first_damage),
            summary=[*zero_workbook_summary(summary, names=self.names),
                     ["首种子实伤", replay.first_damage],
                     ["首种子期望伤害", replay.first_expected]],
            sheet_name="低押结果",
            auto_mode=auto_mode,
            set_mode=False,
            expected_damage=replay.first_expected,
        )
        summary["result_workbook"] = str(workbook)
        self.workbook = workbook
        reduced = summary.get("reduced")
        if reduced and reduced.get("lanes"):
            reduced_workbook = self.run_dir / self.reduced_workbook_name
            by_unit = dict(zip(self.job.units, reduced["lanes"][:5], strict=True))
            reduced_frames = [by_unit[unit] for unit in self.save.unit_ids] + list(reduced["lanes"][5:])
            with verifying(reduced_frames, reduced["damage"], auto_mode=False, set_mode=False,
                           notes=[["操作", step] for step in reduced["steps"]]):
                reduced_save, reduced_replay = self.job.evaluator.replay_for_export(reduced["lanes"])
                if reduced_replay.ub_count != reduced["ub_count"]:
                    raise ValueError("参照减押路线的首种子实放 UB 次数与候选不一致。")
            reduced["actual_damage"] = reduced_replay.first_damage
            reduced["expected_damage"] = reduced_replay.first_expected
            reduction_summary = [
                ["低押参照结果", summary["excel"]],
                ["站位", lineup_names(self.job.units, self.names)],
                ["参照伤害", int((summary.get("baseline") or {}).get("reference_damage") or 0)],
                ["减押伤害", int(reduced.get("damage") or 0)],
                ["首种子实伤", reduced_replay.first_damage],
                ["首种子期望伤害", reduced_replay.first_expected],
                ["参照实放 UB", int((summary.get("baseline") or {}).get("reference_ub_count") or 0)],
                ["减押实放 UB", int(reduced.get("ub_count") or 0)],
                ["参照押数", int(reduced.get("reference_presses") or 0)],
                ["结果押数", int(reduced.get("presses") or 0)],
                ["实际验证替换数", int(reduced.get("tested") or 0)],
                ["回放模式", "程序生成完整 UB 帧（AUTO/SET 均关闭）"],
                ["操作顺序", "触发时机与操作"],
            ]
            reduction_summary.extend([i, step] for i, step in enumerate(reduced["steps"], 1))
            write_tuned_save(
                reduced_workbook, reduced_save, reduced_frames,
                battle_seed=self.settings.seed,
                damage=int(reduced_replay.first_damage),
                summary=reduction_summary,
                sheet_name="低押参照",
                auto_mode=False,
                set_mode=False,
                expected_damage=reduced_replay.first_expected,
            )
            summary["reduced_workbook"] = str(reduced_workbook)
            self.log(f"低押参照结果轴 {reduced_workbook}")
        write_json(self.run_dir / REPORT_JSON, summary)
        write_zero_report(self.run_dir / REPORT_MD, summary, names=self.names)
        self.log(f"结果轴 {workbook}")
        self.log(f"报告 {self.run_dir / REPORT_MD}")
        self.log(f"日志 {self.run_dir / LOG}")
        return OK

    # ------------------------------------------------------------------ 收尾
    def close(self) -> None:
        self.job.close()
