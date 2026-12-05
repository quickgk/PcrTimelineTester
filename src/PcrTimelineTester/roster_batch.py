"""在固定的阵容清单上并行运行已有搜索会话。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Event, Lock

from . import modes
from .battle_budget import batch_battles, roster_battles
from .bootstrap import disable_saved_modes
from .report import CONFIG, LOG, REPORT_JSON, REPORT_MD, STATE, RunLog, read_json, write_json
from .roster import (
    POST_WORKERS, RESULT_LIMIT, TEAM_SIZE, RosterSettings, TeamEvaluator, lineup_names,
)
from .savefile import read_save, write_tuned_save
from .session import CANCELLED, OK

BATCH_MODE = "roster-batch"


class RosterBatchSession:
    """批次和每队分别保存进度，续跑时只处理未成功的队伍。"""

    def __init__(self, save, settings, mode, selected, names, run_dir, *, log=print, state=None):
        if mode not in (modes.GA, modes.CYCLE, modes.ROSTER):
            raise ValueError("批量搜索模式无效")
        selected = deepcopy(list(selected))
        ranks = set()
        for item in selected:
            rank, team = item["rank"], item.get("team") or ()
            if (item.get("teams") or not 1 <= rank <= RESULT_LIMIT or rank in ranks
                    or len(team) != TEAM_SIZE or len(set(team)) != TEAM_SIZE):
                raise ValueError("批量搜索需要单队结果，每支队伍必须有五名不同角色")
            if mode != modes.ROSTER and not item.get("workbook") and len(item.get("toggles") or ()) != TEAM_SIZE:
                raise ValueError(f"原排名第 {rank} 队缺少 AUTO/SET 操作记录")
            ranks.add(rank)
        if not selected:
            raise ValueError("请先勾选至少一支队伍")

        self.save = save
        self.settings = settings
        self.mode = mode
        self.spec = modes.get(mode)
        self.label = f"批量{self.spec.label}"
        self.selected = sorted(selected, key=lambda item: item["rank"])
        self.names = {**save.names, **names}
        self.run_dir = Path(run_dir).resolve()
        self.log = log
        self.summary = {}
        self.workbook = None
        self._cancelled = Event()
        self._lock = Lock()
        self._active = {}
        self.progress = {item["rank"]: self._progress_row(item) for item in self.selected}
        self.results = {
            int(rank): row for rank, row in (state or {}).get("results", {}).items()
            if int(rank) in ranks and row.get("status") == "完成"
            and Path(row.get("workbook") or "").is_file()
        }
        for rank, result in self.results.items():
            battles = result.get("battles")
            if battles is None and self.mode == modes.ROSTER:
                state_path = self.run_dir / f"第{rank:03d}队" / STATE
                if state_path.is_file():
                    try:
                        battles = int(read_json(state_path)["battles"]) + 1
                    except (KeyError, TypeError, ValueError):
                        pass
            self.progress[rank].update(
                status="完成", stage="完成", completed=battles,
                damage=result.get("damage"),
            )
        write_json(self.run_dir / CONFIG, {
            "mode": BATCH_MODE, "excel": str(save.path.resolve()), "search": mode,
            "settings": settings.to_dict(), "selected": self.selected, "names": self.names,
        })

    @classmethod
    def resume(cls, run_dir, *, endpoint=None, log=print):
        folder = Path(run_dir)
        config = read_json(folder / CONFIG)
        if config.get("mode") != BATCH_MODE:
            raise ValueError("该目录不是批量阵容搜索目录")
        settings = RosterSettings.from_dict(config["settings"])
        if endpoint:
            settings = settings.with_changes(endpoint=endpoint)
        save = read_save(Path(config["excel"]), require_frames=False, allow_empty=True, log=log)
        return cls(save, settings, config["search"], config["selected"],
                   {int(unit): name for unit, name in config["names"].items()}, folder, log=log,
                   state=read_json(folder / STATE) if (folder / STATE).is_file() else None)

    @property
    def cancelled_requested(self):
        return self._cancelled.is_set()

    def cancel(self):
        with self._lock:
            self._cancelled.set()
            for session in self._active.values():
                session.cancel()

    def close(self):
        # 子会话由拥有它的工作线程关闭。
        pass

    def _progress_row(self, item):
        total = batch_battles(self.save, self.settings, self.mode, [item])
        return {
            "rank": int(item["rank"]),
            "team": list(item["team"]),
            "status": "待开始",
            "stage": "排队",
            "completed": 0,
            "total": max(1, int(total)),
            "estimated": self.mode != modes.ROSTER or bool(item.get("workbook")),
            "damage": None,
        }

    def _update_progress(self, rank, *, status=None, stage=None, completed=None, total=None, damage=None):
        with self._lock:
            row = self.progress[rank]
            if status is not None:
                row["status"] = status
            if stage is not None:
                row["stage"] = stage
            if completed is not None:
                row["completed"] = max(0, int(completed))
            if total is not None:
                row["total"] = total
                row["estimated"] = False
            if damage is not None:
                damage = int(damage)
                row["damage"] = max(damage, row["damage"] or 0)

    def progress_snapshot(self):
        with self._lock:
            sessions = dict(self._active)
            rows = {rank: dict(row) for rank, row in self.progress.items()}
        for rank, session in sessions.items():
            job = session.job
            if self.mode == modes.ROSTER:
                continue
            simulations = int(getattr(job, "simulations", 0) or 0)
            if self.mode == modes.GA:
                state = getattr(job, "state", None)
                best = getattr(state, "best", None)
                evaluation = getattr(best, "evaluation", None)
                damage = getattr(evaluation, "mean_damage", None)
                stage = f"第 {int(getattr(state, 'generation', 0) or 0)} 代"
            else:
                best = getattr(job, "best", None)
                damage = getattr(best, "metric", None)
                stage = str(getattr(job, "progress_stage", "搜索中"))
            row = rows[rank]
            row["completed"] = simulations
            row["stage"] = stage
            if damage is not None:
                row["damage"] = int(damage)
        return [rows[item["rank"]] for item in self.selected]

    def _search_team(self, item):
        rank = item["rank"]
        if self.cancelled_requested:
            return None
        team = tuple(item["team"])
        folder = self.run_dir / f"第{rank:03d}队"
        score = {"rank": rank, "team": list(team), "original_damage": item["damage"]}
        self._update_progress(rank, status="准备中", stage="准备结果轴")
        try:
            self.log(f"第 {rank} 队开始：{lineup_names(team, self.names)}")
            with RunLog(folder / LOG, echo=False) as team_log:
                state = read_json(folder / STATE) if (folder / STATE).is_file() else None
                previous = item.get("workbook")
                if previous:
                    save = read_save(Path(previous), require_frames=False, allow_empty=True, log=team_log)
                    if set(save.unit_ids) != set(team):
                        raise ValueError(f"上一轮结果轴的角色与队伍不一致：{previous}")
                else:
                    save = deepcopy(self.save)
                save.names.update(self.names)
                source_settings = self.settings.with_changes(
                    pool=team, groups=(), test_current_team=True, current_team=team, chain_teams=1,
                    save_web=False,
                )
                if self.mode == modes.ROSTER:
                    # 阵容评分直接复用开战配置，单队的 HTTP 请求串行，四路并发由批次统一提供。
                    disable_saved_modes(save)
                    session = self.spec.open_session(save, source_settings, folder, log=team_log,
                                                     resume_state=state, names=self.names)
                    if previous:
                        session.job.evaluator.use_saved_players()
                    checkpoint = session.job.state_dict()
                    battles = checkpoint["battles"]
                    self._update_progress(rank, completed=battles,
                                          total=battles + roster_battles(save, source_settings, state=checkpoint))
                    session.job.evaluator.post_workers = 1
                    session.job.evaluator.progress_callback = (
                        lambda completed, damage: self._record_roster_progress(rank, completed, damage)
                    )
                elif not previous:
                    baseline = folder / "阵容起始轴.xlsx"
                    if not baseline.is_file():
                        baseline_settings = source_settings.with_changes(
                            clan_ex_locks=item.get("clan_ex_locks", source_settings.clan_ex_locks),
                        )
                        with TeamEvaluator(save, baseline_settings, log=team_log) as evaluator:
                            tuned = evaluator.result_save(team, item["toggles"], item.get("accessories") or ())
                        with TemporaryDirectory(dir=folder) as stage:
                            pending = Path(stage) / baseline.name
                            write_tuned_save(
                                pending, tuned, tuned.frames, battle_seed=source_settings.seed,
                                damage=tuned.raw["totalDamage"], expected_damage=tuned.raw["exceptDamage"] * 10000,
                                summary=[["原结果排名", rank], ["原阵容评分", item["damage"]]],
                                auto_mode=False, set_mode=False,
                            )
                            pending.replace(baseline)
                    save = read_save(baseline, require_frames=False, allow_empty=True, log=team_log)
                    save.names.update(self.names)
                if self.mode != modes.ROSTER:
                    settings = self.spec.from_values({
                        "battle_time": source_settings.battle_time, "seed": source_settings.seed,
                    }, save)
                    settings = replace(settings, endpoint=source_settings.endpoint)
                    session = self.spec.open_session(save, settings, folder, log=team_log, resume_state=state)
                    if self.mode == modes.CYCLE:
                        session.job.parallel_candidates = False
                try:
                    with self._lock:
                        self._active[rank] = session
                        self.progress[rank]["status"] = "运行中"
                        self.progress[rank]["stage"] = "开始模拟"
                        if self.cancelled_requested:
                            session.cancel()
                    code = session.run()
                    report = session.summary or {}
                    score.update(status="完成" if code == OK else "已停止" if code == CANCELLED else "失败",
                                 damage=report.get("final"), workbook=str(session.workbook or ""))
                    if code == OK and (not session.workbook or not session.workbook.is_file()
                                       or report.get("final") is None):
                        raise ValueError("搜索完成后缺少结果轴")
                    if self.mode == modes.ROSTER:
                        completed = self.progress[rank]["completed"] + int(code == OK)
                    else:
                        completed = int(getattr(session.job, "simulations", 0) or 0)
                    score["battles"] = completed
                    self._update_progress(rank, status=score["status"], stage=score["status"],
                                          completed=completed, damage=report.get("final"))
                    if self.mode == modes.ROSTER and (report.get("export") or report.get("teams")):
                        score["roster"] = report.get("export") or report["teams"][0]
                except Exception:
                    if session.workbook:
                        score["workbook"] = str(session.workbook)
                        score["damage"] = session.summary.get("candidate_metric")
                    raise
                finally:
                    with self._lock:
                        self._active.pop(rank, None)
                    session.close()
        except Exception as exc:
            score.update(status="失败", error=str(exc))
            self._update_progress(rank, status="失败", stage="失败")
        self.log(f"第 {rank} 队{score['status']}" + (f"：{score['error']}" if score.get("error") else ""))
        return score

    def _record_roster_progress(self, rank, completed, damage):
        with self._lock:
            row = self.progress[rank]
            row["completed"] += int(completed)
            row["damage"] = max(int(damage), int(row["damage"] or 0))
            row["stage"] = "评估操作与 EX"

    def report(self, message):
        """Prefix child logs with their selected rank for the shared GUI log."""
        self.log(str(message))

    def run(self):
        pending = [item for item in self.selected if item["rank"] not in self.results]
        for item in pending:
            self._update_progress(item["rank"], status="待开始", stage="排队")
        self.log(f"{self.label}，共 {len(self.selected)} 支固定队伍，最多 {POST_WORKERS} 队并行。")
        write_json(self.run_dir / STATE, {"results": self.results})
        with ThreadPoolExecutor(max_workers=POST_WORKERS, thread_name_prefix="roster-batch") as pool:
            futures = [pool.submit(self._search_team, item) for item in pending]
            for future in as_completed(futures):
                row = future.result()
                if row is not None:
                    self.results[row["rank"]] = row
                    write_json(self.run_dir / STATE, {"results": self.results})
        if self.cancelled_requested:
            with self._lock:
                for row in self.progress.values():
                    if row["status"] == "待开始":
                        row.update(status="未开始", stage="未开始")
        rows = sorted(self.results.values(), key=lambda row: row["rank"])
        completed = sorted((row for row in rows if row["status"] == "完成"),
                           key=lambda row: (-float(row["damage"]), row["rank"]))
        stopped = [row for row in rows if row["status"] == "已停止"
                   and row.get("workbook") and Path(row["workbook"]).is_file()]
        if completed:
            self.workbook = Path(completed[0]["workbook"])
        elif stopped:
            self.workbook = Path(max(stopped, key=lambda row: row.get("damage") or 0)["workbook"])
        inputs = {item["rank"]: item for item in self.selected}
        teams = []
        for row in completed:
            item = inputs[row["rank"]]
            team = {
                **item, **row.get("roster", {}),
                "damage": row["damage"], "workbook": row["workbook"], "search": self.mode,
            }
            if self.mode == modes.ROSTER and self.save.is_clan_battle:
                locks = {int(unit): stars for unit, stars in dict(item.get("clan_ex_locks", ())).items()}
                locks.update(self.settings.clan_ex_locks)
                team["clan_ex_locks"] = [(unit, locks[unit]) for unit in team["team"] if unit in locks]
            teams.append(team)
        report_rows = []
        for rank, item in inputs.items():
            row = dict(self.results.get(rank) or {
                "rank": rank, "team": item["team"], "original_damage": item["damage"],
                "status": "未开始",
            })
            detail = self.run_dir / f"第{rank:03d}队" / REPORT_MD
            if detail.is_file():
                filename = f"第{rank:03d}队-{REPORT_MD}"
                copyfile(detail, self.run_dir / filename)
                row["report"] = filename
            report_rows.append(row)
        self.summary = {
            "mode": BATCH_MODE, "search": self.mode, "total": len(self.selected), "rows": report_rows,
            "completed": len(completed), "failed": sum(row["status"] == "失败" for row in rows),
            "result_workbook": str(self.workbook or ""), "cancelled": self.cancelled_requested,
            "teams": teams,
        }
        write_json(self.run_dir / REPORT_JSON, self.summary)
        report = [f"# {self.label}", "", "原排名 | 阵容 | 起点伤害 | 本轮伤害 | 变化 | 状态 | 结果轴 | 队伍报告",
                  "--- | --- | --- | --- | --- | --- | --- | ---"]
        for row in report_rows:
            names = lineup_names(row["team"], self.names).replace("|", r"\|")
            original = row["original_damage"]
            damage = row.get("damage")
            score = f"{damage:,.0f}" if damage is not None else "未评分"
            change = f"{damage - original:+,.0f}" if damage is not None else "未评分"
            workbook = Path(row["workbook"]).relative_to(self.run_dir).as_posix() if row.get("workbook") else ""
            link = f"[{Path(workbook).name}]({workbook})" if workbook else "无"
            detail = f"[查看报告]({row['report']})" if row.get("report") else "无"
            report.append(f"{row['rank']} | {names} | {original:,.0f} | {score} | {change} | "
                          f"{row['status']} | {link} | {detail}")
        errors = [f"- 第 {row['rank']} 队：{row['error']}" for row in rows if row.get("error")]
        if errors:
            report.extend(["", "## 失败原因", "", *errors])
        (self.run_dir / REPORT_MD).write_text("\n".join(report) + "\n", encoding="utf-8")
        return CANCELLED if self.cancelled_requested else OK if completed else 1
