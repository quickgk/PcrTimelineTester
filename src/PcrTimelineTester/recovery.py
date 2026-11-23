"""搜索中断后用同一次评分的操作和伤害离线恢复时间轴。"""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .client import TuneError
from .report import REPORT_JSON, STATE, write_json
from .savefile import SaveFile, write_tuned_save


@dataclass
class RecoveryAxis:
    metric: float
    frames: tuple | list
    damage: int | None = None
    expected: float | None = None
    semantic: tuple | None = None
    sequence: tuple | None = None
    auto: bool = False
    notes: tuple = ()
    save: SaveFile | None = None
    set_mode: bool = False


def highest(*axes):
    return max((axis for axis in axes if axis is not None), key=lambda axis: axis.metric, default=None)


def _checkpoint(job):
    writer = getattr(job, "checkpoint", None) or getattr(job, "state_dict", None) or job.state
    return writer()


def _save_interrupted(session, error):
    folder = session.run_dir
    report = dict(status="search_failed", error=f"{type(error).__name__}: {error}")
    details = []
    try:
        axis = session.job.recovery_axis()
        name = "异常时最高结果" if axis else "异常时原始轴"
        path = folder / f"{name}.xlsx"
        index = 1
        while path.exists():
            index += 1
            path = folder / f"{name}-{index}.xlsx"
        with TemporaryDirectory(dir=folder) as stage:
            pending = Path(stage) / path.name
            if axis is None:
                copyfile(session.save.path, pending)
            else:
                rows = [["搜索异常，保存异常前已评分的时间轴"], ["原因", report["error"]],
                        ["搜索伤害", axis.metric], ["存档种子实伤", axis.damage],
                        ["存档种子期望伤害", axis.expected], *[[line] for line in axis.notes]]
                write_tuned_save(pending, axis.save or session.save, axis.frames,
                                 battle_seed=session.settings.seed, damage=axis.damage or 0,
                                 expected_damage=axis.expected, semantic=axis.semantic,
                                 sequence=axis.sequence, auto_mode=axis.auto, set_mode=axis.set_mode,
                                 summary=rows, sheet_name="异常恢复")
            pending.replace(path)
        session.workbook = path
        report.update(result_workbook=str(path), candidate_metric=axis.metric if axis else None)
        details.append(f"已保存{path.name}：{path}")
    except Exception as exc:
        details.append(f"恢复表保存失败：{exc}")
    try:
        write_json(folder / STATE, _checkpoint(session.job))
        details.append(f"续跑状态：{folder / STATE}")
    except Exception as exc:
        details.append(f"续跑状态保存失败：{exc}")
    report["recovery"] = details
    session.summary = report
    try:
        write_json(folder / REPORT_JSON, report)
    except Exception as exc:
        details.append(f"异常报告保存失败：{exc}")
    return f"搜索异常：{error}。{'；'.join(details)}"


class VerificationFailure(TuneError):
    def __init__(self, reason, frames, metric, options):
        super().__init__(reason)
        self.frames = frames
        self.metric = metric
        self.options = options


@contextmanager
def verifying(frames, metric, **options):
    try:
        yield
    except Exception as exc:
        raise VerificationFailure(str(exc), frames, metric, options) from exc


def keep_failed_candidate(run):
    @wraps(run)
    def wrapped(session):
        try:
            return run(session)
        except VerificationFailure as failure:
            if session.cancelled_requested:
                return 130
            job = session.job
            options = dict(failure.options)
            save = options.pop("save", session.save)
            notes = options.pop("notes", [])
            damage = options.pop("damage", 0)
            path = session.run_dir / "复核失败-最后候选.xlsx"
            # 先写成完整 Excel 再发布，旧的恢复表在新表写好之前仍可读取。
            with TemporaryDirectory(dir=session.run_dir) as folder:
                pending = Path(folder) / path.name
                write_tuned_save(pending, save, failure.frames, battle_seed=session.settings.seed,
                                 damage=damage, summary=[["复核失败，保留的候选轴"],
                                 ["原因", str(failure)], ["复核前搜索评分", failure.metric], *notes],
                                 sheet_name="复核记录", **options)
                pending.replace(path)
            write_json(session.run_dir / STATE, _checkpoint(job))
            session.workbook = path
            session.summary = dict(status="verification_failed", error=str(failure),
                                   candidate_metric=failure.metric, candidate_workbook=str(path))
            write_json(session.run_dir / REPORT_JSON, session.summary)
            message = f"复核失败，最后候选已保存到 {path}。原因：{failure}"
            session.log(message)
            raise TuneError(message) from failure
        except Exception as error:
            message = _save_interrupted(session, error)
            raise TuneError(message) from error
    return wrapped
