import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from PcrTimelineTester import modes
from PcrTimelineTester.gui import App, AutoRun, DARK
from PcrTimelineTester.search import ThresholdMode
from PcrTimelineTester.session import CANCELLED, OK
from PcrTimelineTester.settings import read_settings

from conftest import make_save


class _Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


@pytest.mark.parametrize("rounds", [2, None])
def test_auto_run_reuses_settings_and_rolls_over_to_next_round(tmp_path, rounds):
    app = object.__new__(App)
    modes_in_order = (modes.GA, modes.CYCLE, modes.GA, modes.ANNEAL)
    settings = {mode: object() for mode in modes_in_order}
    sequence = tuple((mode, settings[mode]) for mode in modes_in_order)
    app.auto_run = AutoRun(tmp_path, sequence, rounds)
    app.save = SimpleNamespace(path=tmp_path / "起始.xlsx")
    app.selection = set()
    app._append_log = app._close_log_file = app._set_running = app.save_settings = Mock()
    app.status_var = app.stop_button = Mock()
    app.open_axis = Mock(side_effect=lambda path, **_: setattr(app.save, "path", path))
    app._batch_window = None
    app._report_error = Mock()
    launches = []

    def launch(spec, options, targets, folder):
        launches.append((spec.key, options, app.save.path, folder))
        workbook = folder / "结果.xlsx"
        workbook.touch()
        app.session = SimpleNamespace(workbook=workbook, cancel=Mock())

    app._launch_search = launch
    app._launch_auto_step()
    for step in range(8):
        assert app.session is not None
        if rounds is None and step == 7:
            app.stop()
            app.session.cancel.assert_called_once_with()
            app._on_finished(CANCELLED)
        else:
            app._on_finished(OK)

    assert app.auto_run is None
    assert len(launches) == 8
    for index, (mode, options, source, folder) in enumerate(launches):
        assert mode == modes_in_order[index % len(modes_in_order)]
        assert options is settings[mode]
        assert source == (launches[index - 1][3] / "结果.xlsx" if index else tmp_path / "起始.xlsx")
        assert folder.parent == tmp_path
        assert folder.name.startswith(f"{index + 1:04d}-")
    app._report_error.assert_not_called()
    app.status_var.set.assert_called_with(
        "挂机完成，共 2 轮、8 步" if rounds else "挂机已停止（第 2 轮 · 4/4 · 退火）"
    )


def _app(*, current_team, pool, team):
    app = object.__new__(App)
    app.save = SimpleNamespace(
        unit_ids=tuple(team),
        names={unit: f"角色{unit}" for unit in team},
    )
    app.roster_current_team_var = _Value(current_team)
    app._accessory_pool = lambda: tuple(pool)
    app.roster_book = None
    return app


def test_ex_units_follow_current_team_or_candidate_pool():
    team = (1001, 1002, 1003, 1004, 1005)
    pool = (2001, 2002, 2003, 2004, 2005)

    assert App._gear_units(_app(current_team=True, pool=pool, team=team)) == team
    assert App._gear_units(_app(current_team=False, pool=pool, team=team)) == pool
    assert App._gear_units(_app(current_team=False, pool=(), team=team)) == team


def test_ex_role_names_are_available_without_opening_character_picker():
    team = (1001, 1002, 1003, 1004, 1005)
    app = _app(current_team=False, pool=(), team=team)

    assert App._roster_names(app) == {unit: f"角色{unit}" for unit in team}


def test_batch_completion_reranks_updated_teams_and_preserves_selection(tmp_path):
    a, b, c = [list(range(start, start + 5)) for start in (1001, 2001, 3001)]
    first, second, third = [dict(team=team, damage=damage) for team, damage in zip((a, b, c), (900, 800, 700))]
    updated = dict(third, damage=1000, workbook=str(tmp_path / "结果.xlsx"), search="ga")
    app = object.__new__(App)
    app._batch_window = Mock()
    app.master = app._roster_result_tree = app._batch_stop = app._roster_close_button = Mock()
    app._batch_controls = []
    app._batch_closing = app._batch_close_on_finish = False
    app._refresh_batch_progress = Mock()
    app._render_roster_results = Mock()
    app._restore_roster_checks = Mock()
    app.progress = app.status_var = app._append_log = Mock()
    app.roster_results = [first, second, third]
    app.roster_checked = {2, 3}
    session = SimpleNamespace(
        selected=[second, third], settings=object(), run_dir=tmp_path / "批量", workbook=None,
        results={2: {"status": "失败"}, 3: {"status": "完成"}},
        summary={"teams": [updated], "completed": 1, "failed": 1}, label="批量语义 GA",
    )

    app._finish_roster_batch(session, 0)

    assert app.roster_results == [updated, first, second]
    assert app.roster_checked == {1, 3}
    app._render_roster_results.assert_called_once_with()
    app._restore_roster_checks.assert_called_once_with()


def _settings_app():
    app = object.__new__(App)
    app.master = Mock()
    app.master.winfo_exists.return_value = False
    app.colors = DARK
    app.save = app.session = app.hosted = app.log_file = None
    app.selection = set()
    app._make_vars()
    app.cycle_vars = {}
    app.axis_title = tk.StringVar()
    app.axis_tip = SimpleNamespace(message="")
    app._sync_mode = Mock()
    app._draw_axis_overview = Mock()
    app._append_log = Mock()
    app._set_running = Mock()
    app.refresh_items = Mock()
    return app


def test_gui_restores_parameters_and_checked_items_after_reopening(monkeypatch, tmp_path):
    monkeypatch.setattr(tk, "_default_root", tk.Tcl())
    monkeypatch.setattr("PcrTimelineTester.settings.settings_path", lambda: tmp_path / "settings.json")
    save = make_save(tmp_path, [[120, 180], [180], [], [], [], [240]], seed=111)
    app = _settings_app()
    app.open_axis(save.path)
    app.battle_time_var.set("45")
    app.seed_var.set("0")
    app.samples_var.set("3")
    app.include_boss_var.set(True)
    app.verify_var.set(False)
    app.only_checked_var.set(True)
    app.roster_web_var.set(True)
    app.step_var.set("9")
    app.outer_probes_var.set("0")
    app.threshold_mode_var.set(ThresholdMode.PERCENT.label)
    app.threshold_var.set("0.025")
    app.rebuild_targets()
    app.selection = {"0:1", "5:0"}
    app.on_close()

    saved = read_settings()
    reopened = _settings_app()
    reopened._restore_settings(saved)
    reopened._restore_startup_axis(saved, None)

    assert reopened.save.path == save.path
    assert reopened.selection == {"0:1", "5:0"}
    assert reopened.roster_web_var.get()
    job = reopened._job_settings()
    assert (job.battle_time, job.seed, job.samples) == (45, 0, 3)
    assert job.include_boss and not job.verify
    assert job.items == {(1, 2), (6, 1)}
    search = reopened._search_settings()
    assert (search.step, search.outer_probes) == (9, 0)
    assert (search.threshold_mode, search.threshold_value) == (ThresholdMode.PERCENT, 0.025)

    other = make_save(tmp_path / "other", [[120], [], [], [], []], seed=222)
    reopened = _settings_app()
    reopened._restore_settings(saved)
    reopened._restore_startup_axis(saved, other.path)
    assert reopened.save.path == other.path
    assert reopened.seed_var.get() == "222"
    assert reopened.selection == {"0:0"}


def test_gui_keeps_roster_chain_preference_when_controls_are_disabled(monkeypatch):
    monkeypatch.setattr(tk, "_default_root", tk.Tcl())
    app = _settings_app()
    app.roster_chain_count = Mock()
    app.roster_web_check = Mock()
    app.roster_beam_width_entry = Mock()
    app.roster_screen_entries = {key: Mock() for key in app.roster_screen_vars}
    app._restore_settings({"roster": {"chain_teams": 3, "verify": False, "chain_shortlist": 600,
                                      "chain_samples_per_unit": 3, "chain_measured_pct": 0}})
    app.roster_pool_var.set(",".join(str(unit) for unit in range(1001, 1016)))
    app.save = SimpleNamespace(is_labyrinth_boss=True, is_clan_battle=False, unit_ids=(1001, 1002, 1003, 1004, 1005))

    app._set_roster_chain_controls(True)
    assert app._collect_settings()["roster"]["chain_teams"] == 3
    app._set_roster_chain_controls(False)
    assert app._roster_settings().chain_teams == 3
    assert app._roster_settings().chain_shortlist == 600
    assert app._roster_settings().chain_samples_per_unit == 3
    assert app._roster_settings().chain_measured_pct == 0
    restored = _settings_app()
    restored._restore_settings(app._collect_settings())
    assert {key: var.get() for key, var in restored.roster_screen_vars.items()} == {
        "chain_shortlist": "600", "chain_samples_per_unit": "3", "chain_measured_pct": "0",
    }
    assert not app._roster_settings().verify

    app.roster_screen_vars["chain_shortlist"].set("0")
    app._set_roster_chain_controls(False)
    app.roster_screen_entries["chain_samples_per_unit"].configure.assert_called_with(state="disabled")
    assert app._roster_settings().chain_shortlist == 0

    app.save.is_labyrinth_boss = False
    app._set_roster_chain_controls(False)
    assert app._roster_settings().chain_teams == 1
    assert app._collect_settings()["roster"]["chain_teams"] == 3
