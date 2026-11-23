import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

from PcrTimelineTester.gui import App, DARK
from PcrTimelineTester.search import ThresholdMode
from PcrTimelineTester.settings import read_settings

from conftest import make_save


class _Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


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
