"""Export the retained O/X rosters as a self-contained HTML file."""

from base64 import b64encode
from html import escape
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

from .datas import cached_icon, download_icons, ex_equipment_icons, find_icon_pack, icon_codes, role_label, talent_label
from .roster import TEAM_SIZE, lineup_combo, lineup_order
from .savefile import _role_mastery, object_fields


def _icons(units, log):
    icons = {}
    for unit in units:
        path = cached_icon(unit)
        if path is not None:
            icons[unit] = path.read_bytes()
    pack = find_icon_pack(Path(__file__).parent, Path(__file__).resolve().parents[2],
                          Path(sys.executable).parent, Path.cwd())
    if pack is not None and len(icons) < len(units):
        try:
            with ZipFile(pack) as archive:
                members = {Path(item.filename).name: item for item in archive.infolist() if not item.is_dir()}
                for unit in units - icons.keys():
                    for code in icon_codes(unit):
                        member = members.get(f"{code}.webp")
                        if member is not None:
                            icons[unit] = archive.read(member)
                            break
        except (OSError, BadZipFile) as exc:
            log(f"读取阵容网页图标包失败：{exc}")
    missing = units - icons.keys()
    if missing:
        download_icons(sorted(missing), log=log)
        for unit in missing:
            path = cached_icon(unit)
            if path is not None:
                icons[unit] = path.read_bytes()
    if len(icons) < len(units):
        log(f"阵容网页有 {len(units) - len(icons)} 个头像不可用，已使用角色名称占位。")
    return icons


def _attribute_summary(group: dict) -> str:
    def levels(key, label):
        values = object_fields(group.get(key, {}), key)
        return "、".join(f"{label(str(node))} {level}" for node, level in values.items()) or "未设置"

    roles = {}
    for key, (slot, enhancement) in sorted(_role_mastery(group.get("roleMastery", {})).items()):
        if key.isdigit() and 10101 <= int(key) <= 10899:
            name = role_label((int(key) - 10000) // 100)
        else:
            name = f"编号 {key}"
        roles.setdefault(name, []).append(f"{slot}.{enhancement}")

    cards = [
        ("大师技能", levels("teamSkill", lambda node: f"节点 {node} · 等级")),
        ("属性技能", levels("talentSkill", lambda node: f"节点 {node} · 等级")),
        ("属性等级", levels("talentLevel", lambda key: (talent_label(int(key)) if key.isdigit() else "") or key)),
    ]
    html = "".join(f"<div><dt>{title}</dt><dd>{escape(value)}</dd></div>" for title, value in cards)
    mastery = "".join(f"<div><strong>{escape(role)}</strong> {'/'.join(values)}</div>"
                      for role, values in roles.items())
    return (f'<dl class="attributes">{html}</dl><section class="mastery">'
            f'<h2>职阶专精</h2><div class="mastery-values">{mastery or "未设置"}</div></section>')


def write_roster_web(path: Path, save, teams, names, *, log=print) -> bool:
    if not teams or any(row.get("search") or row.get("teams") or
                        len(row.get("team") or ()) != TEAM_SIZE or
                        len(row.get("toggles") or ()) != TEAM_SIZE for row in teams):
        return False

    units = {int(unit) for row in teams for unit in row["team"]}
    icons = _icons(units, log)
    equipment = ex_equipment_icons(
        {item for row in teams for slots in row.get("ex_equipment", ()) for item in slots if type(item) is int},
        log=log,
    )
    labels = {unit: escape(str(save.names.get(unit) or names.get(unit) or f"角色 {unit}")) for unit in units}
    boss = escape(save.boss_name or (f"Boss {save.enemy_ids[0]}" if save.enemy_ids else "Boss"))
    attributes = _attribute_summary(save.group)
    filters = "".join(f'<label><input type="checkbox" value="{unit}"> {labels[unit]}</label>'
                      for unit in sorted(units, key=lambda unit: labels[unit]))
    assets = "\n".join(f'.unit-{unit} {{ background-image: url(data:image/webp;base64,{b64encode(icon).decode("ascii")}); }}'
                       for unit, icon in icons.items())
    assets += "\n".join(f'.ex-{item} {{ background-image: url(data:image/webp;base64,{b64encode(icon).decode("ascii")}); }}'
                        for item, icon in equipment.items())

    rows = []
    for rank, row in enumerate(sorted(teams, key=lambda row: -int(row["damage"])), start=1):
        order = lineup_order(row["team"])[::-1]
        combo = lineup_combo(row["team"], row["toggles"])[::-1]
        gear = dict(zip(map(int, row["team"]), row.get("ex_equipment") or ()))
        players = []
        for unit, flag in zip(order, combo):
            label = labels[unit]
            fallback = "" if unit in icons else label
            mode = "SET" if flag == "O" else "AUTO"
            badges = "".join(
                f'<span class="ex-icon ex-{item}" role="img" aria-label="{slot} {item}" title="{slot} {item}"></span>'
                for slot, item in zip(("武器", "防具", "饰品"), gear.get(unit, ())) if item in equipment
            )
            players.append(f'<div class="player"><div class="avatar unit-{unit}" role="img" '
                           f'aria-label="{label}" title="{label}">{fallback}</div>'
                           f'<div class="ex-icons">{badges}</div>'
                           f'<span class="operation {flag}" title="{mode}">{flag}</span></div>')
        members = " ".join(map(str, order))
        rows.append(f'<li data-units="{members}"><span class="rank">{rank}</span>'
                    f'<div class="team">{"".join(players)}</div>'
                    f'<strong class="damage">{int(row["damage"]):,}</strong></li>')

    content = f'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{boss} · 阵容结果</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #f7f8fa; color: #252535; font: 15px/1.45 "Microsoft YaHei UI", sans-serif; }}
main {{ width: min(100% - 24px, 1120px); margin: 24px auto; }}
h1 {{ margin: 4px 0 16px; font-size: 28px; }}
details {{ border-block: 1px solid #d9dbe3; padding: 10px 0; }}
summary {{ cursor: pointer; }}
.attributes {{ display: flex; flex-wrap: wrap; gap: 10px 32px; margin: 12px 0; }}
.attributes dt {{ font-weight: 650; }}
.attributes dd {{ margin: 4px 0 0; }}
.mastery h2 {{ font-size: inherit; margin: 12px 0 0; }}
.mastery-values {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 270px), 1fr));
                   gap: 8px 16px; padding: 8px 0; }}
.filters {{ display: flex; flex-wrap: wrap; gap: 6px 14px; margin: 10px 0; }}
.filters label {{ cursor: pointer; }}
button {{ font: inherit; cursor: pointer; }}
.meta {{ display: flex; justify-content: space-between; gap: 8px; margin: 12px 0; color: #575769; }}
ol {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; padding: 0; list-style: none; }}
li {{ padding: 6px; background: #fff; border: 1px solid #d9dbe3; border-radius: 6px; }}
li:not([hidden]) {{ display: grid; grid-template-columns: 3ch minmax(0, 1fr) max-content; align-items: center; gap: 6px; }}
.rank, .damage {{ font-size: inherit; font-weight: 700; font-variant-numeric: tabular-nums; }}
.rank {{ color: #575769; text-align: center; }}
.team {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 4px; }}
.player {{ text-align: center; min-width: 0; }}
.ex-icons {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); aspect-ratio: 3; }}
.ex-icon {{ aspect-ratio: 1; background: center / contain no-repeat; }}
.avatar {{ display: grid; place-items: center; aspect-ratio: 1; overflow-wrap: anywhere; overflow: hidden;
          background: #e8edf3 center / cover; border-radius: 4px; font-size: 12px; }}
.operation {{ display: block; margin-top: 3px; font-weight: 750; font-size: 12px; overflow-wrap: anywhere; }}
.O {{ color: #176849; }} .X {{ color: #85405d; }}
.damage {{ padding: 6px; border-radius: 4px; background: #f1e3f7; }}
@media (max-width: 760px) {{ ol {{ grid-template-columns: minmax(0, 1fr); }} }}
@media (max-width: 400px) {{
  li:not([hidden]) {{ grid-template-columns: auto minmax(0, 1fr); }}
  .damage {{ grid-column: 2; justify-self: end; }}
}}
footer {{ color: #575769; font-size: 12px; }}
{assets}
</style>
<main>
  <details><summary>按角色筛选</summary><div class="filters">{filters}</div>
  <button type="button" id="clear">清空筛选</button></details>
  <header><span>Boss</span><h1>{boss}</h1></header>
  {attributes}
  <div class="meta"><output id="count" aria-live="polite">{len(rows)} 支阵容</output><span>O = SET · X = AUTO</span></div>
  <p id="empty" hidden>没有包含全部所选角色的阵容。</p>
  <ol>{''.join(rows)}</ol>
  <footer>角色图标来源 wthee.xyz。游戏素材版权归 Cygames，仅供个人研究使用。</footer>
</main>
<script>
const inputs = Array.from(document.querySelectorAll('.filters input'));
const rows = Array.from(document.querySelectorAll('[data-units]'), row => [row, row.dataset.units.split(' ')]);
function filterRows() {{
  const selected = inputs.filter(input => input.checked).map(input => input.value);
  let visible = 0;
  for (const [row, units] of rows) {{
    row.hidden = !selected.every(unit => units.includes(unit));
    if (!row.hidden) visible++;
  }}
  document.getElementById('count').textContent = `${{visible}} / ${{rows.length}} 支阵容`;
  document.getElementById('empty').hidden = visible !== 0;
}}
for (const input of inputs) input.addEventListener('change', filterRows);
document.getElementById('clear').addEventListener('click', () => {{
  for (const input of inputs) input.checked = false;
  filterRows();
}});
filterRows();
</script></html>
'''
    temporary = path.with_suffix(".html.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
    return True
