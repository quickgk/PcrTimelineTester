"""Render the manual and run reports in a read-only window."""

from pathlib import Path
import tkinter as tk
from tkinter import ttk
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname
import webbrowser


def _parse_markdown(source: str) -> tuple[str, list[tuple[int, str, str]]]:
    from markdown_it import MarkdownIt

    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = parser.parse(source)
    used = set()
    headings = []
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            inline = tokens[index + 1]
            title = "".join(child.content for child in inline.children or ()
                            if child.type in ("text", "code_inline", "image")).strip() or inline.content
            slug = "".join(char for char in title.lower().replace(" ", "-") if char.isalnum() or char in "-_")
            slug = slug or "section"
            anchor = slug
            suffix = 2
            while anchor in used:
                anchor = f"{slug}-{suffix}"
                suffix += 1
            used.add(anchor)
            token.attrSet("id", anchor)
            headings.append((int(token.tag[1:]), title, anchor))
    return parser.renderer.render(tokens, parser.options, {}), headings


def render_markdown(source: str) -> str:
    return _parse_markdown(source)[0]


def show_markdown(parent, path: Path, colors):
    from tkinterweb import HtmlFrame

    from .gui import _dialog_window, _open_path

    content, headings = _parse_markdown(path.read_text(encoding="utf-8-sig"))
    window = _dialog_window(parent)
    window.title(path.stem)
    window.transient(parent.winfo_toplevel())
    window.bind("<Escape>", lambda _event: window.destroy())
    base = path.resolve().as_uri()
    anchors = {anchor for _, _, anchor in headings}

    def jump(anchor):
        if anchor in anchors:
            view.yview(view.document.getElementById(anchor).node)

    def follow(url):
        target = urlsplit(url)
        if target.scheme in ("http", "https"):
            webbrowser.open(url)
        elif target.scheme == "file":
            local = Path(url2pathname(target.path if not target.netloc else f"//{target.netloc}{target.path}"))
            if local == path.resolve() and target.fragment:
                jump(unquote(target.fragment))
            elif local.is_file() and local.suffix.lower() == ".md":
                parent._open_markdown(local)
            elif local.is_file() and local.suffix.lower() in (".xlsx", ".html"):
                _open_path(local)

    document = f'''<style>
        body {{ font: 15px "Microsoft YaHei UI", sans-serif; line-height: 1.5; padding: 12px 22px;
                color: {colors.text}; background: {colors.panel}; }}
        a {{ color: {colors.violet}; }}
        table {{ border-collapse: collapse; }}
        td, th {{ border: 1px solid {colors.edge}; padding: 5px 8px; vertical-align: top; }}
        th {{ background: {colors.heading}; }}
        pre, code {{ background: {colors.field}; }}
        pre {{ padding: 8px; }}
        </style>{content}'''
    try:
        window.rowconfigure(0, weight=1)
        window.columnconfigure(1, weight=1)
        if headings:
            outline = ttk.Frame(window, padding=(8, 8, 4, 8))
            outline.grid(row=0, column=0, rowspan=2, sticky="ns")
            ttk.Label(outline, text="章节目录").pack(anchor="w", pady=(0, 6))
            tree = ttk.Treeview(outline, show="tree", selectmode="browse")
            tree.column("#0", width=210, minwidth=120, stretch=False)
            scroll = ttk.Scrollbar(outline, orient="vertical", command=tree.yview)
            scroll.pack(side="right", fill="y")
            tree.configure(yscrollcommand=scroll.set)
            tree.pack(side="left", fill="y", expand=True)
            parents = []
            for level, title, anchor in headings:
                while parents and parents[-1][0] >= level:
                    parents.pop()
                tree.insert(parents[-1][1] if parents else "", "end", iid=anchor, text=title, open=True)
                parents.append((level, anchor))
            tree.bind("<<TreeviewSelect>>", lambda _event: jump(tree.selection()[0]) if tree.selection() else None)

        view = HtmlFrame(window, messages_enabled=False, on_link_click=follow,
                         horizontal_scrollbar=False, vertical_scrollbar=False)
        view.grid(row=0, column=1, sticky="nsew")
        wheel_targets = [view, view.html]
        for axis, orient, row, column, sticky in (("y", "vertical", 0, 2, "ns"),
                                                  ("x", "horizontal", 1, 1, "ew")):
            wheel_targets.append(_add_scrollbar(window, view, axis, orient, row, column, sticky))

        def scroll_document(event):
            if event.num in (4, 5):
                units = -4 if event.num == 4 else 4
            else:
                delta = event.delta
                units = int(-delta / 30) or (-1 if delta > 0 else int(delta < 0))
            view.yview_scroll(units, "units")
            return "break"

        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            for widget in wheel_targets:
                widget.bind(event, scroll_document)
            # The native Tkhtml child has its own binding tag on Windows.
            window.bind_class(f"{view.html}.document", event, scroll_document)
        view.load_html(document, base_url=base)
    except Exception:
        window.destroy()
        raise
    return window


def _add_scrollbar(window, view, axis, orient, row, column, sticky):
    scroll_view = getattr(view.html, f"{axis}view")
    pending = None
    latest = ()

    def flush():
        nonlocal pending
        pending = None
        scroll_view(*latest)

    def scroll(*args):
        nonlocal pending, latest
        if args[0] == "moveto":
            latest = args
            if pending is None:
                pending = window.after(24, flush)
        else:
            scroll_view(*args)

    bar = ttk.Scrollbar(window, orient=orient, command=scroll)
    bar.grid(row=row, column=column, sticky=sticky)
    view.html.configure(**{f"{axis}scrollcommand": bar.set})

    def cancel(_event):
        if pending is not None:
            window.after_cancel(pending)

    bar.bind("<Destroy>", cancel, add="+")
    return bar
