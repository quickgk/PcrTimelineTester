r"""构建冻结版（PyInstaller）。

用法（在项目根目录）：

    .\build.bat                              # 单文件：dist/PcrTimelineTester.exe
    .\build.bat --clean                      # 清理构建缓存与旧产物后重建

冻结版只打包图形界面；命令行入口（``PcrTimelineTester``）仍然用 pip 装。
名字可以用环境变量 ``PFT_FROZEN_NAME`` 覆盖（CI 里图省事）。
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def _utf8_console() -> None:
    """把 stdout/stderr 切到 UTF-8。

    GitHub Actions 的 Windows runner 默认 cp1252，这里任何一句中文 print 都会抛
    ``UnicodeEncodeError: 'charmap' codec can't encode characters``；换成 UTF-8 后
    日志在 CI 里也能正常显示。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # 不是可写的文本流就算了
            pass


_utf8_console()

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "tools" / "launch.py"
ICON_PNG = ROOT / "src" / "PcrTimelineTester" / "app-icon.png"
DIST = ROOT / "dist"
BUILD = ROOT / "build"
REQUIREMENTS = ROOT / "requirements-build.txt"
ICON_SIZES = (16, 20, 24, 30, 32, 36, 40, 48, 60, 64, 72, 80, 96, 128, 256)


def _prepare_icons() -> tuple[Path, Path]:
    """按 PNG 内容区分图标路径，使 PyInstaller 能识别保留时间戳的替换。"""
    from PIL import Image

    source_bytes = ICON_PNG.read_bytes()
    fingerprint = hashlib.sha256(source_bytes).hexdigest()
    directory = BUILD / "icons" / fingerprint
    window_icon = directory / ICON_PNG.name
    exe_icon = directory / "app-icon-multi.ico"
    if not (window_icon.is_file() and exe_icon.is_file()):
        directory.mkdir(parents=True, exist_ok=True)
        with Image.open(BytesIO(source_bytes)) as source:
            icon = source.convert("RGBA")
            if icon.size != (256, 256):
                icon = icon.resize((256, 256), Image.Resampling.LANCZOS)
            icon.save(exe_icon, sizes=[(size, size) for size in ICON_SIZES])
        window_icon.write_bytes(source_bytes)
    return window_icon, exe_icon


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _install_dependencies() -> bool:
    """在构建环境中安装有变动的依赖，返回是否需要重新分析。"""
    environment = Path(sys.prefix)
    marker = environment / "frozen-requirements.sha256"
    fingerprint = _sha256(REQUIREMENTS)
    if marker.is_file() and marker.read_text(encoding="ascii").strip() == fingerprint:
        return False

    print("正在安装冻结构建依赖…", flush=True)
    marker.unlink(missing_ok=True)
    with TemporaryDirectory(prefix="pip-", dir=environment) as temporary:
        env = dict(os.environ, TMPDIR=temporary, TEMP=temporary, TMP=temporary)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
             "--only-binary=:all:", "-r", str(REQUIREMENTS)],
            cwd=ROOT, env=env, check=True,
        )
    marker.write_text(fingerprint + "\n", encoding="ascii")
    return True


def build(*, clean: bool = False, name: str, console: bool = False) -> int:
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("缺少 PyInstaller，请运行 build.bat 安装构建依赖。", file=sys.stderr)
        return 1
    if clean:
        for folder in (DIST, BUILD):
            if folder.exists():
                shutil.rmtree(folder)

    window_icon, exe_icon = _prepare_icons()
    args = [
        sys.executable, "-m", "PyInstaller",
        "--icon", str(exe_icon),
        "--add-data", f"{window_icon}{os.pathsep}PcrTimelineTester",
        "--add-data", f"{ROOT / '使用说明书.md'}{os.pathsep}PcrTimelineTester",
        "--add-data", f"{ROOT / 'icon.zip'}{os.pathsep}PcrTimelineTester",
        "--collect-all", "tkinterweb_tkhtml",
        "--noconfirm",
        "--console" if console else "--windowed",
        "--onefile",
        "--name", name,
        "--paths", str(ROOT / "src"),
        "--collect-submodules", "PcrTimelineTester",
        "--add-data", f"{ROOT / 'pyproject.toml'}{os.pathsep}PcrTimelineTester",
        "--distpath", str(DIST),
        "--workpath", str(BUILD / "pyinstaller"),
        "--specpath", str(BUILD),
        str(ENTRY),
    ]
    if clean:
        args.insert(3, "--clean")
    print(" ".join(args))
    code = subprocess.call(args, cwd=str(ROOT))
    if code != 0:
        print(f"PyInstaller 失败（退出码 {code}）", file=sys.stderr)
        return code

    target = DIST / f"{name}.exe"
    if not target.exists():
        print(f"没找到构建产物：{target}", file=sys.stderr)
        return 1
    print(f"完成：{target}（{target.stat().st_size / (1 << 20):.1f} MB）")
    print(f"sha256：{_sha256(target)}")
    pack = _copy_icon_pack(name)
    if pack is not None:
        print(f"图标包：{pack}（{pack.stat().st_size / (1 << 20):.1f} MB）")
    return 0


ICON_PACK = ROOT / "icon.zip"


def _copy_icon_pack(name: str) -> Path | None:
    """发布版是「exe + 图标包」两个文件，这里顺手把 icon.zip 复制到 dist/。"""
    if not ICON_PACK.is_file():
        print("提示：项目根没有 icon.zip，这次的发布包里不会有图标包。")
        return None
    target = DIST / (f"{name}-icons.zip" if name == "PcrTimelineTester" else f"{name}-图标包.zip")
    shutil.copyfile(ICON_PACK, target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 PcrTimelineTester 的冻结版")
    parser.add_argument("--clean", action="store_true", help="清理构建缓存和旧产物后重建")
    parser.add_argument("--install-deps", action="store_true", help="在当前构建环境安装依赖")
    parser.add_argument("--console", action="store_true", help="保留控制台窗口（排查启动崩溃用）")
    parser.add_argument("--name", default=os.environ.get("PFT_FROZEN_NAME", "PcrTimelineTester"), help="产物名")
    args = parser.parse_args(argv)
    try:
        dependencies_changed = args.install_deps and _install_dependencies()
    except subprocess.CalledProcessError as exc:
        print(f"构建依赖安装失败（退出码 {exc.returncode}）", file=sys.stderr)
        return exc.returncode
    return build(clean=args.clean or dependencies_changed, name=args.name, console=args.console)


if __name__ == "__main__":
    raise SystemExit(main())
