"""字体发现、逐字符字体回退和 HTML 表格字体资源。"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pymupdf

from .constants import MONO_LABELS, TITLE_LABELS
from .utils import log

FONT_DIRS = [
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    Path.home() / ".fonts",
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
]
FONT_CANDIDATES = {
    "cjk_serif": ["STSONG.TTF", "simsun.ttc", "NotoSerifSC-VF.ttf", "NotoSerifCJK*.ttc",
                  "SourceHanSerif*", "Songti.ttc"],
    "cjk_sans": ["simhei.ttf", "msyh.ttc", "STXIHEI.TTF", "NotoSansSC-VF.ttf",
                 "NotoSansCJK*.ttc", "SourceHanSans*", "PingFang.ttc"],
    "latin_serif": ["times.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf",
                    "Times New Roman.ttf"],
    "latin_sans": ["arialbd.ttf", "arial.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "mono": ["consola.ttf", "cour.ttf", "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"],
}


class Face:
    def __init__(self, font: pymupdf.Font, path: str | None):
        self.font, self.path = font, path
        self._adv: dict[str, float] = {}

    def has(self, ch: str) -> bool:
        return self.font.has_glyph(ord(ch)) != 0

    def adv(self, ch: str) -> float:
        v = self._adv.get(ch)
        if v is None:
            v = self._adv[ch] = self.font.glyph_advance(ord(ch))
        return v


def find_font_file(role: str, override: str | None) -> str | None:
    if override:
        if not Path(override).exists():
            sys.exit(f"字体文件不存在: {override}")
        return override
    for pat in FONT_CANDIDATES[role]:
        for d in FONT_DIRS:
            if not d.exists():
                continue
            hit = next(iter(d.glob(pat)), None) or next(iter(d.rglob(pat)), None)
            if hit:
                return str(hit)
    return None


class Stack:
    """字体栈：按字符挑字体（拉丁字符优先 latin，其余优先 cjk），并缓存宽度。"""

    def __init__(self, cjk: Face, latin: Face, extras: list[Face] | None = None):
        self.cjk, self.latin = cjk, latin
        self.extras = extras or []
        self._pick: dict[str, Face | None] = {}
        self.missing: dict[str, int] = {}

    def face(self, ch: str) -> Face | None:
        f = self._pick.get(ch, False)
        if f is not False:
            return f
        order = [self.latin, self.cjk] if ord(ch) < 0x2000 else [self.cjk, self.latin]
        f = next((x for x in order + self.extras if x.has(ch)), None)
        self._pick[ch] = f
        if f is None and not ch.isspace():
            self.missing[ch] = self.missing.get(ch, 0) + 1
        return f

    def runs(self, text: str):
        out, cur, buf = [], None, []
        for ch in text:
            f = self.face(ch)
            if f is None:
                continue
            if f is not cur and buf:
                out.append((cur, "".join(buf)))
                buf = []
            cur = f
            buf.append(ch)
        if buf:
            out.append((cur, "".join(buf)))
        return out

    def width(self, text: str, size: float) -> float:
        w = 0.0
        for ch in text:
            f = self.face(ch)
            if f is not None:
                w += f.adv(ch)
        return w * size


class Fonts:
    def __init__(self, args, work: Path):
        roles = {
            "cjk_serif": find_font_file("cjk_serif", args.cjk_serif_font),
            "cjk_sans": find_font_file("cjk_sans", args.cjk_sans_font),
            "latin_serif": find_font_file("latin_serif", None),
            "latin_sans": find_font_file("latin_sans", None),
            "mono": find_font_file("mono", None),
        }
        if not roles["cjk_serif"] and not roles["cjk_sans"]:
            sys.exit("找不到中文字体，请用 --cjk-serif-font 指定 .ttf/.ttc/.otf 文件")
        cjk_serif = roles["cjk_serif"] or roles["cjk_sans"]
        cjk_sans = roles["cjk_sans"] or roles["cjk_serif"]
        log("[字体] 正文:", Path(cjk_serif).name, "| 标题:", Path(cjk_sans).name,
            "| 拉丁:", Path(roles["latin_serif"] or "内置").name,
            "| 等宽:", Path(roles["mono"] or "内置").name)
        cache: dict[tuple, Face] = {}

        def face(path, builtin):
            key = (path, builtin)
            if key not in cache:
                cache[key] = Face(pymupdf.Font(fontfile=path) if path else pymupdf.Font(builtin), path)
            return cache[key]

        c_serif, c_sans = face(cjk_serif, None), face(cjk_sans, None)
        l_serif = face(roles["latin_serif"], "tiro")
        l_sans = face(roles["latin_sans"], "hebo")
        l_mono = face(roles["mono"], "cour")
        self.body = Stack(c_serif, l_serif, [c_sans, l_sans])
        self.heading = Stack(c_sans, l_sans, [c_serif, l_serif])
        self.mono = Stack(c_serif, l_mono, [l_serif, c_sans])
        # 表格用 @font-face 需要字体文件放在一个小目录里
        fdir = work / "fonts"
        fdir.mkdir(parents=True, exist_ok=True)
        self.html_archive = None
        self.html_family = "serif"
        css = []
        names = []
        for i, p in enumerate((roles["latin_serif"], cjk_serif)):
            # .ttc 也可被 MuPDF 的 @font-face 加载（取第 0 个子字体）；漏掉它会让表格汉字退到后备字体
            if p and Path(p).suffix.lower() in (".ttf", ".otf", ".ttc"):
                # 统一改成 f0/f1.ttf：规避文件名含空格/括号导致 CSS url() 失效，也避免同名字体互相覆盖
                src_p = Path(p)
                dst = fdir / f"f{i}{src_p.suffix.lower()}"
                st = src_p.stat()
                if not dst.exists() or dst.stat().st_size != st.st_size or dst.stat().st_mtime_ns != st.st_mtime_ns:
                    shutil.copy2(src_p, dst)
                css.append(f'@font-face{{font-family:f{i};src:url("{dst.name}")}}')
                names.append(f"f{i}")
        if names:
            self.html_archive = pymupdf.Archive(str(fdir))
            self.html_css = "".join(css)
            # MuPDF 只用 font-family 列表里第一个字体，缺字时直接退到系统回退字体而不会逐字回退：
            # 中文字体（f1，同样含拉丁字形）优先，否则表格里的汉字会变成 Droid Sans Fallback
            self.html_family = names[-1]
        else:
            self.html_css = ""

    def for_label(self, label: str) -> Stack:
        if label in TITLE_LABELS:
            return self.heading
        if label in MONO_LABELS:
            return self.mono
        return self.body
