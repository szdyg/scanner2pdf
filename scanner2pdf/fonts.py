"""字体发现、逐字符字体回退和 HTML 表格字体资源。"""
from __future__ import annotations

import mmap
import os
import re
import shutil
import struct
import sys
from pathlib import Path

import pymupdf

from .constants import MONO_LABELS, TITLE_LABELS
from .utils import log

FONT_DIRS = [
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    # Win10 1809+ 右键“安装”默认只为当前用户安装到这里（思源等常在此处）
    Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Microsoft/Windows/Fonts",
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


# ---------- 字体集（.ttc/.otc）子字体选择 ----------
SC_NAME_RE = re.compile(r"\b(?:SC|CN|GB|Simplified)\b|简", re.I)
HEAVY_NAME_RE = re.compile(r"Bold|Black|Heavy|Light|Thin|Medium|Semi|Extra|Ultra|粗|细", re.I)


def _sfnt_tables(buf, off: int) -> list[tuple[bytes, int, int, int]]:
    num = struct.unpack_from(">H", buf, off + 4)[0]
    return [struct.unpack_from(">4sIII", buf, off + 12 + 16 * i) for i in range(num)]


def _sfnt_name(buf, off: int) -> str:
    """子字体的全名（name 表 nameID 4，优先 Windows 英文记录）。"""
    for tag, _, toff, _ in _sfnt_tables(buf, off):
        if tag != b"name":
            continue
        _, count, soff = struct.unpack_from(">HHH", buf, toff)
        found = {}
        for k in range(count):
            pid, _, lid, nid, ln, o = struct.unpack_from(">6H", buf, toff + 6 + 12 * k)
            if pid == 3 and nid in (1, 4):
                raw = bytes(buf[toff + soff + o:toff + soff + o + ln])
                found.setdefault((nid, lid == 0x409), raw.decode("utf-16-be", "ignore"))
        for key in ((4, True), (4, False), (1, True), (1, False)):
            if key in found:
                return found[key]
    return ""


def _extract_sfnt(buf, off: int) -> bytes:
    """把字体集里的一个子字体拆成独立的 TTF/OTF：表数据原样复制，只改写表目录里的偏移。"""
    recs = _sfnt_tables(buf, off)
    head = bytes(buf[off:off + 12])
    base = 12 + 16 * len(recs)
    dir_, body = bytearray(), bytearray()
    for tag, chk, toff, length in recs:
        dir_ += struct.pack(">4sIII", tag, chk, base + len(body), length)
        body += buf[toff:toff + length]
        body += b"\0" * (-len(body) % 4)
    return head + bytes(dir_) + bytes(body)


def pick_collection_face(path: str, out_dir: Path) -> str:
    """字体集默认只会用到第 0 个子字体（Noto/思源 CJK 的第 0 个是日文字形）。若其中有简体中文子字体，
    把它拆成独立文件放进 out_dir 并返回新路径；否则原样返回。正文绘制与表格 @font-face 都用这个文件。"""
    if Path(path).suffix.lower() not in (".ttc", ".otc"):
        return path
    try:
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            if buf[:4] != b"ttcf":
                return path
            n = struct.unpack_from(">I", buf, 8)[0]
            offs = struct.unpack_from(f">{n}I", buf, 12)
            names = [_sfnt_name(buf, o) for o in offs]
            sc = [i for i, nm in enumerate(names) if SC_NAME_RE.search(nm)]
            if not sc or 0 in sc:
                return path  # 没有明确的简体子字体，或第 0 个就是
            idx = next((i for i in sc if not HEAVY_NAME_RE.search(names[i])), sc[0])
            src = Path(path)
            ext = ".otf" if buf[offs[idx]:offs[idx] + 4] == b"OTTO" else ".ttf"
            dst = out_dir / f"{src.stem}-{idx}{ext}"
            if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(_extract_sfnt(buf, offs[idx]))
                tmp.replace(dst)
        log(f"[字体] {src.name} 是字体集，选用简体中文子字体: {names[idx]}")
        return str(dst)
    except Exception as e:  # 解析失败不影响运行：退回第 0 个子字体
        log(f"[字体] 无法解析字体集 {Path(path).name}({e!r})，使用其第 0 个子字体")
        return path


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
        fdir = work / "fonts"  # 拆出的子字体、表格 @font-face 用的字体文件都放这里
        fdir.mkdir(parents=True, exist_ok=True)
        cjk_serif = pick_collection_face(roles["cjk_serif"] or roles["cjk_sans"], fdir)
        cjk_sans = pick_collection_face(roles["cjk_sans"] or roles["cjk_serif"], fdir)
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
        self.html_archive = None
        self.html_family = "serif"
        css = []
        names = []
        for i, p in enumerate((roles["latin_serif"], cjk_serif)):
            # .ttc 也可被 MuPDF 的 @font-face 加载（取第 0 个子字体）；漏掉它会让表格汉字退到后备字体
            if p and Path(p).suffix.lower() in (".ttf", ".otf", ".ttc", ".otc"):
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
