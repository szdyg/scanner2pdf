#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scanner2pdf —— 把扫描版 PDF 重建为“文字高清版” PDF（基于 PaddleOCR-VL）

流程
  1. OCR 阶段：逐页渲染 -> PaddleOCR-VL（版面分析 + 0.9B VLM 识别）-> 每页一个 JSON 缓存
     （块类型 / 坐标 / 文字），支持断点续跑。
  2. 重建阶段：读取缓存，按原坐标在同尺寸的新页面上重新排版：
       * 文字块  ：嵌入字体、按原行位置/字号/缩进/两端对齐重排，可选中、可搜索、矢量清晰
       * 目录    ：保留点线引导符与右对齐页码；原 PDF 书签（大纲）原样迁移
       * 脚注/页眉/页脚/页码：按原坐标放置
       * 表格    ：HTML 渲染为真表格
       * 插图/图表/公式/印章：从原扫描件裁切原样贴回
       * 横线（页眉线等）：从扫描图中检测并以矢量线重画
  3. 书签：优先迁移原 PDF 大纲；没有则由标题块自动生成。

用法
  python scanner2pdf.py input.pdf -o output.pdf
  python scanner2pdf.py input.pdf --pages 1-20,100 --debug-boxes     # 先试几页
  python scanner2pdf.py input.pdf --stage ocr                        # 只做 OCR
  python scanner2pdf.py input.pdf --stage build                      # 只用缓存重排（调版面不用重跑 OCR）
"""
from __future__ import annotations

import argparse
import html as htmllib
import json
import os
import re
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pymupdf

warnings.filterwarnings("ignore")
pymupdf.TOOLS.mupdf_display_errors(False)

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
# 直接从原图裁切的块（不重排）
IMAGE_LABELS = {
    "image", "chart", "seal", "display_formula", "formula", "header_image",
    "footer_image", "figure", "vertical_text", "spotting",
}
TITLE_LABELS = {"doc_title", "paragraph_title", "title"}
MONO_LABELS = {"algorithm", "code"}
# 多行时按两端对齐（还会再用原图每行的右边界数据验证）
JUSTIFY_LABELS = {
    "text", "abstract", "reference", "reference_content", "footnote",
    "vision_footnote", "aside_text", "figure_title", "content",
}

NO_START = set("，。、；：？！）】》〉」』”’…—·%,.;:?!)]}>")
NO_END = set("（【《〈「『“‘([{<")

CJK_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")
TOKEN_RE = re.compile(r"[!-~\u00a1-\u024f]+|\s+|.", re.S)
LEADER_RE = re.compile(
    r"^(?P<title>.+?)(?P<sep>[\s.·…。．•\-_—]{2,})(?P<num>\d{1,4}|[ivxlcdmIVXLCDM]{1,7})\s*$"
)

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

SUP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
SUB = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
LATEX_SYMBOLS = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
    r"\theta": "θ", r"\lambda": "λ", r"\mu": "μ", r"\pi": "π", r"\sigma": "σ", r"\phi": "φ",
    r"\omega": "ω", r"\Delta": "Δ", r"\Sigma": "Σ", r"\Omega": "Ω", r"\times": "×",
    r"\cdot": "·", r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥", r"\neq": "≠",
    r"\pm": "±", r"\approx": "≈", r"\infty": "∞", r"\rightarrow": "→", r"\leftarrow": "←",
    r"\to": "→", r"\sum": "∑", r"\prod": "∏", r"\int": "∫", r"\partial": "∂", r"\nabla": "∇",
    r"\circ": "°", r"\degree": "°", r"\ldots": "…", r"\cdots": "…", r"\dots": "…",
}


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def parse_pages(spec: str | None, n: int) -> list[int]:
    """'1-5,8,10-' -> 0-based 页码列表"""
    if not spec:
        return list(range(n))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo = int(a) if a else 1
            hi = int(b) if b else n
        else:
            lo = hi = int(part)
        out.extend(range(max(lo, 1) - 1, min(hi, n)))
    seen, res = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            res.append(p)
    return res


def page_cache_path(work: Path, pno: int) -> Path:
    return work / "pages" / f"p{pno + 1:05d}.json"


def render_gray(page: pymupdf.Page, dpi: float) -> np.ndarray:
    pm = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, 0]


def has_cjk(s: str) -> bool:
    return bool(CJK_RE.search(s))


# --------------------------------------------------------------------------- #
# 阶段 1：OCR
# --------------------------------------------------------------------------- #
def parse_result(res) -> list[dict]:
    j = res.json if hasattr(res, "json") else res
    j = j.get("res", j)
    blocks = []
    for b in j.get("parsing_res_list", []):
        bbox = b.get("block_bbox")
        if not bbox or len(bbox) < 4:
            continue
        blocks.append({
            "label": b.get("block_label") or "text",
            "bbox": [float(v) for v in bbox[:4]],
            "text": b.get("block_content") or "",
        })
    return blocks


def run_ocr(src: pymupdf.Document, pages: list[int], work: Path, args) -> None:
    todo = [p for p in pages if args.force or not page_cache_path(work, p).exists()]
    if not todo:
        log(f"[OCR] 全部 {len(pages)} 页已有缓存，跳过")
        return
    (work / "pages").mkdir(parents=True, exist_ok=True)
    log(f"[OCR] 需处理 {len(todo)}/{len(pages)} 页，加载 PaddleOCR-VL {args.pipeline_version} ...")

    from paddleocr import PaddleOCRVL  # 延迟导入：只重排版时不需要 paddle

    init = dict(pipeline_version=args.pipeline_version,
                use_doc_orientation_classify=False, use_doc_unwarping=False)
    if args.device:
        init["device"] = args.device
    if args.backend:
        init["vl_rec_backend"] = args.backend
    if args.server_url:
        init["vl_rec_server_url"] = args.server_url
    t0 = time.time()
    pipe = PaddleOCRVL(**init)
    log(f"[OCR] 模型加载完成 ({time.time() - t0:.1f}s)")

    def render_bgr(pno):
        pm = src[pno].get_pixmap(dpi=args.dpi, colorspace=pymupdf.csRGB)
        arr = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3)
        return np.ascontiguousarray(arr[:, :, ::-1]), pm.width, pm.height

    def save(pno, w, h, blocks=None, error=None):
        rec = {"page": pno + 1, "dpi": args.dpi, "img_w": w, "img_h": h,
               "pipeline": args.pipeline_version, "blocks": blocks or []}
        if error:
            rec["error"] = error
        p = page_cache_path(work, pno)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    predict_kw = dict(use_layout_deform=False)  # 保证 bbox 与送入图像同坐标系
    done, t0 = 0, time.time()
    for i in range(0, len(todo), args.batch_size):
        chunk = todo[i:i + args.batch_size]
        rendered = [render_bgr(p) for p in chunk]
        try:
            results = pipe.predict([r[0] for r in rendered], **predict_kw)
            if len(results) != len(chunk):
                raise RuntimeError(f"返回 {len(results)} 个结果，期望 {len(chunk)}")
            outs = [(parse_result(r), None) for r in results]
        except Exception as e:  # 整批失败 -> 逐页重试，定位坏页
            log(f"[OCR] 批处理失败({e!r})，逐页重试")
            outs = []
            for (img, _, _) in rendered:
                try:
                    outs.append((parse_result(pipe.predict(img, **predict_kw)[0]), None))
                except Exception as e2:
                    outs.append(([], repr(e2)))
        for pno, (_, w, h), (blocks, err) in zip(chunk, rendered, outs):
            bad = [b for b in blocks if b["bbox"][2] > w * 1.05 or b["bbox"][3] > h * 1.05]
            if bad:
                log(f"[OCR] 警告: 第{pno + 1}页有 {len(bad)} 个块坐标超出图像，可能坐标系不一致")
            save(pno, w, h, blocks, err)
            done += 1
            if err:
                log(f"[OCR] 第{pno + 1}页失败: {err}")
        el = time.time() - t0
        eta = el / done * (len(todo) - done)
        log(f"[OCR] {done}/{len(todo)} 页  已用 {el / 60:.1f}min  预计剩余 {eta / 60:.1f}min")


# --------------------------------------------------------------------------- #
# 字体
# --------------------------------------------------------------------------- #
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
        for p in (cjk_serif, roles["latin_serif"]):
            if p and Path(p).suffix.lower() in (".ttf", ".otf"):
                dst = fdir / Path(p).name
                if not dst.exists():
                    dst.write_bytes(Path(p).read_bytes())
        css = []
        names = []
        for i, p in enumerate((roles["latin_serif"], cjk_serif)):
            if p and Path(p).suffix.lower() in (".ttf", ".otf"):
                css.append(f"@font-face{{font-family:f{i};src:url({Path(p).name})}}")
                names.append(f"f{i}")
        if names:
            self.html_archive = pymupdf.Archive(str(fdir))
            self.html_css = "".join(css)
            self.html_family = ",".join(names)
        else:
            self.html_css = ""

    def for_label(self, label: str) -> Stack:
        if label in TITLE_LABELS:
            return self.heading
        if label in MONO_LABELS:
            return self.mono
        return self.body


# --------------------------------------------------------------------------- #
# 文本清洗
# --------------------------------------------------------------------------- #
def latex_to_text(s: str) -> str:
    for _ in range(4):
        s = re.sub(r"\\(?:mathbf|mathrm|mathit|text|textbf|textit|boldsymbol|operatorname|"
                   r"mathcal|mathbb|bf|rm)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", s)
    for k in sorted(LATEX_SYMBOLS, key=len, reverse=True):
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", LATEX_SYMBOLS[k], s)
    s = re.sub(r"\\(?:left|right|big|Big|bigg)\b\s*", "", s)
    s = re.sub(r"\\[,;:! ]|\\quad|\\qquad", " ", s)

    def sup(m):
        t = m.group(1) if m.group(1) is not None else m.group(2)
        out = t.translate(SUP)
        return out if all(c in "0123456789+-=()ni⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ" for c in out) else (f"^{t}" if len(t) == 1 else f"^({t})")

    def sub(m):
        t = m.group(1) if m.group(1) is not None else m.group(2)
        out = t.translate(SUB)
        return out if all(c in "0123456789+-=()₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎" for c in out) else f"_{t}"

    s = re.sub(r"\^\s*(?:\{([^{}]*)\}|(\w))", sup, s)
    s = re.sub(r"_\s*(?:\{([^{}]*)\}|(\w))", sub, s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def clean_text(t: str, label: str) -> str:
    t = t.replace("\r", "")
    t = htmllib.unescape(t)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    if label in MONO_LABELS:
        t = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", t.strip("\n"))
        return t.replace("\t", "    ")
    t = re.sub(r"<sup>(.*?)</sup>", lambda m: m.group(1).translate(SUP), t, flags=re.S | re.I)
    t = re.sub(r"<sub>(.*?)</sub>", lambda m: m.group(1).translate(SUB), t, flags=re.S | re.I)
    t = re.sub(r"</?(?:b|i|u|strong|em|span|p|div|font)(?:\s[^>]*)?>", "", t, flags=re.I)
    t = re.sub(r"\$\$?([^$\n]{1,300}?)\$\$?", lambda m: latex_to_text(m.group(1)), t)
    t = re.sub(r"\\\((.+?)\\\)", lambda m: latex_to_text(m.group(1)), t)
    if label in TITLE_LABELS:
        t = re.sub(r"^#+\s*", "", t.strip())
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    return t.strip()


def parse_leader(par: str, label: str):
    m = LEADER_RE.match(par.strip())
    if not m:
        return None
    sep = m.group("sep")
    if not (re.search(r"[.·…。．•_\-—]", sep) or label == "content"):
        return None
    return m.group("title").rstrip(), m.group("num")


# --------------------------------------------------------------------------- #
# 版面分析辅助：行投影 / 横线检测
# --------------------------------------------------------------------------- #
def ink_mask(gray: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(gray, (1, 99))
    if hi - lo < 50:
        return np.zeros_like(gray, bool)
    return gray < lo + 0.5 * (hi - lo)


def line_runs(gray: np.ndarray, bbox) -> list[dict]:
    """在块的像素框内做水平投影，返回每一行文字的 y0/y1/x0/x1（页面像素坐标）。"""
    h, w = gray.shape
    x0, y0 = max(int(bbox[0]) - 2, 0), max(int(bbox[1]) - 2, 0)
    x1, y1 = min(int(bbox[2]) + 2, w), min(int(bbox[3]) + 2, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    crop = gray[y0:y1, x0:x1]
    ink = ink_mask(crop)
    rows = ink.sum(1)
    active = rows >= max(2, int(0.002 * (x1 - x0)))  # 短行（如 ");"）每行只有几个像素，阈值不能太高
    runs, start = [], None
    for i, a in enumerate(list(active) + [False]):
        if a and start is None:
            start = i
        elif not a and start is not None:
            runs.append([start, i])
            start = None
    if not runs:
        return []
    hs = [b - a for a, b in runs]
    tol = max(1, int(0.12 * float(np.percentile(hs, 75))))
    merged = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= tol:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    mh = max(b - a for a, b in merged)
    merged = [r for r in merged if (r[1] - r[0]) >= max(0.25 * mh, 3)]  # 过滤斑点噪声
    out = []
    for a, b in merged:
        cols = np.where(ink[a:b].sum(0) >= 1)[0]
        if len(cols) == 0:
            continue
        out.append({"y0": y0 + a, "y1": y0 + b, "x0": x0 + int(cols[0]), "x1": x0 + int(cols[-1]) + 1})
    return out


def detect_rules(gray: np.ndarray, blocks_px: list[list[float]], min_frac: float = 0.12):
    """检测页面上不属于任何块的长横线（页眉线、分隔线），返回像素矩形。"""
    h, w = gray.shape
    ink = ink_mask(gray)
    for x0, y0, x1, y1 in blocks_px:
        ink[max(int(y0) - 1, 0):int(y1) + 2, max(int(x0) - 1, 0):int(x1) + 2] = False
    margin = int(0.015 * h)
    ink[:margin] = False
    ink[h - margin:] = False
    ink[:, :int(0.01 * w)] = False
    ink[:, w - int(0.01 * w):] = False
    cand = np.where(ink.sum(1) >= min_frac * w)[0]
    rules, cur = [], None
    for y in cand:
        row = ink[y]
        d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(s) == 0:
            continue
        k = int(np.argmax(e - s))
        if e[k] - s[k] < min_frac * w:
            continue
        seg = (int(s[k]), int(e[k]))
        if cur and y - cur["y1"] <= 2:
            cur["y1"], cur["x0"], cur["x1"] = y, min(cur["x0"], seg[0]), max(cur["x1"], seg[1])
        else:
            if cur:
                rules.append(cur)
            cur = {"y0": y, "y1": y, "x0": seg[0], "x1": seg[1]}
    if cur:
        rules.append(cur)
    return [(r["x0"], r["y0"], r["x1"], r["y1"] + 1) for r in rules if (r["y1"] - r["y0"] + 1) <= 0.012 * h]


# --------------------------------------------------------------------------- #
# 排版引擎
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def is_word(tok: str) -> bool:
    return len(tok) > 0 and all(33 <= ord(c) <= 126 or 0xa1 <= ord(c) <= 0x24f for c in tok)


def wrap(par: str, stack: Stack, size: float, width: float, indent: float):
    """返回 [tokens, ...]；断行遵守简单禁则（标点不置行首/开括号不置行尾）。"""
    toks = tokenize(par)
    lines, cur, curw, avail = [], [], 0.0, width - indent
    i = 0
    while i < len(toks):
        tok = toks[i]
        w = stack.width(tok, size)
        if tok.isspace():  # 连续空白折叠为单个空格；行首空白丢弃
            if cur and cur[-1] != " ":
                cur.append(" ")
                curw += stack.width(" ", size)
            i += 1
            continue
        if w > avail and not cur and len(tok) > 1:  # 超长单词：拆成单字符
            toks[i:i + 1] = list(tok)
            continue
        if curw + w <= avail + 1e-6 or not cur:
            cur.append(tok)
            curw += w
            i += 1
            continue
        if tok in NO_START and curw + w <= avail + 0.6 * size:  # 标点悬挂
            cur.append(tok)
            curw += w
            i += 1
            continue
        carry = []
        while len(cur) > 1 and cur[-1] in NO_END:
            carry.insert(0, cur.pop())
        while cur and cur[-1].isspace():
            cur.pop()
        lines.append(cur)
        cur, avail = carry, width
        curw = sum(stack.width(t, size) for t in cur)
    while cur and cur[-1].isspace():
        cur.pop()
    if cur or not lines:
        lines.append(cur)
    return lines


def line_width(stack: Stack, toks: list[str], size: float) -> float:
    return sum(stack.width(t, size) for t in toks)


def gap_extras(toks: list[str], extra: float, size: float, cap: float = 0.5):
    """把多余宽度均摊到可拉伸的间隙上；过大则放弃（返回 None）。"""
    cand = [i for i in range(len(toks) - 1) if not (is_word(toks[i]) and is_word(toks[i + 1]))]
    if not cand:
        return None
    per = extra / len(cand)
    if per > cap * size or per < -0.12 * size:
        return None
    g = [0.0] * len(toks)
    for i in cand:
        g[i] = per
    return g


def draw_tokens(tw: pymupdf.TextWriter, stack: Stack, toks: list[str], x: float, base: float,
                size: float, gaps: list[float] | None = None) -> float:
    buf_face, buf, bx, cx = None, [], x, x

    def flush():
        nonlocal buf_face, buf
        if buf and buf_face is not None:
            tw.append((bx, base), "".join(buf), font=buf_face.font, fontsize=size)
        buf, buf_face = [], None

    for i, tok in enumerate(toks):
        for face, seg in stack.runs(tok):
            if face is not buf_face:
                flush()
                buf_face, bx = face, cx
            buf.append(seg)
            cx += face_width(face, seg, size)
        if gaps and gaps[i]:
            flush()
            cx += gaps[i]
    flush()
    return cx


def face_width(face: Face, text: str, size: float) -> float:
    return sum(face.adv(c) for c in text) * size


def center_to_base(center: float, size: float, cjk: bool) -> float:
    """版心中线 -> 基线（经验常数：宋体字面中心在基线上方约 0.36em，纯拉丁约 0.28em）。"""
    return center + (0.36 if cjk else 0.28) * size


class TextLayout:
    """单个文字块的排版结果 = 一组可绘制的行。"""

    def __init__(self):
        self.lines: list[dict] = []  # dict(toks,x,base,size,gaps,leader=None|(x0,x1,unit,num))


def layout_text_block(text: str, label: str, bbox, runs, stack: Stack, args) -> TextLayout:
    x0, y0, x1, y1 = bbox
    W, H = x1 - x0, y1 - y0
    lay = TextLayout()
    code = label in MONO_LABELS
    if code:
        pars = text.split("\n")
        while pars and not pars[-1].strip():
            pars.pop()
    else:
        pars = [p.strip() for p in text.split("\n") if p.strip()]
    if not pars:
        return lay
    n = len(runs)

    # ---------- A. 逐行对应模式：段落数 == 原图行数（目录、代码、单行标题、脚注列表）----------
    if n and len(pars) == n:
        leaders = [parse_leader(p, label) if not code else None for p in pars]
        s_h = [(r["y1"] - r["y0"]) / 0.93 for r in runs]
        med_h = statistics.median(s_h)
        for p, ld, r in zip(pars, leaders, runs):
            if code:
                p = p.lstrip()  # 缩进已体现在 r["x0"]
            rw = r["x1"] - r["x0"]
            if ld:
                need = stack.width(ld[0] + " " + ld[1], 1.0) + 0.8
                size = min(med_h, rw / need)
            else:
                size = min(med_h, rw / max(stack.width(p, 1.0), 1e-6))
            size = max(size, 2.0)
            cjk = has_cjk(p)
            base = center_to_base((r["y0"] + r["y1"]) / 2, size, cjk)
            if ld:
                title, num = ld
                dot_adv = stack.width(".", size)
                unit = "." if dot_adv >= 0.4 * size else ". "
                lay.lines.append({"toks": tokenize(title), "x": r["x0"], "base": base, "size": size,
                                  "gaps": None, "leader": (r["x1"], unit, num)})
                continue
            toks = tokenize(p)
            nat = line_width(stack, toks, size)
            gaps, x = None, r["x0"]
            if not code:
                extra = rw - nat
                gaps = gap_extras(toks, extra, size, cap=0.4) if extra > 0 else None
                if gaps is None and extra > 0:
                    x = r["x0"] + extra / 2 if abs((r["x0"] + r["x1"]) / 2 - (x0 + x1) / 2) < 0.04 * W else r["x0"]
            lay.lines.append({"toks": toks, "x": x, "base": base, "size": size, "gaps": gaps, "leader": None})
        return lay

    # ---------- B. 流式模式：自动换行 + 两端对齐 ----------
    if n:
        s0 = statistics.median([(r["y1"] - r["y0"]) / 0.93 for r in runs])
    else:
        s0 = max(min(H * 0.8, 14.0), 4.0)
    n_target = n if n else max(1, int(H // (s0 * 1.4)))

    # 首行缩进：第一行相对其余行内缩
    indent = 0.0
    if n >= 3:
        d = runs[0]["x0"] - statistics.median(r["x0"] for r in runs[1:])
        if d > 0.6 * s0:
            indent = d

    def do_wrap(size):
        out = []
        if code:  # 代码保持原行结构与空白，不自动换行
            return [(tokenize(p), True, False) for p in pars]
        for pi, p in enumerate(pars):
            ls = wrap(p, stack, size, W, indent if (indent and not code) else 0.0)
            for li, toks in enumerate(ls):
                out.append((toks, li == len(ls) - 1, li == 0 and bool(indent) and not code))
        return out

    chosen, size = None, s0
    s = s0 * 1.12
    while s >= s0 * 0.7:
        ls = do_wrap(s)
        too_wide = code and max(line_width(stack, t, s) for t, _, _ in ls) > W * 1.02
        if len(ls) <= n_target and not too_wide:
            chosen, size = ls, s
            break
        s *= 0.98
    if chosen is None:  # 行数估计不可信：按块高度适配
        s = s0
        while s > 3.0:
            ls = do_wrap(s)
            if len(ls) * s * 1.25 <= H * 1.02:
                break
            s *= 0.97
        chosen, size = do_wrap(s), s
    m = len(chosen)

    # 原图是否两端对齐：非末行右边界大多贴近块右边界
    justified = False
    if label in JUSTIFY_LABELS and n >= 2:
        hit = sum(1 for r in runs[:-1] if x1 - r["x1"] <= 0.02 * W + 2)
        justified = hit >= max(1, 0.6 * (n - 1))
    # 基线：行数一致时贴合原图行位置（线性拟合抑制抖动），否则等距
    cjk = has_cjk(text)
    if n >= 2 and m >= 2:
        cs = np.array([(r["y0"] + r["y1"]) / 2 for r in runs])
        k, b = np.polyfit(np.arange(n), cs, 1)
        pitch = float(k)
        c0 = float(b)
    elif n == 1:
        pitch, c0 = size * 1.3, (runs[0]["y0"] + runs[0]["y1"]) / 2
    else:
        pitch = H / max(m, 1)
        c0 = y0 + pitch / 2
    for i, (toks, last, first_ind) in enumerate(chosen):
        ind = indent if first_ind else 0.0
        base = center_to_base(c0 + i * pitch, size, cjk)
        gaps = None
        if justified and not last:
            gaps = gap_extras(toks, (W - ind) - line_width(stack, toks, size), size)
        lay.lines.append({"toks": toks, "x": x0 + ind, "base": base, "size": size, "gaps": gaps, "leader": None})
    return lay


def draw_layout(tw: pymupdf.TextWriter, lay: TextLayout, stack: Stack) -> None:
    for ln in lay.lines:
        end = draw_tokens(tw, stack, ln["toks"], ln["x"], ln["base"], ln["size"], ln["gaps"])
        if ln["leader"]:
            x_right, unit, num = ln["leader"]
            size = ln["size"]
            nw = stack.width(num, size)
            nx = x_right - nw
            draw_tokens(tw, stack, [num], nx, ln["base"], size)
            step = max(stack.width(".", size), 0.34 * size)
            start, stop = end + 0.5 * size, nx - 0.4 * size
            k = int((stop - start) // step)
            for j in range(max(k, 0)):  # 以右端为基准，使各行点线竖向对齐
                draw_tokens(tw, stack, ["."], stop - (j + 1) * step, ln["base"], size)


# --------------------------------------------------------------------------- #
# 阶段 2：重建
# --------------------------------------------------------------------------- #
def table_to_html_ok(text: str) -> bool:
    return "<table" in text.lower() and "</table>" in text.lower()


def build_page(out: pymupdf.Document, src: pymupdf.Document, pno: int, rec: dict | None,
               fonts: Fonts, args, stats: dict):
    spage = src[pno]
    pw, ph = spage.rect.width, spage.rect.height
    opage = out.new_page(width=pw, height=ph)
    if not rec or rec.get("error") or not rec.get("blocks"):
        opage.show_pdf_page(opage.rect, src, pno)  # 没有 OCR 结果：保留原扫描页，宁可不好看也不丢内容
        stats["fallback"].append(pno + 1)
        return opage, []
    iw, ih = rec["img_w"], rec["img_h"]
    sx, sy = pw / iw, ph / ih
    gray = render_gray(spage, rec["dpi"])
    fx, fy = gray.shape[1] / iw, gray.shape[0] / ih  # 通常为 1

    def to_gray_px(b):
        return [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]

    blocks = rec["blocks"]
    # 1) 横线
    for (rx0, ry0, rx1, ry1) in detect_rules(gray, [to_gray_px(b["bbox"]) for b in blocks]):
        r = pymupdf.Rect(rx0 / fx * sx, ry0 / fy * sy, rx1 / fx * sx, max(ry1 / fy * sy, ry0 / fy * sy + 0.4))
        opage.draw_rect(r, color=None, fill=(0, 0, 0))
    # 2) 逐块
    tw = pymupdf.TextWriter(opage.rect)
    crop_dpi = None
    placed_titles = []
    for b in blocks:
        label = b["label"]
        bx0, by0, bx1, by1 = b["bbox"]
        rect_pt = pymupdf.Rect(bx0 * sx, by0 * sy, bx1 * sx, by1 * sy) & opage.rect
        if rect_pt.is_empty or rect_pt.width < 1 or rect_pt.height < 1:
            continue
        raw = b["text"] or ""
        as_image = label in IMAGE_LABELS or (not raw.strip() and label != "table")
        if label == "table":
            ok = False
            if table_to_html_ok(raw) and args.table == "html":
                ok = insert_table(opage, rect_pt, raw, gray, to_gray_px(b["bbox"]), sx, fonts)
            as_image = not ok
        if as_image:
            if crop_dpi is None:
                crop_dpi = native_dpi(spage)
            insert_crop(opage, spage, rect_pt, crop_dpi, args.image_quality)
            stats["images"] += 1
        elif label != "table":
            text = clean_text(raw, label)
            if not text:
                continue
            runs_px = line_runs(gray, to_gray_px(b["bbox"]))
            # 像素 -> pt
            runs = [{"x0": r["x0"] / fx * sx, "x1": r["x1"] / fx * sx,
                     "y0": r["y0"] / fy * sy, "y1": r["y1"] / fy * sy} for r in runs_px]
            stack = fonts.for_label(label)
            lay = layout_text_block(text, label, (rect_pt.x0, rect_pt.y0, rect_pt.x1, rect_pt.y1),
                                    runs, stack, args)
            draw_layout(tw, lay, stack)
            stats["text_blocks"] += 1
            if label in TITLE_LABELS:
                placed_titles.append({"label": label, "text": re.sub(r"\s+", " ", text), "h": rect_pt.height})
        if args.debug_boxes:
            opage.draw_rect(rect_pt, color=(1, 0, 0) if as_image else (0, 0.4, 1), width=0.5)
            opage.insert_text((rect_pt.x0, max(rect_pt.y0 - 1, 6)), label, fontsize=5, color=(1, 0, 0))
    tw.write_text(opage)
    return opage, placed_titles


def native_dpi(page: pymupdf.Page) -> float:
    try:
        imgs = page.get_images(full=True)
        if imgs:
            return float(min(max(imgs[0][2] / page.rect.width * 72, 100), 300))
    except Exception:
        pass
    return 150.0


def insert_crop(opage: pymupdf.Page, spage: pymupdf.Page, rect: pymupdf.Rect, dpi: float, quality: int):
    pm = spage.get_pixmap(dpi=int(round(dpi)), clip=rect, colorspace=pymupdf.csRGB)
    arr = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3].astype(np.int16)
    if np.abs(arr[:, :, 0] - arr[:, :, 1]).max() < 24 and np.abs(arr[:, :, 1] - arr[:, :, 2]).max() < 24:
        pm = pymupdf.Pixmap(pymupdf.csGRAY, pm)  # 灰度扫描件：存灰度，体积更小
    opage.insert_image(rect, stream=pm.tobytes("jpg", jpg_quality=quality))


def insert_table(opage, rect, raw, gray, bbox_px, sx, fonts: Fonts) -> bool:
    runs = line_runs(gray, bbox_px)
    em = statistics.median([(r["y1"] - r["y0"]) for r in runs]) / 0.93 * sx if runs else 9.0
    em = min(max(em, 5.0), 14.0)
    css = (fonts.html_css +
           f"table{{border-collapse:collapse;width:100%;font-family:{fonts.html_family};font-size:{em:.1f}pt}}"
           "td,th{border:0.5pt solid #000;padding:1pt 2pt;vertical-align:middle}")
    try:
        spare, scale = opage.insert_htmlbox(rect, raw, css=css, archive=fonts.html_archive, scale_low=0.35)
        return spare >= 0
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# 书签
# --------------------------------------------------------------------------- #
def sanitize_toc(toc: list[list]) -> list[list]:
    out, prev = [], 0
    for lvl, title, pg, *rest in toc:
        lvl = max(1, min(int(lvl), prev + 1))
        out.append([lvl, title, pg] + rest)
        prev = lvl
    return out


def level_by_numbering(title: str):
    t = title.strip()
    if re.match(r"^第\s*[一二三四五六七八九十百零\d]+\s*[章部篇]", t) or re.match(r"^(?:chapter|part)\s+\w+", t, re.I):
        return 1
    if re.match(r"^\d+\.\d+\.\d+", t):
        return 3
    if re.match(r"^\d+\.\d+", t):
        return 2
    if re.match(r"^\d+[\s.、]", t):
        return 1
    return None


def auto_outline(titles: list[tuple[int, dict]]) -> list[list]:
    sizes = sorted({round(t["h"] / 2) * 2 for _, t in titles}, reverse=True)
    toc = []
    for pg, t in titles:
        if len(t["text"]) > 80 or not t["text"]:
            continue
        lvl = 1 if t["label"] == "doc_title" else level_by_numbering(t["text"])
        if lvl is None:
            lvl = min(3, sizes.index(round(t["h"] / 2) * 2) + 1)
        toc.append([lvl, t["text"], pg])
    return sanitize_toc(toc)


def migrate_toc(src: pymupdf.Document, page_map: dict[int, int]) -> list[list]:
    toc = []
    for lvl, title, pg, *rest in src.get_toc(simple=False):
        if pg - 1 in page_map:
            entry = [lvl, title, page_map[pg - 1] + 1]
            toc.append(entry)
    return sanitize_toc(toc)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_build(src: pymupdf.Document, pages: list[int], work: Path, out_path: Path, args) -> None:
    fonts = Fonts(args, work)
    out = pymupdf.open()
    stats = {"fallback": [], "images": 0, "text_blocks": 0}
    page_map: dict[int, int] = {}
    titles: list[tuple[int, dict]] = []
    t0 = time.time()
    for k, pno in enumerate(pages):
        cp = page_cache_path(work, pno)
        rec = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else None
        try:
            _, ts = build_page(out, src, pno, rec, fonts, args, stats)
        except Exception as e:  # 单页排版失败不应中断整本书
            log(f"[重建] 第{pno + 1}页排版出错({e!r})，保留原扫描页")
            if out.page_count > k:
                out.delete_page(k)
            p = out.new_page(width=src[pno].rect.width, height=src[pno].rect.height)
            p.show_pdf_page(p.rect, src, pno)
            stats["fallback"].append(pno + 1)
            ts = []
        page_map[pno] = k
        titles += [(k + 1, t) for t in ts]
        if (k + 1) % 20 == 0 or k + 1 == len(pages):
            log(f"[重建] {k + 1}/{len(pages)} 页  {time.time() - t0:.0f}s")

    # 书签
    toc = [] if args.no_outline else migrate_toc(src, page_map)
    if toc:
        log(f"[书签] 迁移原书签 {len(toc)} 条")
    elif not args.no_outline and titles:
        toc = auto_outline(titles)
        log(f"[书签] 原文件无书签，由标题块自动生成 {len(toc)} 条")
    if toc:
        out.set_toc(toc)
    md = {k: v for k, v in (src.metadata or {}).items() if v and k in
          ("title", "author", "subject", "keywords")}
    md["producer"] = "scanner2pdf (PaddleOCR-VL)"
    out.set_metadata(md)

    log("[输出] 嵌入字体子集化并保存 ...")
    try:
        out.subset_fonts()
    except Exception as e:
        log(f"[输出] 字体子集化失败({e})，文件可能偏大")
    out.save(str(out_path), garbage=4, deflate=True)
    miss = {}
    for st in (fonts.body, fonts.heading, fonts.mono):
        miss.update(st.missing)
    if miss:
        log(f"[注意] 字体中缺少 {len(miss)} 个字符（已跳过，可用 --cjk-serif-font 换字体）: "
            f"{''.join(list(miss)[:40])}")
    log(f"[完成] {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB, {out.page_count} 页, "
        f"文字块 {stats['text_blocks']}, 贴图 {stats['images']})")
    if stats["fallback"]:
        log(f"[注意] {len(stats['fallback'])} 页无 OCR 结果/排版失败，保留了原扫描图: "
            f"{stats['fallback'][:30]}{' ...' if len(stats['fallback']) > 30 else ''}")


def main():
    ap = argparse.ArgumentParser(description="扫描版 PDF -> 文字高清版 PDF（PaddleOCR-VL）",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="扫描版 PDF")
    ap.add_argument("-o", "--output", help="输出 PDF（默认 <输入名>_hd.pdf）")
    ap.add_argument("--pages", help="页码范围，如 1-20,35,40-（默认全部）")
    ap.add_argument("--stage", choices=["all", "ocr", "build"], default="all")
    ap.add_argument("--work-dir", help="缓存目录（默认 <输出名>_work）")
    ap.add_argument("--force", action="store_true", help="忽略缓存，重新 OCR")
    g = ap.add_argument_group("OCR")
    g.add_argument("--pipeline-version", default="v1.8", help="PaddleOCRVL pipeline_version")
    g.add_argument("--dpi", type=int, default=144, help="送入 OCR 的渲染 DPI")
    g.add_argument("--batch-size", type=int, default=4)
    g.add_argument("--device", help="如 gpu:0 / cpu")
    g.add_argument("--backend", help="VLM 后端，如 vllm-server / sglang-server（默认本地原生）")
    g.add_argument("--server-url", help="VLM 服务地址，如 http://127.0.0.1:8118/v1")
    r = ap.add_argument_group("重建")
    r.add_argument("--cjk-serif-font", help="正文中文字体文件（默认自动查找 华文宋体/宋体/思源宋体）")
    r.add_argument("--cjk-sans-font", help="标题中文字体文件（默认自动查找 黑体/微软雅黑/思源黑体）")
    r.add_argument("--table", choices=["html", "image"], default="html", help="表格：重建为真表格 / 原图裁切")
    r.add_argument("--image-quality", type=int, default=90, help="裁切贴图的 JPEG 质量")
    r.add_argument("--no-outline", action="store_true", help="不写书签")
    r.add_argument("--debug-boxes", action="store_true", help="在输出上画出每个块的框和类型，便于调试")
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        sys.exit(f"找不到输入文件: {inp}")
    out_path = Path(args.output) if args.output else inp.with_name(inp.stem + "_hd.pdf")
    work = Path(args.work_dir) if args.work_dir else out_path.with_name(out_path.stem + "_work")
    work.mkdir(parents=True, exist_ok=True)

    src = pymupdf.open(str(inp))
    pages = parse_pages(args.pages, src.page_count)
    if not pages:
        sys.exit("没有可处理的页")
    log(f"[开始] {inp.name}: 共 {src.page_count} 页，本次处理 {len(pages)} 页；缓存目录 {work}")
    if args.stage in ("all", "ocr"):
        run_ocr(src, pages, work, args)
    if args.stage in ("all", "build"):
        run_build(src, pages, work, out_path, args)


if __name__ == "__main__":
    main()
