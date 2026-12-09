"""文字分词、换行、行位置拟合与矢量绘制。"""
from __future__ import annotations

import re
import statistics

import numpy as np
import pymupdf

from .constants import JUSTIFY_LABELS, MONO_LABELS
from .fonts import Face, Stack
from .text import has_cjk, parse_leader

NO_START = set("，。、；：？！）】》〉」』”’…—·%,.;:?!)]}>")
NO_END = set("（【《〈「『“‘([{<")
TOKEN_RE = re.compile(r"[!-~\u00a1-\u024f]+|\s+|.", re.S)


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


def _split_content_runs(runs: list[dict]) -> list[dict]:
    """拆分投影粘连的目录行；只有明显高于正常行高的 run 才拆分。"""
    if not runs:
        return []
    typical = statistics.median(r["y1"] - r["y0"] for r in runs)
    if typical <= 0:
        return runs
    out = []
    for r in runs:
        h = r["y1"] - r["y0"]
        parts = max(1, round(h / typical)) if h > 1.55 * typical else 1
        if parts == 1:
            out.append(r)
            continue
        for j in range(parts):
            q = dict(r)
            q["y0"] = r["y0"] + j * h / parts
            q["y1"] = r["y0"] + (j + 1) * h / parts
            out.append(q)
    return out


def _resample_runs(runs: list[dict], count: int) -> list[dict]:
    """行数仍有少量出入时，按阅读顺序插值，避免目录项被丢弃或重叠。"""
    if len(runs) == count:
        return runs
    if not runs or count < 1:
        return []
    if count == 1:
        return [runs[0]]
    # ink_x1（目录说明行的墨迹右端）也要插值，丢了它说明行会被当成撑满到页码右边界
    keys = ("x0", "x1", "y0", "y1") + (("ink_x1",) if all("ink_x1" in r for r in runs) else ())
    out = []
    for i in range(count):
        pos = i * (len(runs) - 1) / (count - 1)
        a = int(pos)
        b = min(a + 1, len(runs) - 1)
        t = pos - a
        out.append({k: runs[a][k] * (1 - t) + runs[b][k] * t for k in keys})
    return out


def _alloc_lines(est: list[int], free: int) -> list[int] | None:
    """把 free 行分给说明段（est>0 的项），按估计行数比例、每段至少 1 行；目录项（est=0）记 0。
    分不下（行数不够或没有说明段）时返回 None，退回估算折行。"""
    idx = [i for i, e in enumerate(est) if e > 0]
    if not idx or free < len(idx):
        return None
    total = sum(est[i] for i in idx)
    raw = {i: est[i] * free / total for i in idx}
    alloc = {i: max(1, int(raw[i])) for i in idx}
    # 最大余数法补齐/削减到恰好 free 行
    while sum(alloc.values()) < free:
        i = max(idx, key=lambda j: raw[j] - alloc[j])
        alloc[i] += 1
    while sum(alloc.values()) > free:
        i = max((j for j in idx if alloc[j] > 1), key=lambda j: alloc[j] - raw[j], default=None)
        if i is None:
            return None
        alloc[i] -= 1
    return [alloc.get(i, 0) for i in range(len(est))]


def split_by_widths(par: str, stack: Stack, widths: list[float]) -> list[str]:
    """把一段文字切成 len(widths) 行，每行占的文字宽度与原图该行墨迹宽度成比例（同字号下即断行位置一致）。
    行首标点挂到上一行末尾。"""
    toks = tokenize(par)
    if len(widths) <= 1 or not toks:
        return [par]
    tw = [stack.width(t, 1.0) for t in toks]
    total_t = sum(tw)
    total_w = sum(max(w, 1e-6) for w in widths)
    lines, cur, acc, cum, j = [], [], 0.0, 0.0, 0
    target = max(widths[0], 1e-6) / total_w * total_t
    for t, w in zip(toks, tw):
        if (j < len(widths) - 1 and cur and acc + w / 2 > target
                and t not in NO_START and not t.isspace()):
            lines.append("".join(cur).strip())
            cur = []
            j += 1
            cum += max(widths[j - 1], 1e-6)
            target = (cum + max(widths[j], 1e-6)) / total_w * total_t
        cur.append(t)
        acc += w
    lines.append("".join(cur).strip())
    return [ln for ln in lines if ln]  # 行数不足时交给后面的 _resample_runs 兜底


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
    para_last: set[int] = set()
    if label == "content" and n:
        # 目录 OCR 的一个说明段可能对应多条图像行；目录项则固定占一行。
        # 先展开说明段并拆分粘连行，才能复用下面的逐行排版和引导点绘制。
        content_leaders = [parse_leader(p, label) for p in pars]
        if any(content_leaders):
            content_runs = _split_content_runs(runs)
            size_guess = statistics.median(
                (r["y1"] - r["y0"]) / 0.93 for r in content_runs) * 1.05
            plain_est = [len(wrap(p, stack, size_guess, W, 0.0)) if not ld else 0
                         for p, ld in zip(pars, content_leaders)]
            alloc = _alloc_lines(plain_est, len(content_runs) - sum(1 for ld in content_leaders if ld))
            expanded = []
            if alloc is not None:
                # 原图行数已知：说明段占的行 = 总行数 - 目录项行数。按原图各行墨迹宽度比例切分文字，
                # 断行位置与原图一致（估算字号折行常差一行，会让整块行对应错位）
                k = 0
                for p, ld, m in zip(pars, content_leaders, alloc):
                    if ld:
                        expanded.append(p)
                        k += 1
                    else:
                        widths = [r.get("ink_x1", r["x1"]) - r["x0"] for r in content_runs[k:k + m]]
                        expanded.extend(split_by_widths(p, stack, widths))
                        para_last.add(len(expanded) - 1)  # 段末行不两端对齐
                        k += m
            else:
                for p, ld in zip(pars, content_leaders):
                    if ld:
                        expanded.append(p)
                    else:
                        expanded.extend("".join(t) for t in wrap(p, stack, size_guess, W, 0.0))
            pars = expanded
            runs = _resample_runs(content_runs, len(pars))
            n = len(runs)
    if code and n:
        # 空行在原图里没有墨迹 run；非空行数与 run 数一致时丢掉空行，走逐行对应，位置完全取自原图
        nonblank = [p for p in pars if p.strip()]
        if len(nonblank) == n:
            pars = nonblank

    # 单个 run 也可能是被投影粘连的多行正文。若按它的宽度 fitting
    # 会得到远小于其高度的字号，则不能走“一段对应一行”模式。
    if n == 1 and len(pars) == 1:
        r = runs[0]
        run_size = (r["y1"] - r["y0"]) / 0.93
        fit_size = (r["x1"] - r["x0"]) / max(stack.width(pars[0], 1.0), 1e-6)
        if fit_size < 0.5 * run_size and H > 1.5 * max(fit_size, 1.0):
            runs = []
            n = 0

    # ---------- A. 逐行对应模式：段落数 == 原图行数（目录、代码、单行标题、脚注列表）----------
    if n and len(pars) == n:
        leaders = [parse_leader(p, label) if not code else None for p in pars]
        s_h = [(r["y1"] - r["y0"]) / 0.93 for r in runs]
        med_h = statistics.median(s_h)
        leader_right = None
        if label == "content":
            edges = [r["x1"] for ld, r in zip(leaders, runs) if ld]
            if edges:
                # 扫描右边界有噪声/轻微透视，页码必须共用一条竖直右边界。
                leader_right = statistics.median(edges)
        for li, (p, ld, r) in enumerate(zip(pars, leaders, runs)):
            if code:
                p = p.lstrip()  # 缩进已体现在 r["x0"]
            rw = r["x1"] - r["x0"]
            right = leader_right if ld and leader_right is not None else r["x1"]
            if ld:
                rw = right - r["x0"]
                need = stack.width(ld[0] + " " + ld[1], 1.0) + 0.8
                size = min(med_h, rw / need)
            else:
                if label == "content":  # 目录块里的说明行：x1 已被统一成页码右边界，改用原图墨迹右端
                    rw = r.get("ink_x1", r["x1"]) - r["x0"]
                size = min(med_h, rw / max(stack.width(p, 1.0), 1e-6))
            size = max(size, 2.0)
            cjk = has_cjk(p)
            base = center_to_base((r["y0"] + r["y1"]) / 2, size, cjk)
            if ld:
                title, num = ld
                dot_adv = stack.width(".", size)
                unit = "." if dot_adv >= 0.4 * size else ". "
                lay.lines.append({"toks": tokenize(title), "x": r["x0"], "base": base, "size": size,
                                  "gaps": None, "leader": (right, unit, num)})
                continue
            toks = tokenize(p)
            nat = line_width(stack, toks, size)
            gaps, x = None, r["x0"]
            if not code and li not in para_last:
                extra = rw - nat
                gaps = gap_extras(toks, extra, size, cap=0.4) if extra > 0 else None
                if gaps is None and extra > 0:
                    x = r["x0"] + extra / 2 if abs((r["x0"] + r["x1"]) / 2 - (x0 + x1) / 2) < 0.04 * W else r["x0"]
            lay.lines.append({"toks": toks, "x": x, "base": base, "size": size, "gaps": gaps, "leader": None})
        return lay

    # ---------- B. 流式模式：自动换行 + 两端对齐 ----------
    if label == "content":
        # 流式模式里没有页码列：x1 换回原图墨迹右端，否则字号估计偏大、且必被判为两端对齐
        runs = [dict(r, x1=r.get("ink_x1", r["x1"])) for r in runs]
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
    if n >= 2 and not code:
        # 墨迹总宽 / 文字总宽 = 原图实际字号（缩进处无墨迹，自然扣除）。只靠行高上限往下试时，
        # 末行偏短的段落会被排成更大的字号“恰好”塞满同样行数
        tw1 = sum(stack.width(p, 1.0) for p in pars)
        if tw1 > 0:
            s_ink = sum(r["x1"] - r["x0"] for r in runs) / tw1
            if s0 * 0.7 < s_ink * 1.02 < s:
                s = s_ink * 1.02
    while s >= s0 * 0.7:
        ls = do_wrap(s)
        too_wide = code and max(line_width(stack, t, s) for t, _, _ in ls) > W * 1.02
        if len(ls) <= n_target and not too_wide:
            chosen, size = ls, s
            break
        s *= 0.98
    if chosen is None:  # 行数估计不可信：按块高度适配
        s = s0
        if code:  # 代码不换行，行宽与字号成正比：起始字号先按最长行封顶，避免画出块边界
            w1 = max(line_width(stack, t, 1.0) for t, _, _ in do_wrap(1.0))
            if w1 > 0:
                s = min(s, W * 1.02 / w1)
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
    # 基线：排出的行数不多于原图行数时贴合原图行位置（线性拟合抑制抖动），否则在块内等距，避免外推出块
    cjk = has_cjk(text)
    if n >= 2 and 2 <= m <= n:
        cs = np.array([(r["y0"] + r["y1"]) / 2 for r in runs])
        k, b = np.polyfit(np.arange(n), cs, 1)
        pitch = float(k)
        c0 = float(b)
    elif n == 1 and m == 1:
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
