"""扫描页图像分析、横线检测与原图裁切。"""
from __future__ import annotations

import numpy as np
import pymupdf


def render_gray(page: pymupdf.Page, dpi: float) -> np.ndarray:
    pm = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, 0]


def page_ink_ref(gray: np.ndarray) -> tuple[float, float] | None:
    """整页的 (墨色, 纸色) 参考值；整页反差不足时返回 None。"""
    lo, hi = np.percentile(gray, (1, 99))
    return (float(lo), float(hi)) if hi - lo >= 50 else None


def ink_mask(gray: np.ndarray, ref: tuple[float, float] | None = None) -> np.ndarray:
    """块内自适应阈值。块内墨迹占比低于 1%（如只有一两个字）时局部分位数失效，改用整页参考值。"""
    lo, hi = np.percentile(gray, (1, 99))
    if hi - lo < 50:
        if ref is None:
            return np.zeros_like(gray, bool)
        mask = gray < ref[0] + 0.5 * (ref[1] - ref[0])
        # 整块被底纹/阴影染深时整页阈值会全判为墨：此时放弃
        return mask if mask.mean() <= 0.5 else np.zeros_like(gray, bool)
    return gray < lo + 0.5 * (hi - lo)


def strip_rules(gray: np.ndarray, frac: float = 0.6) -> np.ndarray:
    """抹掉贯穿区域的长横/竖线（表格边框），避免它们把所有文字行连成一个 run。"""
    ink = ink_mask(gray)
    out = gray.copy()
    h, w = gray.shape
    out[:, ink.sum(0) >= frac * h] = 255
    out[ink.sum(1) >= frac * w, :] = 255
    return out


def line_runs(gray: np.ndarray, bbox, ref: tuple[float, float] | None = None) -> list[dict]:
    """在块的像素框内做水平投影，返回每一行文字的 y0/y1/x0/x1（页面像素坐标）。"""
    h, w = gray.shape
    x0, y0 = max(int(bbox[0]) - 2, 0), max(int(bbox[1]) - 2, 0)
    x1, y1 = min(int(bbox[2]) + 2, w), min(int(bbox[3]) + 2, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    crop = gray[y0:y1, x0:x1]
    ink = ink_mask(crop, ref)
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
    # 只合并同一行内部的细小断裂；扫描正文的相邻行间隙也可能只有几像素，
    # 按行高的较大比例合并会把整段文字误认成一行。
    tol = max(1, int(0.03 * float(np.percentile(hs, 75))))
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


def native_dpi(page: pymupdf.Page) -> float:
    try:
        imgs = page.get_images(full=True)
        if imgs:
            # 取面积最大的图（扫描底图，而非小 logo）；用长边比长边，不受 /Rotate 影响
            iw, ih = max(((im[2], im[3]) for im in imgs), key=lambda s: s[0] * s[1])
            box = page.cropbox
            return float(min(max(max(iw, ih) / max(box.width, box.height) * 72, 100), 300))
    except Exception:
        pass
    return 150.0


def insert_crop(opage: pymupdf.Page, spage: pymupdf.Page, rect: pymupdf.Rect, dpi: float, quality: int):
    pm = spage.get_pixmap(dpi=int(round(dpi)), clip=rect, colorspace=pymupdf.csRGB)
    arr = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3].astype(np.int16)
    if np.abs(arr[:, :, 0] - arr[:, :, 1]).max() < 24 and np.abs(arr[:, :, 1] - arr[:, :, 2]).max() < 24:
        pm = pymupdf.Pixmap(pymupdf.csGRAY, pm)  # 灰度扫描件：存灰度，体积更小
    opage.insert_image(rect, stream=pm.tobytes("jpg", jpg_quality=quality))
