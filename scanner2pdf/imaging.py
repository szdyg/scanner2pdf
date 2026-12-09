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


def estimate_skew(ink: np.ndarray, max_deg: float = 3.0, step: float = 0.1) -> float:
    """估计块内文字行的倾斜（返回 tan，向右下倾为正）：在 ±max_deg 内找使水平投影最集中的剪切角。
    窄块/墨迹太少时估计不可靠，返回 0；提升不明显时也视为不倾斜，保持原行为。"""
    if ink.shape[1] < 200:
        return 0.0
    ys, xs = np.nonzero(ink)
    if len(ys) < 300:
        return 0.0
    if len(ys) > 60000:
        idx = np.random.default_rng(0).choice(len(ys), 60000, replace=False)
        ys, xs = ys[idx], xs[idx]
    ys = ys.astype(np.float64)
    xs = xs.astype(np.float64)

    def score(t: float) -> float:
        yy = np.round(ys - xs * t).astype(np.int64)
        return float(np.square(np.bincount(yy - yy.min()).astype(np.float64)).sum())

    base = score(0.0)
    best_t, best = 0.0, base
    for deg in np.arange(-max_deg, max_deg + 1e-9, step):
        t = float(np.tan(np.radians(deg)))
        s = score(t)
        if s > best:
            best_t, best = t, s
    return best_t if best > base * 1.05 else 0.0


def line_runs(gray: np.ndarray, bbox, ref: tuple[float, float] | None = None) -> list[dict]:
    """在块的像素框内做水平投影，返回每一行文字的 y0/y1/x0/x1（页面像素坐标）。
    扫描倾斜时先按估计的倾角剪切再投影，否则一整行的倾斜落差会被算进行高（字号偏大、行粘连）；
    返回的 y0/y1 是该行在其水平中点处的位置。"""
    h, w = gray.shape
    x0, y0 = max(int(bbox[0]) - 2, 0), max(int(bbox[1]) - 2, 0)
    x1, y1 = min(int(bbox[2]) + 2, w), min(int(bbox[3]) + 2, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    crop = gray[y0:y1, x0:x1]
    ink = ink_mask(crop, ref)
    t = estimate_skew(ink)
    if not t:
        out = []
        for a, b in _group_rows(ink.sum(1), x1 - x0):
            cols = np.where(ink[a:b].sum(0) >= 1)[0]
            if len(cols) == 0:
                continue
            out.append({"y0": y0 + a, "y1": y0 + b, "x0": x0 + int(cols[0]), "x1": x0 + int(cols[-1]) + 1})
        return out
    # 剪切坐标：yy = y - x*t（即该墨点所在行在 x=0 处的高度）
    ys, xs = np.nonzero(ink)
    yy = np.round(ys - xs * t).astype(np.int64)
    off = int(yy.min())
    yy -= off
    yc = ink.shape[0] / 2
    out = []
    for a, b in _group_rows(np.bincount(yy), x1 - x0):
        sel = xs[(yy >= a) & (yy < b)]
        if len(sel) == 0:
            continue
        cx0, cx1 = int(sel.min()), int(sel.max()) + 1
        dy = (cx0 + cx1) / 2 * t + off  # 换回该行水平中点处的实际高度
        # 倾斜同时让越靠下的行越偏左：以块中心为轴把行的左右端转正，左缩进/右边界才会对齐
        dx = ((a + b) / 2 + dy - yc) * t
        out.append({"y0": y0 + a + dy, "y1": y0 + b + dy, "x0": x0 + cx0 + dx, "x1": x0 + cx1 + dx})
    return out


def _group_rows(rows: np.ndarray, width: int) -> list[list[int]]:
    """投影 -> 文字行区间 [a, b)：合并行内细小断裂，过滤斑点噪声。"""
    active = rows >= max(2, int(0.002 * width))  # 短行（如 ");"）每行只有几个像素，阈值不能太高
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
    return [r for r in merged if (r[1] - r[0]) >= max(0.25 * mh, 3)]  # 过滤斑点噪声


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


def detect_shading(gray: np.ndarray, exclude_px: list[list[float]], dpi: float):
    """检测页面上的矩形灰色底纹（如章节导语的阴影框），返回 [(x0, y0, x1, y1, 底纹灰度, 纸色灰度)]（像素）。
    以小格子的 90 分位亮度代表格内底色（忽略墨迹），比纸色略暗的格子连成近似矩形的大片区域才算底纹；
    印章/水印等不规则区域、与贴图块大面积重叠的区域都排除。"""
    h, w = gray.shape
    c = max(8, int(round(dpi / 9)))
    gh, gw = h // c, w // c
    if gh < 3 or gw < 3:
        return []
    cells = gray[:gh * c, :gw * c].reshape(gh, c, gw, c).transpose(0, 2, 1, 3).reshape(gh, gw, c * c)
    v = np.percentile(cells, 90, axis=2)
    paper = float(np.median(v))
    if paper < 128:
        return []
    # 双阈值：明显偏暗的格子作种子，再连上相邻的轻微偏暗格子（扫描光照不均时底纹一侧会很浅）。
    # 阈值随纸面噪声自适应，脏/发黄的纸不会整页被判成底纹。
    # 不做形态学闭运算：膨胀会把底纹框与紧邻标题的浓墨格子连成一片。
    deficit = paper - v
    noise = float(np.percentile(np.clip(deficit, 0, None), 75))
    weak_t = max(2.0, noise + 2)
    strong_t = max(5.0, weak_t + 3)
    dark_ok = deficit <= 90
    strong = (deficit >= strong_t) & dark_ok
    weak = (deficit >= weak_t) & dark_ok
    min_len = max(6, int(0.3 * w / c))

    def row_rects(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
        """逐行取最长连续段，相邻且水平范围一致的行归为一个矩形（格子坐标 cy0, cy1, cx0, cx1）。
        斜盖的印章每行只有短段，进不了组；印章压在底纹上也只是让段更长，不会破坏分组。"""
        segs = {}
        for y in range(gh):
            row = mask[y]
            best, s = (0, 0), None
            for x in range(gw + 1):
                if x < gw and row[x]:
                    if s is None:
                        s = x
                elif s is not None:
                    if x - s > best[1] - best[0]:
                        best = (s, x)
                    s = None
            if best[1] - best[0] >= min_len:
                segs[y] = best
        rects, grp = [], []

        def flush():
            if len(grp) >= 2:
                s0 = int(np.median([g[1] for g in grp]))
                e0 = int(np.median([g[2] for g in grp]))
                rects.append((grp[0][0], grp[-1][0] + 1, s0, e0))

        for y in sorted(segs):
            s, e = segs[y]
            if grp and y == grp[-1][0] + 1:
                gs = np.median([g[1] for g in grp])
                ge = np.median([g[2] for g in grp])
                if min(e, ge) - max(s, gs) >= 0.8 * min(e - s, ge - gs):
                    grp.append((y, s, e))
                    continue
            flush()
            grp = [(y, s, e)]
        flush()
        return rects

    out = []
    for cy0, cy1, cx0, cx1 in row_rects(weak):
        box_w = weak[cy0:cy1, cx0:cx1]
        box_s = strong[cy0:cy1, cx0:cx1]
        dv = deficit[cy0:cy1, cx0:cx1]
        # 底纹框：横跨版心的大块、几乎每格都偏暗、灰度均匀。图书馆印章的笔画片段同样是均匀灰色，
        # 但宽不过页宽三成、高只有两三格；页眉页脚图片则反差很大（std 高）
        if (cy1 - cy0 < 3 or (cx1 - cx0) * c < 0.35 * w or box_s.sum() < 12
                or float(np.percentile(dv, 10)) < weak_t or float(dv.std()) > 8):
            continue
        if (cy1 - cy0) * (cx1 - cx0) > 0.6 * gh * gw:
            continue  # 整页偏灰是纸张/扫描问题，不是底纹框
        x0, y0, x1, y1 = cx0 * c, cy0 * c, cx1 * c, cy1 * c
        area = (x1 - x0) * (y1 - y0)
        overlap = 0.0
        for ex0, ey0, ex1, ey1 in exclude_px:
            iw = min(x1, ex1) - max(x0, ex0)
            ih = min(y1, ey1) - max(y0, ey0)
            if iw > 0 and ih > 0:
                overlap += iw * ih
        if overlap > 0.3 * area:
            continue  # 贴图块本身就带着原图底色
        # 底纹灰度只取弱阈值内、且不过暗的格子（排除压在上面的印章）
        sv = v[cy0:cy1, cx0:cx1][box_w]
        shade = float(np.median(sv[sv >= np.percentile(sv, 25)]))

        # 边缘细化到像素：在格子边界 ±1 格内，用该边附近的局部底色找真实起止（行/列取中位数，墨迹不足一半不影响）
        def edge(lo, hi, step, line, local):
            mid = paper - max((paper - local) / 2, weak_t / 2)
            pos = lo
            for t in range(lo, hi, step):
                arr = line(t)
                if arr.size and float(np.median(arr)) <= mid:
                    return t
                pos = t
            return pos

        sx0, sx1 = x0 + c // 2, x1 - c // 2
        ty = edge(max(y0 - c, 0), min(y0 + c, h), 1, lambda t: gray[t, sx0:sx1],
                  float(np.median(v[cy0, cx0:cx1])))
        by = edge(min(y1 + c, h) - 1, max(y1 - c, 0), -1, lambda t: gray[t, sx0:sx1],
                  float(np.median(v[cy1 - 1, cx0:cx1]))) + 1
        sy0, sy1 = ty + c // 2, by - c // 2
        lx = edge(max(x0 - c, 0), min(x0 + c, w), 1, lambda t: gray[sy0:sy1, t],
                  float(np.median(v[cy0:cy1, cx0])))
        rx = edge(min(x1 + c, w) - 1, max(x1 - c, 0), -1, lambda t: gray[sy0:sy1, t],
                  float(np.median(v[cy0:cy1, cx1 - 1]))) + 1
        if rx - lx > c and by - ty > c:
            out.append((lx, ty, rx, by, shade, paper))
    return out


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
