"""从缓存重建页面，并完成书签、元数据与 PDF 输出。"""
from __future__ import annotations

import math
import re
import statistics
import time
from pathlib import Path

import numpy as np
import pymupdf

from .cache import load_page, source_matches
from .constants import IMAGE_LABELS, TITLE_LABELS
from .fonts import Fonts
from .imaging import (detect_rules, detect_shading, insert_crop, line_runs, native_dpi,
                      page_ink_ref, render_gray, strip_rules)
from .layout import draw_layout, draw_tokens, layout_text_block
from .outline import auto_outline, migrate_toc
from .text import clean_text
from .utils import log, page_progress


def table_to_html_ok(text: str) -> bool:
    return "<table" in text.lower() and "</table>" in text.lower()


def keep_original_page(out: pymupdf.Document, src: pymupdf.Document, pno: int) -> None:
    """把原扫描页原样追加到输出末尾。用 insert_pdf 而非 show_pdf_page：后者对带 /Rotate 的源页会错位/缩放。"""
    out.insert_pdf(src, from_page=pno, to_page=pno, links=False)


WATERMARK = ("本 PDF 由 https://github.com/szdyg/scanner2pdf 项目生成，"
             "文字和排版不可避免地存在错误，请以原始版本为准。")


WM_SIZE = 11.0  # 水印最大字号(pt)，页面太窄时自动缩小
WM_COLOR = (0.75, 0.1, 0.1)  # 深红色，白底扫描页上醒目
WM_OPACITY = 0.9


def add_watermark(page: pymupdf.Page, fonts: Fonts) -> None:
    """在输出首页底部叠加醒目的红色说明。文字按页宽自动缩小，必要时拆成两行；带 /Rotate 的页面按视觉坐标换算。"""
    stack = fonts.body
    margin = 18.0
    vis = pymupdf.Rect(page.rect)  # 视觉页面（已含 /Rotate）
    lines = [WATERMARK]
    if stack.width(WATERMARK, WM_SIZE) > vis.width - 2 * margin:
        cut = WATERMARK.index("，") + 1
        lines = [WATERMARK[:cut], WATERMARK[cut:]]
    size = min(WM_SIZE, (vis.width - 2 * margin) / max(stack.width(ln, 1.0) for ln in lines))
    if size < 3:
        return
    rot, dm = page.rotation, pymupdf.Matrix(page.derotation_matrix)
    if rot:
        page.set_rotation(0)  # 内容流按未旋转坐标写入，写完再还原
    try:
        tw = pymupdf.TextWriter(page.rect)
        base = vis.height - 12.0 - size * 1.3 * (len(lines) - 1)
        for ln in lines:
            u = pymupdf.Point((vis.width - stack.width(ln, size)) / 2, base) * dm  # 视觉坐标 -> 未旋转坐标
            draw_tokens(tw, stack, [ln], u.x, u.y, size)
            morph = (u, pymupdf.Matrix(-math.degrees(math.atan2(dm.b, dm.a)))) if rot else None
            tw.write_text(page, color=WM_COLOR, opacity=WM_OPACITY, morph=morph)
            tw = pymupdf.TextWriter(page.rect)
            base += size * 1.3
    finally:
        if rot:
            page.set_rotation(rot)


def content_right_edges(blocks: list[dict], sx: float) -> dict[int, float]:
    """目录块的统一右边界：只在横向范围重叠的同栏目录块之间取右边界中位数，
    避免双栏目录或宽度不一的块被套用别栏的右边界。返回 {块下标: 右边界(pt)}。"""
    idx = [i for i, b in enumerate(blocks) if b["label"] == "content"]
    out = {}
    for i in idx:
        ax0, ax1 = blocks[i]["bbox"][0], blocks[i]["bbox"][2]
        same = []
        for j in idx:
            bx0, bx1 = blocks[j]["bbox"][0], blocks[j]["bbox"][2]
            ov = min(ax1, bx1) - max(ax0, bx0)
            if ov > 0.5 * max(min(ax1 - ax0, bx1 - bx0), 1e-6):
                same.append(bx1 * sx)
        if len(same) > 1:
            out[i] = statistics.median(same)
    return out


def shading_color(spage: pymupdf.Page, rect: pymupdf.Rect, shade: float, paper: float) -> tuple:
    """底纹填充色：取原图该区域非墨迹像素的 RGB 中位数，再按整页纸色白平衡（扫描纸色 -> 纯白），
    让输出白底页上的底纹与原图的“纸色/底纹”反差一致，且不带纸张泛黄。"""
    fallback = (min(shade / paper, 1.0),) * 3
    try:
        pm = spage.get_pixmap(dpi=72, clip=rect, colorspace=pymupdf.csRGB)
        a = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3].reshape(-1, 3)
        lum = a.mean(1)
        sel = a[lum >= shade - 15]  # 去掉墨迹及其抗锯齿边缘
        if len(sel) < 16:
            return fallback
        pp = spage.get_pixmap(dpi=24, colorspace=pymupdf.csRGB)
        b = np.frombuffer(pp.samples, np.uint8).reshape(-1, pp.n)[:, :3]
        paper_rgb = np.median(b[b.mean(1) >= paper - 8], axis=0) if (b.mean(1) >= paper - 8).any() else None
        if paper_rgb is None or (paper_rgb < 128).any():
            return fallback
        return tuple(float(x) for x in np.clip(np.median(sel, axis=0) / paper_rgb, 0, 1))
    except Exception:
        return fallback


def deduplicate_blocks(blocks: list[dict]) -> list[dict]:
    """丢弃文字已包含在更大块中的重叠块，避免 OCR 重复行被绘制两次。"""
    texts = [re.sub(r"\s+", "", b.get("text") or "") for b in blocks]
    areas = [max(0.0, b["bbox"][2] - b["bbox"][0]) * max(0.0, b["bbox"][3] - b["bbox"][1])
             for b in blocks]
    drop = set()
    for i, a in enumerate(blocks):
        if not texts[i] or areas[i] <= 0:
            continue
        ax0, ay0, ax1, ay1 = a["bbox"]
        for j, b in enumerate(blocks):
            if i == j or texts[i] not in texts[j]:
                continue
            if len(texts[i]) == len(texts[j]):
                # 文字完全相同：只保留面积最大（同面积取靠前）的一个，保证至少留下一块
                if (areas[j], -j) <= (areas[i], -i):
                    continue
            elif areas[j] <= areas[i]:
                continue
            bx0, by0, bx1, by1 = b["bbox"]
            overlap = (max(0.0, min(ax1, bx1) - max(ax0, bx0))
                       * max(0.0, min(ay1, by1) - max(ay0, by0)))
            if overlap >= 0.5 * areas[i]:
                drop.add(i)
                break
    return [b for i, b in enumerate(blocks) if i not in drop] if drop else blocks


def build_page(out: pymupdf.Document, src: pymupdf.Document, pno: int, rec: dict | None,
               fonts: Fonts, args, stats: dict):
    spage = src[pno]
    if not rec or rec.get("error") or not rec.get("blocks"):
        keep_original_page(out, src, pno)  # 没有 OCR 结果：保留原扫描页，宁可不好看也不丢内容
        stats["fallback"].append(pno + 1)
        return out[-1], []
    pw, ph = spage.rect.width, spage.rect.height
    opage = out.new_page(width=pw, height=ph)
    iw, ih = rec["img_w"], rec["img_h"]
    sx, sy = pw / iw, ph / ih
    gray = render_gray(spage, rec["dpi"])
    fx, fy = gray.shape[1] / iw, gray.shape[0] / ih  # 通常为 1
    ref = page_ink_ref(gray)

    def to_gray_px(b):
        return [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]

    blocks = deduplicate_blocks(rec["blocks"])
    content_right = content_right_edges(blocks, sx)
    # 0) 底纹（章节导语等的灰色阴影框）：最先画，压在横线、贴图与文字之下
    shading_rects = []
    pasted_rects = []  # 已整片贴回原图的底纹区域：落在其中的块不再重复绘制
    crop_dpi = None
    if not args.no_shading:
        exclude = [to_gray_px(b["bbox"]) for b in blocks if b["label"] in IMAGE_LABELS or b["label"] == "table"]
        for (gx0, gy0, gx1, gy1, shade, paper) in detect_shading(gray, exclude, rec["dpi"]):
            r = pymupdf.Rect(gx0 / fx * sx, gy0 / fy * sy, gx1 / fx * sx, gy1 / fy * sy) & opage.rect
            if r.is_empty:
                continue
            covered = sum(abs(r & pymupdf.Rect(b["bbox"][0] * sx, b["bbox"][1] * sy,
                                               b["bbox"][2] * sx, b["bbox"][3] * sy)) for b in blocks)
            if covered < 0.3 * abs(r):
                # 底纹框里几乎没有 OCR 块（整段漏识别）：贴回原图，不画一个空框丢掉内容
                if crop_dpi is None:
                    crop_dpi = native_dpi(spage)
                insert_crop(opage, spage, r, crop_dpi, args.image_quality)
                pasted_rects.append(r)
                stats["images"] += 1
                log(f"[重建] 第{pno + 1}页有底纹区域未被 OCR 识别，已保留原图")
            else:
                opage.draw_rect(r, color=None, fill=shading_color(spage, r, shade, paper), overlay=True)
                stats["shading"] += 1
            shading_rects.append(r)
    # 1) 横线
    for (rx0, ry0, rx1, ry1) in detect_rules(gray, [to_gray_px(b["bbox"]) for b in blocks]):
        r = pymupdf.Rect(rx0 / fx * sx, ry0 / fy * sy, rx1 / fx * sx, max(ry1 / fy * sy, ry0 / fy * sy + 0.4))
        opage.draw_rect(r, color=None, fill=(0, 0, 0))
    # 2) 逐块
    tw = pymupdf.TextWriter(opage.rect)
    placed_titles = []
    for bi, b in enumerate(blocks):
        label = b["label"]
        bx0, by0, bx1, by1 = b["bbox"]
        rect_pt = pymupdf.Rect(bx0 * sx, by0 * sy, bx1 * sx, by1 * sy) & opage.rect
        if rect_pt.is_empty or rect_pt.width < 1 or rect_pt.height < 1:
            continue
        if any(abs(rect_pt & pr) >= 0.5 * abs(rect_pt) for pr in pasted_rects):
            continue  # 内容已在贴回的原图里，再画一遍会重影
        raw = b["text"] or ""
        # 混合横竖排的封面标题没有可靠的单块文字坐标；保留原图比强行横排更安全。
        complex_title = label == "doc_title" and "\n" in raw
        vertical_box = (label != "table" and len(raw.strip()) <= 40
                        and rect_pt.height > max(40.0, rect_pt.width * 1.35))
        as_image = (label in IMAGE_LABELS or complex_title or vertical_box
                    or (not raw.strip() and label != "table"))
        if label == "table":
            ok = False
            if table_to_html_ok(raw) and args.table == "html":
                ok = insert_table(opage, rect_pt, raw, gray, to_gray_px(b["bbox"]), sy / fy, ref, fonts)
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
            runs_px = line_runs(gray, to_gray_px(b["bbox"]), ref)
            # 像素 -> pt
            runs = [{"x0": r["x0"] / fx * sx, "x1": r["x1"] / fx * sx,
                     "y0": r["y0"] / fy * sy, "y1": r["y1"] / fy * sy} for r in runs_px]
            cr = content_right.get(bi)
            if cr is not None:
                for r in runs:
                    r["ink_x1"] = r["x1"]  # 保留原图该行墨迹的真实右端（说明段按它切分断行）
                    if cr > r["x0"]:
                        r["x1"] = cr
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
    if args.debug_boxes:
        for r in shading_rects:
            opage.draw_rect(r, color=(0, 0.6, 0), width=0.5, dashes="[2] 0")
    tw.write_text(opage)
    return opage, placed_titles


def insert_table(opage, rect, raw, gray, bbox_px, k, ref, fonts: Fonts) -> bool:
    """k: 灰度图像素 -> pt 的纵向换算系数。先抹掉表格边框线，再用文字行高估算字号。"""
    h, w = gray.shape
    x0, y0 = max(int(bbox_px[0]), 0), max(int(bbox_px[1]), 0)
    x1, y1 = min(int(bbox_px[2]) + 1, w), min(int(bbox_px[3]) + 1, h)
    runs = []
    if x1 - x0 >= 3 and y1 - y0 >= 3:
        crop = strip_rules(gray[y0:y1, x0:x1])
        runs = line_runs(crop, [0, 0, crop.shape[1], crop.shape[0]], ref)
    em = statistics.median([(r["y1"] - r["y0"]) for r in runs]) / 0.93 * k if runs else 9.0
    em = min(max(em, 5.0), 14.0)
    css = (fonts.html_css +
           f"table{{border-collapse:collapse;width:100%;font-family:{fonts.html_family};font-size:{em:.1f}pt}}"
           "td,th{border:0.5pt solid #000;padding:1pt 2pt;vertical-align:middle}")
    try:
        spare, scale = opage.insert_htmlbox(rect, raw, css=css, archive=fonts.html_archive, scale_low=0.35)
        return spare >= 0
    except Exception:
        return False


def run_build(src: pymupdf.Document, pages: list[int], work: Path, out_path: Path, args,
              fonts: Fonts | None = None) -> None:
    fonts = fonts or Fonts(args, work)
    out = pymupdf.open()
    def new_stats():
        return {"fallback": [], "images": 0, "text_blocks": 0, "shading": 0}

    stats = new_stats()
    page_map: dict[int, int] = {}
    titles: list[tuple[int, dict]] = []
    with page_progress("重建", len(pages)) as progress:
        for k, pno in enumerate(pages):
            rec = load_page(work, pno)
            if rec and not source_matches(rec, src[pno]):
                log(f"[重建] 第{pno + 1}页缓存与当前输入不一致（缓存可能来自别的文件），保留原扫描页")
                rec = None
            pst = new_stats()  # 本页计数，成功后才并入总数
            try:
                _, ts = build_page(out, src, pno, rec, fonts, args, pst)
            except Exception as e:  # 单页排版失败不应中断整本书
                log(f"[重建] 第{pno + 1}页排版出错({e!r})，保留原扫描页")
                while out.page_count > k:
                    out.delete_page(k)
                try:
                    keep_original_page(out, src, pno)
                except Exception as e2:  # 源页本身损坏：插空白页占位，保证后续页码与书签不错位
                    log(f"[重建] 第{pno + 1}页原扫描页也无法复制({e2!r})，以空白页占位")
                    while out.page_count > k:
                        out.delete_page(k)
                    try:
                        r = src[pno].rect
                        out.new_page(width=r.width, height=r.height)
                    except Exception:
                        out.new_page()
                pst = new_stats()
                pst["fallback"].append(pno + 1)
                ts = []
            for key, val in pst.items():
                stats[key] += val
            page_map[pno] = k
            titles += [(k + 1, t) for t in ts]
            progress.set_postfix(文字=stats["text_blocks"], 贴图=stats["images"],
                                 回退=len(stats["fallback"]), refresh=False)
            progress.update()

    try:
        add_watermark(out[0], fonts)  # 首页水印：声明由本项目生成、以原始版本为准
    except Exception as e:
        log(f"[水印] 首页水印添加失败({e!r})")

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
    try:
        out.save(str(out_path), garbage=4, deflate=True)
    except Exception as e:  # 目标文件被阅读器占用等：另存一份，不让整本重建白做
        alt = out_path.with_name(f"{out_path.stem}_{time.strftime('%Y%m%d-%H%M%S')}{out_path.suffix}")
        log(f"[输出] 无法写入 {out_path}({e!r})，改存为 {alt}")
        out.save(str(alt), garbage=4, deflate=True)
        out_path = alt
    miss = {}
    for st in (fonts.body, fonts.heading, fonts.mono):
        miss.update(st.missing)
    if miss:
        log(f"[注意] 字体中缺少 {len(miss)} 个字符（已跳过，可用 --cjk-serif-font 换字体）: "
            f"{''.join(list(miss)[:40])}")
    log(f"[完成] {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB, {out.page_count} 页, "
        f"文字块 {stats['text_blocks']}, 贴图 {stats['images']}, 底纹 {stats['shading']})")
    if stats["fallback"]:
        log(f"[注意] {len(stats['fallback'])} 页无 OCR 结果/排版失败，保留了原扫描图: "
            f"{stats['fallback'][:30]}{' ...' if len(stats['fallback']) > 30 else ''}")
