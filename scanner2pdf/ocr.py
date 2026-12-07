"""PaddleOCR-VL 推理与结果规范化；Paddle 保持延迟导入。"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pymupdf

from .cache import is_cached, load_page, save_page
from .utils import log, page_progress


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
    # 仅“可读、无 error、属于当前输入这一页（尺寸+内容指纹）”的缓存才算命中；此前失败的页会自动重试
    todo = [p for p in pages if args.force or not is_cached(work, p, src[p])]
    if not todo:
        log(f"[OCR] 全部 {len(pages)} 页已有缓存，跳过")
        return
    if not args.force:
        recs = {p: load_page(work, p) for p in todo}
        retry = [p + 1 for p, r in recs.items() if r and r.get("error")]
        stale = [p + 1 for p, r in recs.items() if r and not r.get("error")]
        if retry:
            log(f"[OCR] 其中 {len(retry)} 页此前失败，将重试: {retry[:30]}{' ...' if len(retry) > 30 else ''}")
        if stale:
            log(f"[OCR] 其中 {len(stale)} 页缓存与当前输入不一致（可能来自别的文件），将重新识别: "
                f"{stale[:30]}{' ...' if len(stale) > 30 else ''}")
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

    predict_kw = dict(use_layout_deform=False)  # 保证 bbox 与送入图像同坐标系
    failures = 0

    def finish(progress, pno, w, h, blocks, err):
        nonlocal failures
        bad = [b for b in blocks if b["bbox"][2] > w * 1.05 or b["bbox"][3] > h * 1.05]
        if bad:
            log(f"[OCR] 警告: 第{pno + 1}页有 {len(bad)} 个块坐标超出图像，可能坐标系不一致")
        save_page(work, pno, args.dpi, args.pipeline_version, w, h, blocks, err, page=src[pno])
        if err:
            failures += 1
            log(f"[OCR] 第{pno + 1}页失败: {err}")
        progress.set_postfix(页码=pno + 1, 失败=failures, refresh=False)
        progress.update()

    with page_progress("OCR", len(todo)) as progress:
        for i in range(0, len(todo), args.batch_size):
            # 逐页渲染：坏页/内存不足只记为该页失败（构建时保留原扫描页），不中断整个任务
            chunk, rendered = [], []
            for pno in todo[i:i + args.batch_size]:
                try:
                    rendered.append(render_bgr(pno))
                    chunk.append(pno)
                except Exception as e:
                    finish(progress, pno, 0, 0, [], f"渲染失败: {e!r}")
            if not chunk:
                continue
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
                finish(progress, pno, w, h, blocks, err)
