"""每页 OCR JSON 缓存的路径、读取与原子写入。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .utils import log

REQUIRED_KEYS = ("dpi", "img_w", "img_h", "blocks")


def page_cache_path(work: Path, pno: int) -> Path:
    return work / "pages" / f"p{pno + 1:05d}.json"


def load_page(work: Path, pno: int) -> dict | None:
    """读取缓存；文件缺失、损坏或缺字段都返回 None（调用方按“无 OCR 结果”处理）。"""
    path = page_cache_path(work, pno)
    if not path.exists():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log(f"[缓存] 第{pno + 1}页缓存无法读取({e!r})，按无结果处理")
        return None
    if not isinstance(rec, dict) or any(k not in rec for k in REQUIRED_KEYS):
        log(f"[缓存] 第{pno + 1}页缓存格式不完整，按无结果处理")
        return None
    return rec


def page_fingerprint(page) -> str | None:
    """源页面内容指纹：页面尺寸/旋转 + 内容流 + 引用的图像与表单 XObject 原始流。
    只看本页实际内容，原文件改元数据/书签不会让整本缓存失效；换了文件（即使同名同尺寸）则不匹配。
    损坏页读取失败时返回 None（退化为只校验尺寸）。"""
    try:
        doc = page.parent
        h = hashlib.sha256()
        h.update(f"{page.rect.width:.2f}x{page.rect.height:.2f}r{page.rotation}".encode())
        h.update(page.read_contents() or b"")
        seen = set()
        for xref in [img[0] for img in page.get_images(full=True)] + [x[0] for x in page.get_xobjects()]:
            if xref > 0 and xref not in seen:
                seen.add(xref)
                h.update(doc.xref_stream_raw(xref) or b"")
        return h.hexdigest()
    except Exception:
        return None


def source_matches(rec: dict, page, fp: str | None = None) -> bool:
    """缓存是否属于当前输入的这一页。旧缓存缺少尺寸/指纹字段时，只检查已有的字段。"""
    pw, ph = rec.get("page_w"), rec.get("page_h")
    if pw is not None and ph is not None:
        if abs(pw - page.rect.width) >= 1.0 or abs(ph - page.rect.height) >= 1.0:
            return False
    if rec.get("src_fp") is not None:
        return rec["src_fp"] == (fp or page_fingerprint(page))
    return True


def is_cached(work: Path, pno: int, page) -> bool:
    """可复用的缓存：可读、没有 error、且属于当前输入的这一页。"""
    rec = load_page(work, pno)
    return rec is not None and not rec.get("error") and source_matches(rec, page)


def save_page(work: Path, pno: int, dpi: float, pipeline: str,
              img_w: int, img_h: int, blocks: list[dict] | None = None,
              error: str | None = None, page=None) -> None:
    rec = {
        "page": pno + 1,
        "dpi": dpi,
        "img_w": img_w,
        "img_h": img_h,
        "pipeline": pipeline,
        "blocks": blocks or [],
    }
    if page is not None:
        rec["page_w"], rec["page_h"] = round(page.rect.width, 2), round(page.rect.height, 2)
        fp = page_fingerprint(page)
        if fp:
            rec["src_fp"] = fp
    if error:
        rec["error"] = error
    path = page_cache_path(work, pno)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
