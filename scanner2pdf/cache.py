"""每页 OCR JSON 缓存的路径、读取与原子写入。"""
from __future__ import annotations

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


def size_matches(rec: dict, page) -> bool:
    """缓存记录的原页面尺寸（pt）与当前输入是否一致；旧缓存没有该字段时视为一致。"""
    pw, ph = rec.get("page_w"), rec.get("page_h")
    if pw is None or ph is None:
        return True
    return abs(pw - page.rect.width) < 1.0 and abs(ph - page.rect.height) < 1.0


def is_cached(work: Path, pno: int, page) -> bool:
    """可复用的缓存：可读、没有 error、且页面尺寸与当前输入一致。"""
    rec = load_page(work, pno)
    return rec is not None and not rec.get("error") and size_matches(rec, page)


def save_page(work: Path, pno: int, dpi: float, pipeline: str,
              img_w: int, img_h: int, blocks: list[dict] | None = None,
              error: str | None = None, page_size: tuple[float, float] | None = None) -> None:
    rec = {
        "page": pno + 1,
        "dpi": dpi,
        "img_w": img_w,
        "img_h": img_h,
        "pipeline": pipeline,
        "blocks": blocks or [],
    }
    if page_size:
        rec["page_w"], rec["page_h"] = round(page_size[0], 2), round(page_size[1], 2)
    if error:
        rec["error"] = error
    path = page_cache_path(work, pno)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
