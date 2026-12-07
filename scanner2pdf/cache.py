"""每页 OCR JSON 缓存的路径、读取与原子写入。"""
from __future__ import annotations

import json
from pathlib import Path


def page_cache_path(work: Path, pno: int) -> Path:
    return work / "pages" / f"p{pno + 1:05d}.json"


def load_page(work: Path, pno: int) -> dict | None:
    path = page_cache_path(work, pno)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_page(work: Path, pno: int, dpi: float, pipeline: str,
              img_w: int, img_h: int, blocks: list[dict] | None = None,
              error: str | None = None) -> None:
    rec = {
        "page": pno + 1,
        "dpi": dpi,
        "img_w": img_w,
        "img_h": img_h,
        "pipeline": pipeline,
        "blocks": blocks or [],
    }
    if error:
        rec["error"] = error
    path = page_cache_path(work, pno)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
