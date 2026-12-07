"""原书签迁移与标题块自动大纲。"""
from __future__ import annotations

import re

import pymupdf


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
