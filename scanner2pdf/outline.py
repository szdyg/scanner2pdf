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


EXTERNAL_LINK_KINDS = (pymupdf.LINK_URI, pymupdf.LINK_GOTOR, pymupdf.LINK_LAUNCH)


def migrate_toc(src: pymupdf.Document, page_map: dict[int, int]) -> list[list]:
    """迁移原书签：页内书签重映射页码并保留 to/zoom/展开状态；外部链接与无目标的分组书签原样保留；
    指向未选中页的书签丢弃。"""
    toc = []
    for lvl, title, pg, *rest in src.get_toc(simple=False):
        dest = dict(rest[0]) if rest and isinstance(rest[0], dict) else {}
        dest.pop("xref", None)  # 源文件的对象号，对新文件无意义
        dest.pop("page", None)  # 页码以第 3 项为准
        if pg >= 1:
            if pg - 1 not in page_map:
                continue
            dest["kind"] = pymupdf.LINK_GOTO  # 具名目标已由 get_toc 解析成页码
            if src[pg - 1].rotation:  # 旋转页的坐标与重建页（未旋转）不一致，只保留页码
                dest.pop("to", None)
            toc.append([lvl, title, page_map[pg - 1] + 1, dest])
        elif dest.get("kind") in EXTERNAL_LINK_KINDS or dest.get("kind", pymupdf.LINK_NONE) == pymupdf.LINK_NONE:
            toc.append([lvl, title, -1, dest])
    if not any(e[2] >= 1 for e in toc):  # 选中页上没有任何书签：交给调用方自动生成大纲
        return []
    return sanitize_toc(toc)
