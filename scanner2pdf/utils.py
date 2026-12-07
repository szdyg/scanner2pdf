"""无阶段依赖的通用工具。"""
from __future__ import annotations

from tqdm import tqdm


def log(*a):
    # 有活动进度条时先换行写日志，再恢复进度条。
    tqdm.write(" ".join(str(x) for x in a))


def page_progress(desc: str, total: int) -> tqdm:
    return tqdm(total=total, desc=desc, unit="页", dynamic_ncols=True)


def parse_pages(spec: str | None, n: int) -> list[int]:
    """'1-5,8,10-' -> 0-based 页码列表"""
    if not spec:
        return list(range(n))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo = int(a) if a else 1
            hi = int(b) if b else n
        else:
            lo = hi = int(part)
        out.extend(range(max(lo, 1) - 1, min(hi, n)))
    seen, res = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            res.append(p)
    return res
