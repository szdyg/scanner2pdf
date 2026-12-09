"""无阶段依赖的通用工具。"""
from __future__ import annotations

import sys

from tqdm import tqdm


def log(*a):
    # 有活动进度条时先换行写日志，再恢复进度条。
    msg = " ".join(str(x) for x in a)
    try:
        tqdm.write(msg)
    except UnicodeEncodeError:  # GBK 等控制台遇到缺字提示里的生僻字符时不应让整个流程崩溃
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        tqdm.write(msg.encode(enc, "replace").decode(enc))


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
        try:
            if "-" in part:
                a, b = part.split("-", 1)
                lo = int(a) if a.strip() else 1
                hi = int(b) if b.strip() else n
            else:
                lo = hi = int(part)
        except ValueError:
            raise ValueError(f"无法解析页码范围 {part!r}，应形如 1-20,35,40-") from None
        lo_c, hi_c = max(lo, 1), min(hi, n)
        if lo_c > hi_c:
            log(f"[页码] {part!r} 不在 1-{n} 范围内或起止颠倒，已忽略")
        elif (lo_c, hi_c) != (lo, hi):
            log(f"[页码] {part!r} 超出 1-{n}，按 {lo_c}-{hi_c} 处理")
        out.extend(range(lo_c - 1, hi_c))
    seen, res = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            res.append(p)
    return res
