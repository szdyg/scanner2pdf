"""OCR 文本清洗、公式纯文本化与目录引导符解析。"""
from __future__ import annotations

import html as htmllib
import re

from .constants import MONO_LABELS, TITLE_LABELS

CJK_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")
LEADER_RE = re.compile(
    r"^(?P<title>.+?)(?P<sep>[\s.·…。．•\-_—]{2,})(?P<num>\d{1,4}|[ivxlcdmIVXLCDM]{1,7})\s*$"
)

SUP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
SUB = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
LATEX_SYMBOLS = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
    r"\theta": "θ", r"\lambda": "λ", r"\mu": "μ", r"\pi": "π", r"\sigma": "σ", r"\phi": "φ",
    r"\omega": "ω", r"\Delta": "Δ", r"\Sigma": "Σ", r"\Omega": "Ω", r"\times": "×",
    r"\cdot": "·", r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥", r"\neq": "≠",
    r"\pm": "±", r"\approx": "≈", r"\infty": "∞", r"\rightarrow": "→", r"\leftarrow": "←",
    r"\to": "→", r"\sum": "∑", r"\prod": "∏", r"\int": "∫", r"\partial": "∂", r"\nabla": "∇",
    r"\circ": "°", r"\degree": "°", r"\ldots": "…", r"\cdots": "…", r"\dots": "…",
}


def has_cjk(s: str) -> bool:
    return bool(CJK_RE.search(s))


ARG = r"\{((?:[^{}]|\{[^{}]*\})*)\}"  # 允许一层嵌套花括号；多层靠多轮替换由内向外展开
STYLE_RE = re.compile(r"\\(?:mathbf|mathrm|mathit|text|textbf|textit|boldsymbol|operatorname|"
                      r"mathcal|mathbb|bf|rm)\s*" + ARG)
FRAC_RE = re.compile(r"\\frac\s*" + ARG + r"\s*" + ARG)
SQRT_RE = re.compile(r"\\sqrt\s*" + ARG)
MATH_RE = re.compile(r"\$\$([^$]{1,300}?)\$\$|\$([^$\n]{1,300}?)\$")


def latex_to_text(s: str) -> str:
    for _ in range(4):
        s = STYLE_RE.sub(r"\1", s)
        s = FRAC_RE.sub(r"(\1)/(\2)", s)
        s = SQRT_RE.sub(r"√(\1)", s)
    for k in sorted(LATEX_SYMBOLS, key=len, reverse=True):
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", LATEX_SYMBOLS[k], s)
    s = re.sub(r"\\(?:left|right|big|Big|bigg)\b\s*", "", s)
    s = re.sub(r"\\[,;:! ]|\\quad|\\qquad", " ", s)

    def sup(m):
        t = m.group(1) if m.group(1) is not None else m.group(2)
        out = t.translate(SUP)
        return out if all(c in "0123456789+-=()ni⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ" for c in out) else (f"^{t}" if len(t) == 1 else f"^({t})")

    def sub(m):
        t = m.group(1) if m.group(1) is not None else m.group(2)
        out = t.translate(SUB)
        return out if all(c in "0123456789+-=()₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎" for c in out) else f"_{t}"

    s = re.sub(r"\^\s*(?:\{([^{}]*)\}|(\w))", sup, s)
    s = re.sub(r"_\s*(?:\{([^{}]*)\}|(\w))", sub, s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def _math_sub(m: re.Match) -> str:
    """$$...$$ 一律视为公式；单个 $...$ 仅当首尾无空白时才视为公式，避免吃掉 “$5 到 $10” 这类金额。"""
    if m.group(1) is not None:
        return latex_to_text(m.group(1))
    inner = m.group(2)
    if inner != inner.strip():
        return m.group(0)
    return latex_to_text(inner)


def clean_text(t: str, label: str) -> str:
    t = t.replace("\r", "")
    t = htmllib.unescape(t)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    if label in MONO_LABELS:
        t = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", t.strip("\n"))
        return t.replace("\t", "    ")
    t = re.sub(r"<sup>(.*?)</sup>", lambda m: m.group(1).translate(SUP), t, flags=re.S | re.I)
    t = re.sub(r"<sub>(.*?)</sub>", lambda m: m.group(1).translate(SUB), t, flags=re.S | re.I)
    t = re.sub(r"</?(?:b|i|u|strong|em|span|p|div|font)(?:\s[^>]*)?>", "", t, flags=re.I)
    t = MATH_RE.sub(_math_sub, t)
    t = re.sub(r"\\\((.+?)\\\)", lambda m: latex_to_text(m.group(1)), t)
    if label in TITLE_LABELS:
        t = re.sub(r"^#+\s*", "", t.strip())
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    return t.strip()


def parse_leader(par: str, label: str):
    m = LEADER_RE.match(par.strip())
    if not m:
        return None
    sep = m.group("sep")
    if not (re.search(r"[.·…。．•_\-—]", sep) or label == "content"):
        return None
    return m.group("title").rstrip(), m.group("num")
