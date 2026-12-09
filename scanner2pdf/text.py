"""OCR 文本清洗、公式纯文本化与目录引导符解析。"""
from __future__ import annotations

import html as htmllib
import re

from .constants import MONO_LABELS, TITLE_LABELS

CJK_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")
LEADER_RE = re.compile(
    r"^(?P<title>.+?)(?P<sep>[\s.·…。．•\-_—]{2,})(?P<num>\d{1,4}|[ivxlcdmIVXLCDM]{1,7})\s*$"
)
DOT_LEADER_RE = re.compile(r"[.·．•]{3,}|…{2,}|(?:[.·．•] ){3,}")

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
    # 希腊字母补全
    r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η", r"\vartheta": "ϑ", r"\iota": "ι",
    r"\kappa": "κ", r"\nu": "ν", r"\xi": "ξ", r"\rho": "ρ", r"\tau": "τ", r"\upsilon": "υ",
    r"\varphi": "φ", r"\chi": "χ", r"\psi": "ψ", r"\Gamma": "Γ", r"\Theta": "Θ", r"\Lambda": "Λ",
    r"\Xi": "Ξ", r"\Pi": "Π", r"\Phi": "Φ", r"\Psi": "Ψ",
    # 关系、集合、逻辑
    r"\ne": "≠", r"\equiv": "≡", r"\sim": "∼", r"\simeq": "≃", r"\cong": "≅", r"\propto": "∝",
    r"\ll": "≪", r"\gg": "≫", r"\leqslant": "≤", r"\geqslant": "≥",
    r"\in": "∈", r"\notin": "∉", r"\ni": "∋", r"\subset": "⊂", r"\supset": "⊃",
    r"\subseteq": "⊆", r"\supseteq": "⊇", r"\subsetneqq": "⊊", r"\cup": "∪", r"\cap": "∩",
    r"\emptyset": "∅", r"\varnothing": "∅", r"\forall": "∀", r"\exists": "∃", r"\neg": "¬",
    r"\land": "∧", r"\lor": "∨", r"\wedge": "∧", r"\vee": "∨",
    r"\Rightarrow": "⇒", r"\Leftarrow": "⇐", r"\Leftrightarrow": "⇔", r"\iff": "⇔",
    r"\implies": "⇒", r"\leftrightarrow": "↔", r"\uparrow": "↑", r"\downarrow": "↓",
    r"\mapsto": "↦", r"\because": "∵", r"\therefore": "∴",
    # 运算与几何
    r"\div": "÷", r"\mp": "∓", r"\ast": "∗", r"\star": "⋆", r"\bullet": "•", r"\oplus": "⊕",
    r"\otimes": "⊗", r"\angle": "∠", r"\triangle": "△", r"\perp": "⊥", r"\parallel": "∥",
    r"\mid": "|", r"\prime": "′", r"\hbar": "ℏ", r"\ell": "ℓ", r"\oint": "∮", r"\iint": "∬",
    r"\sqrt": "√", r"\vdots": "⋮", r"\ddots": "⋱", r"\langle": "⟨", r"\rangle": "⟩",
    r"\lfloor": "⌊", r"\rfloor": "⌋", r"\lceil": "⌈", r"\rceil": "⌉",
}
# 转义字符先换成私用区占位符，避免被后面的去花括号/下标规则吃掉，最后再还原
LATEX_ESCAPES = {r"\{": "", r"\}": "", r"\_": "",
                 r"\%": "%", r"\$": "$", r"\&": "&", r"\#": "#"}
ESCAPE_RESTORE = str.maketrans({"": "{", "": "}", "": "_"})
PRIME_MARKS = "°′″"


def has_cjk(s: str) -> bool:
    return bool(CJK_RE.search(s))


ARG = r"\{((?:[^{}]|\{[^{}]*\})*)\}"  # 允许一层嵌套花括号；多层靠多轮替换由内向外展开
# 样式与重音/上下划线命令：纯文本里无法表达，只保留参数，避免命令名残留成 “hatx” 这样的字面单词
STYLE_RE = re.compile(r"\\(?:mathbf|mathrm|mathit|mathsf|mathtt|mathfrak|mathcal|mathbb|"
                      r"text|textbf|textit|textrm|textsf|texttt|emph|mbox|hbox|boldsymbol|operatorname|"
                      r"hat|widehat|bar|overline|underline|vec|overrightarrow|tilde|widetilde|"
                      r"dot|ddot|check|breve|acute|grave|bf|rm)\s*" + ARG)
FRAC_RE = re.compile(r"\\frac\s*" + ARG + r"\s*" + ARG)
SQRT_RE = re.compile(r"\\sqrt\s*(?:\[([^\]]*)\])?\s*" + ARG)  # \sqrt[3]{x} -> ³√(x)


def latex_to_text(s: str) -> str:
    for k, v in LATEX_ESCAPES.items():
        s = s.replace(k, v)
    for _ in range(4):
        s = STYLE_RE.sub(r"\1", s)
        s = FRAC_RE.sub(r"(\1)/(\2)", s)
        s = SQRT_RE.sub(lambda m: (m.group(1) or "").strip().translate(SUP) + f"√({m.group(2)})", s)
    for k in sorted(LATEX_SYMBOLS, key=len, reverse=True):
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", LATEX_SYMBOLS[k], s)
    # \bigl/\Bigr 等带 l/r/m 后缀的定界符尺寸命令也要去掉，否则会残留成字面单词
    s = re.sub(r"\\(?:left|right|middle|[Bb]igg?[lrm]?)(?![A-Za-z])\s*", "", s)
    s = re.sub(r"\\[,;:! ]|\\quad|\\qquad", " ", s)

    def sup(m):
        t = (m.group(1) if m.group(1) is not None else m.group(2)).strip()
        if t and all(c in PRIME_MARKS for c in t):  # 90^{\circ} -> 90°，f^{\prime} -> f′
            return t
        out = t.translate(SUP)
        return out if all(c in "0123456789+-=()ni⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ" for c in out) else (f"^{t}" if len(t) == 1 else f"^({t})")

    def sub(m):
        t = m.group(1) if m.group(1) is not None else m.group(2)
        out = t.translate(SUB)
        return out if all(c in "0123456789+-=()₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎" for c in out) else f"_{t}"

    s = re.sub(r"\^\s*(?:\{([^{}]*)\}|(\w|[" + PRIME_MARKS + "]))", sup, s)
    s = re.sub(r"_\s*(?:\{([^{}]*)\}|(\w))", sub, s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    s = s.translate(ESCAPE_RESTORE)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


MATH_SYNTAX_RE = re.compile(r"[\\^_{}]")


def _is_inline_math(inner: str, after: str) -> bool:
    """单个 $...$ 是否为公式（参照 Pandoc 规则，避免把金额当公式删掉 $）：
    首尾不能是空白（“$5 到 $10”）；收尾 $ 后不能紧跟数字（“$5,$10”）；
    含中文却没有任何 LaTeX 语法的视为普通文字（“$100和$200”）。"""
    if not inner or len(inner) > 300 or "\n" in inner or inner != inner.strip():
        return False
    if after.isdigit():
        return False
    return not (has_cjk(inner) and not MATH_SYNTAX_RE.search(inner))


def replace_math(t: str) -> str:
    """$$...$$ 一律视为公式；单个 $...$ 由 _is_inline_math 判定。逐个 $ 扫描，
    被否决的 $ 只前进一个字符，不会连带吞掉后面真正的公式。"""
    out, i, n = [], 0, len(t)
    while i < n:
        if t.startswith("$$", i):
            j = t.find("$$", i + 2)
            if j != -1 and 0 < j - i - 2 <= 300:
                out.append(latex_to_text(t[i + 2:j]))
                i = j + 2
                continue
        elif t[i] == "$":
            j = t.find("$", i + 1)
            if j != -1 and _is_inline_math(t[i + 1:j], t[j + 1:j + 2]):
                out.append(latex_to_text(t[i + 1:j]))
                i = j + 1
                continue
        out.append(t[i])
        i += 1
    return "".join(out)


PAIRED_TAG_RE = re.compile(r"<(b|i|u|strong|em|span|p|div|font)(?:\s[^>]*)?>(.*?)</\1\s*>", re.S | re.I)


def strip_paired_tags(t: str) -> str:
    """只去掉成对出现的排版标签（由内向外多轮），正文里单独出现的字面 “<p>” 保留。"""
    for _ in range(8):
        t2 = PAIRED_TAG_RE.sub(r"\2", t)
        if t2 == t:
            break
        t = t2
    return t


def clean_text(t: str, label: str) -> str:
    t = t.replace("\r", "")
    if label in MONO_LABELS:
        # 代码里的 <br> 可能是字面内容（如 HTML 示例），不当换行处理
        t = htmllib.unescape(t)
        t = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", t.strip("\n"))
        return t.replace("\t", "    ")
    # 先处理真正的标签，最后再反转义：否则 “&lt;b&gt;” 会先变成 “<b>” 再被当成标签删掉
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"<sup>(.*?)</sup>", lambda m: htmllib.unescape(m.group(1)).translate(SUP), t, flags=re.S | re.I)
    t = re.sub(r"<sub>(.*?)</sub>", lambda m: htmllib.unescape(m.group(1)).translate(SUB), t, flags=re.S | re.I)
    t = strip_paired_tags(t)
    t = htmllib.unescape(t)
    t = replace_math(t)
    t = re.sub(r"\\\((.+?)\\\)", lambda m: latex_to_text(m.group(1)), t, flags=re.S)
    t = re.sub(r"\\\[(.+?)\\\]", lambda m: latex_to_text(m.group(1)), t, flags=re.S)
    if label in TITLE_LABELS:
        t = re.sub(r"^#+\s*", "", t.strip())
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    return t.strip()


def parse_leader(par: str, label: str):
    m = LEADER_RE.match(par.strip())
    if not m:
        return None
    sep = m.group("sep")
    # 目录块：空白或任意引导符都算；其他块必须有成串的点状引导符，
    # 否则 “任期 2001 - 2005”“1937——1945”“详见上文。 12” 会被改写成点线而丢掉原有符号
    if label != "content" and not DOT_LEADER_RE.search(sep):
        return None
    # 目录块里仅两个连接号（“1990--2000”“1937——1945”）更像年份区间而非引导符
    if label == "content" and len(sep) < 3 and not re.search(r"[\s.·…。．•]", sep):
        return None
    return m.group("title").rstrip(), m.group("num")
