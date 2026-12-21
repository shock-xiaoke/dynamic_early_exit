"""Format-aware deterministic answer parsing, equivalence, and boxed-span confidence for live vLLM serving.

Matches `apee/tasks/parsing.py` and `apee/tasks/equiv.py` without requiring `apee` on PYTHONPATH:
  * math    : brace-matched content of the last `\\boxed{...}` (handles nested braces like `\\frac{1}{2}`);
  * numeric : boxed content if present, else last number after `answer is` / `####`, rational equality;
  * mc      : normalized option letter (`A`-`J`) from boxed content or last `answer is (X)` statement.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

_BOX_OPEN = re.compile(r"\\(?:boxed|fbox)\s*\{")
_ANSWER_IS_NUM = re.compile(r"(?:answer is|####)\s*[:\s]*\$?\s*(-?[\d,]*\.?\d+)", re.I)
_WRAP_TEX = re.compile(r"\\(?:text|textbf|mathrm|mathbf|textit)\s*\{([^{}]*)\}")
_LEAD_LETTER = re.compile(r"^\(?\s*([A-J])\s*(?:\)|\.|:|$)")
_ANS_LETTER = re.compile(r"answer\s*(?:is|:)\s*:?\s*\(?\s*\\?(?:text\{)?([A-J])\b", re.I)
_DEFAULT_LETTERS = tuple("ABCDEFGHIJ")


def last_boxed(text: Optional[str]) -> Optional[str]:
    """Return brace-matched content of the last `\\boxed{...}` or `\\fbox{...}`, or None."""
    if not text:
        return None
    matches = list(_BOX_OPEN.finditer(text))
    for m in reversed(matches):
        depth = 1
        i = m.end()
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[m.end() : i].strip()
            i += 1
    return None


def boxed_end(payload: Optional[str]) -> Optional[int]:
    """Exact replica of `edgeexit.shortprobe.answer.boxed_end` for an already-opened `\\boxed{` prefix.

    Returns 1-based end index including the matching outer closing brace `}`, or None if unclosed.
    Escaped braces (`\\{`, `\\}`) are treated as literal math symbols rather than box delimiters.
    """
    if not payload:
        return None
    depth = 1
    for i, ch in enumerate(payload):
        slashes = len(payload[:i]) - len(payload[:i].rstrip("\\"))
        if slashes % 2:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def parse_induced_boxed_answer(
    generated_text: Optional[str],
    answer_format: str = "math",
    valid_letters: Optional[Sequence[str]] = None,
) -> Tuple[Optional[str], Optional[int]]:
    """Parse completion generated immediately after an induced `\\boxed{` prefix.

    Returns `(parsed_answer, content_end_char_offset)`:
      * Uses brace-balanced `boxed_end` to isolate the exact content before the matching outer `}`;
      * Applies format-aware normalization (`mc`, `numeric`, `math`);
      * Returns `(None, None)` if the closing brace never appeared or content is empty.
    """
    if not generated_text:
        return None, None
    end = boxed_end(generated_text)
    if end is None:
        return None, None
    content_end = end - 1
    raw = generated_text[:content_end].strip()
    if not raw:
        return None, None
    fmt = (answer_format or "math").lower()
    if fmt == "mc":
        return normalize_mc_letter(raw, valid_letters=valid_letters), content_end
    if fmt == "numeric":
        return parse_numeric("\\boxed{" + raw + "}"), content_end
    return raw, content_end


def compute_induced_boxed_confidence(
    generated_text: str,
    content_end: int,
    token_logprobs: Sequence[Optional[float]],
    tokens: Optional[Sequence[str]] = None,
) -> Optional[float]:
    """Geometric-mean token probability strictly over the induced boxed content tokens.

    Mirrors `edgeexit.atp.answer.decode`: excludes whitespace-only tokens, standalone outer `}`
    closing-brace tokens, and any tokens generated after `content_end`.
    """
    if tokens and len(tokens) == len(token_logprobs):
        cursor = 0
        sel_lps: List[float] = []
        for tok, lp in zip(tokens, token_logprobs):
            t_str = str(tok)
            t_start = cursor
            t_end = cursor + len(t_str)
            cursor = t_end
            if t_start >= content_end:
                break
            if not t_str.strip():
                continue
            # Exclude standalone closing brace if token starts at/after content_end (handled above)
            # or consists purely of closing brace whitespace
            if t_str.strip() == "}" and t_end > content_end:
                continue
            if lp is not None and math.isfinite(float(lp)):
                sel_lps.append(float(lp))
        if sel_lps:
            return float(math.exp(sum(sel_lps) / len(sel_lps)))
    return compute_geomean_confidence(token_logprobs)


def _last_boxed_span(text: Optional[str]) -> Optional[tuple[int, int]]:
    if not text:
        return None
    matches = list(_BOX_OPEN.finditer(text))
    for m in reversed(matches):
        depth = 1
        i = m.end()
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return m.end(), i
            i += 1
    return None


def parse_math(text: Optional[str]) -> Optional[str]:
    return last_boxed(text)


def parse_numeric(text: Optional[str]) -> Optional[str]:
    b = last_boxed(text)
    if b is not None:
        return b
    ms = list(_ANSWER_IS_NUM.finditer(text or ""))
    return ms[-1].group(1).replace(",", "") if ms else None


def normalize_mc_letter(
    raw: Optional[str],
    valid_letters: Optional[Sequence[str]] = None,
) -> Optional[str]:
    if raw is None:
        return None
    allowed = set(str(x).upper() for x in (valid_letters or _DEFAULT_LETTERS))
    t = str(raw).strip()
    for _ in range(3):
        t = _WRAP_TEX.sub(r"\1", t)
    t = t.strip().strip("$").strip()
    m = _LEAD_LETTER.match(t.upper())
    if m and m.group(1) in allowed:
        return m.group(1)
    return None


def parse_mc(
    text: Optional[str],
    valid_letters: Optional[Sequence[str]] = None,
) -> Optional[str]:
    allowed = set(str(x).upper() for x in (valid_letters or _DEFAULT_LETTERS))
    b = last_boxed(text)
    if b is not None:
        return normalize_mc_letter(b, sorted(allowed))
    ms = [m for m in _ANS_LETTER.finditer(text or "") if m.group(1).upper() in allowed]
    return ms[-1].group(1).upper() if ms else None


def parse_live_answer(
    text: Optional[str],
    answer_format: str = "math",
    valid_letters: Optional[Sequence[str]] = None,
) -> Optional[str]:
    fmt = (answer_format or "math").lower()
    if fmt == "mc":
        return parse_mc(text, valid_letters=valid_letters)
    if fmt == "numeric":
        return parse_numeric(text)
    return parse_math(text)


def _to_fraction(s: Optional[str]) -> Optional[Fraction]:
    if s is None:
        return None
    t = str(s).strip().replace(",", "").replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    t = t.replace("\\!", "").replace("{", "").replace("}", "").strip()
    for pre in ("\\text", "\\mathrm", "\\textbf"):
        t = t.replace(pre, "")
    t = t.strip()
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def numeric_equal(a: Optional[str], b: Optional[str]) -> bool:
    xa, xb = _to_fraction(a), _to_fraction(b)
    return xa is not None and xb is not None and xa == xb


def _norm_math_fallback(s: str) -> str:
    t = str(s).strip().strip("$")
    for pre in ("\\left", "\\right", "\\,", "\\!", "\\;"):
        t = t.replace(pre, "")
    t = re.sub(r"\s+", "", t).lower()
    return t


def _math_equiv(a: Optional[str], b: Optional[str]) -> bool:
    if a is None or b is None:
        return False
    sa, sb = str(a).strip(), str(b).strip()
    if sa == sb:
        return True
    if numeric_equal(sa, sb):
        return True
    try:
        from edgeexit.vetostop.judge import same_v2
        return bool(same_v2(sa, sb))
    except Exception:
        pass
    try:
        from math_verify import parse, verify
        pa, pb = parse("$" + sa + "$"), parse("$" + sb + "$")
        return bool(verify(pa, pb) and verify(pb, pa))
    except Exception:
        pass
    return _norm_math_fallback(sa) == _norm_math_fallback(sb)


def make_answer_equiv(
    answer_format: str = "math",
    valid_letters: Optional[Sequence[str]] = None,
) -> Callable[[Optional[str], Optional[str]], bool]:
    """Build a format-aware equivalence predicate `(a, b) -> bool` (never touches gold labels)."""
    fmt = (answer_format or "math").lower()
    if fmt == "mc":
        allowed = tuple(valid_letters) if valid_letters else _DEFAULT_LETTERS

        def _same_mc(a: Optional[str], b: Optional[str]) -> bool:
            la = normalize_mc_letter(a, allowed)
            lb = normalize_mc_letter(b, allowed)
            return la is not None and lb is not None and la == lb

        return _same_mc
    if fmt == "numeric":
        return numeric_equal
    return _math_equiv


def compute_geomean_confidence(logprobs_list: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in logprobs_list if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return float(math.exp(sum(vals) / len(vals)))


def compute_boxed_confidence(
    text: str,
    token_logprobs: Sequence[Optional[float]],
    tokens: Optional[Sequence[str]] = None,
) -> Optional[float]:
    """Geometric-mean token probability over the last `\\boxed{...}` span when token strings are available.

    Falls back cleanly to geometric mean over all finite readout logprobs if token strings are
    unavailable or no boxed span aligns with tokens.
    """
    if tokens and len(tokens) == len(token_logprobs):
        span = _last_boxed_span(text)
        if span is not None:
            lo, hi = span
            cursor = 0
            span_lps: List[float] = []
            for tok, lp in zip(tokens, token_logprobs):
                t_str = str(tok)
                t_start = cursor
                t_end = cursor + len(t_str)
                cursor = t_end
                if t_end > lo and t_start < hi and lp is not None and math.isfinite(float(lp)):
                    span_lps.append(float(lp))
            if span_lps:
                return float(math.exp(sum(span_lps) / len(span_lps)))
    return compute_geomean_confidence(token_logprobs)
