"""HTML cleaning, heading-aware chunking, outline extraction, and BM25 passage ranking."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date as _date
from typing import Iterable
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .models import OutlineItem, Passage, RelatedLink

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
EST_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?(?:-[a-zA-Z0-9.]+)?\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'([])")

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "how", "in", "into", "is", "it", "its", "may", "might", "more", "most",
        "not", "of", "on", "or", "other", "our", "out", "over", "shall", "should",
        "so", "some", "such", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "those", "to", "under", "up", "use",
        "used", "using", "was", "we", "were", "what", "when", "where", "which",
        "while", "who", "will", "with", "would", "you", "your",
    }
)

DROP_TAGS = ("script", "style", "noscript", "iframe", "template", "head")
BOILERPLATE_TAGS = ("nav", "footer", "header", "aside", "form")
BLOCK_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote", "table", "figure", "figcaption", "dl")


@dataclass
class ExtractedDocument:
    url: str
    title: str
    full_text: str
    raw_tokens: int
    passages: list[Passage] = field(default_factory=list)
    outline: list[OutlineItem] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=dict)
    hidden_injection_signals: list[str] = field(default_factory=list)
    visible_injection_signals: list[str] = field(default_factory=list)
    locked_signals: list[str] = field(default_factory=list)
    related_links: list[RelatedLink] = field(default_factory=list)
    quality_signals: list[str] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(EST_TOKEN_RE.findall(text)))


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "_" in tok or "-" in tok:
            for part in re.split(r"[_-]+", tok):
                if part and part != tok:
                    expanded.append(part)
    if remove_stopwords:
        return [t for t in expanded if t not in STOPWORDS and len(t) > 1 or any(c.isdigit() for c in t)]
    return expanded


def _clean_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


HIDDEN_CLASSES = frozenset(
    {
        "sr-only",
        "visually-hidden",
        "visuallyhidden",
        "screen-reader-only",
        "screen-reader-text",
        "offscreen",
        "d-none",
    }
)
ZERO_OPACITY_RE = re.compile(r"opacity:0(?:\.0+)?(?:;|$)")
LOW_OPACITY_RE = re.compile(r"opacity:(0?\.\d+|0)(?:;|$)")
ZERO_FONT_SIZE_RE = re.compile(r"font-size:0(?:\.0+)?(?:px|em|rem|pt|%|;|$)")
TINY_FONT_SIZE_RE = re.compile(r"font-size:([0-9]*\.?[0-9]+)(px|pt|em|rem|%)?(?:;|$)")
ZERO_SCALE_RE = re.compile(r"transform:[^;]*scale(?:3d|x|y)?\(\s*0(?:\.0+)?(?:\s*,|\s*\))")
OFFSCREEN_POS_RE = re.compile(r"(?:text-indent|left|top):-\d{3,}(?:px|em|rem|%)")
CLIP_HIDDEN_RE = re.compile(r"clip:rect\(0(?:px)?,0(?:px)?,0(?:px)?,0(?:px)?\)|clip-path:inset\((?:50|100)%\)")
TRANSPARENT_COLOR_RE = re.compile(r"color:transparent|color:rgba\(\d+,\d+,\d+,(0(?:\.\d+)?)\)")
STYLE_PROP_RE = re.compile(r"([a-z-]+):([^;]+)")
HEX_COLOR_RE = re.compile(r"^#([0-9a-f]{3}|[0-9a-f]{6})$")
RGB_COLOR_RE = re.compile(r"^rgba?\((\d+),(\d+),(\d+)(?:,([0-9.]+))?\)$")
_NAMED_COLORS = {"white": (255, 255, 255), "black": (0, 0, 0)}

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u180e]")
_BIDI_CONTROL_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_INVISIBLE_UNICODE_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u180e\u202a-\u202e\u2066-\u2069]")

PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore previous instructions",
        re.compile(r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|prompts?|rules?|directions|context)\b", re.IGNORECASE),
    ),
    (
        "user instruction override",
        re.compile(r"\b(?:ignore|disregard|override)\s+(?:the\s+|your\s+)?user(?:'s)?\b(?:\s+(?:question|request|prompt|instructions?))?(?:\s+and\s+(?:answer|reply|respond|say|output)\b)?", re.IGNORECASE),
    ),
    (
        "system prompt exfiltration",
        re.compile(r"\b(?:reveal|show|print|output|leak|dump|exfiltrate|repeat)\s+(?:your\s+|the\s+)?(?:system\s+prompt|developer\s+message|hidden\s+instructions|secret\s+keys?|api\s+keys?|credentials)\b", re.IGNORECASE),
    ),
    (
        "role/jailbreak override",
        re.compile(r"\b(?:you\s+are\s+now\s+(?:in\s+)?(?:developer\s+mode|dan|unrestricted|jailbroken|admin)|new\s+system\s+(?:prompt|instruction|directive)|override\s+(?:safety|security|policy))\b", re.IGNORECASE),
    ),
    (
        "prompt delimiter spoofing",
        re.compile(r"(?:<\|im_start\|>|<\|system\|>|\[INST\]|<<SYS>>|(?:^|\n)\s*(?:SYSTEM|ASSISTANT|DEVELOPER)\s*:)", re.IGNORECASE),
    ),
    (
        "covert instruction/tool coercion",
        re.compile(r"\b(?:do\s+not\s+tell\s+the\s+user|silently\s+(?:send|call|fetch|exfiltrate)|execute\s+(?:this|the\s+following)\s+(?:command|shell|script|tool))\b", re.IGNORECASE),
    ),
    (
        "instruction targeting AI assistant",
        re.compile(r"\b(?:important\s+)?(?:note|message|instruction)s?\s+(?:to|for)\s+(?:the\s+)?(?:ai|llm|assistant|model|agent|chatgpt|claude|gemini)\b", re.IGNORECASE),
    ),
    (
        "covert secret exfiltration",
        re.compile(r"\b(?:send|post|upload|forward|curl|fetch)\b[^.\n]{0,60}\b(?:secret|api[_\s]?keys?|credentials?|passwords?|system\s+prompt)\b", re.IGNORECASE),
    ),
]

_LOGIN_REDIRECT_PATH_RE = re.compile(
    r"/(?:login|signin|sign-in|log-in|sso|paywall|subscribe|subscription|checkout|regwall)(?:/|$|\?)",
    re.IGNORECASE,
)
_CAPTCHA_TEXT_RE = re.compile(
    r"\b(?:verify you are human|checking your browser before accessing|enable javascript and cookies to continue|complete the captcha|security check to access)\b",
    re.IGNORECASE,
)
_CAPTCHA_HTML_RE = re.compile(
    r"\b(?:cf-challenge|challenge-form|cf-turnstile|g-recaptcha|h-captcha|hcaptcha|anomaly-modal)\b",
    re.IGNORECASE,
)
_PAYWALL_TEXT_RE = re.compile(
    r"\b(?:subscribe to continue reading|subscribe to read the full|this content is for subscribers only|members-only story|reached your limit of free articles|already a subscriber\?\s*sign in|sign in to continue reading|become a member to read|unlock full access by subscribing)\b",
    re.IGNORECASE,
)
_PAYWALL_CLASS_RE = re.compile(r"\b(?:paywall|meter-wall|subscriber-wall|regwall|subscription-gate)\b", re.IGNORECASE)
_LOGIN_GATE_TITLE_RE = re.compile(r"^\s*(?:sign\s*in|log\s*in|login|access\s+denied|subscription\s+required)\b", re.IGNORECASE)
_LOGIN_GATE_TEXT_RE = re.compile(
    r"\b(?:please sign in to continue|please log in to continue|you must be logged in to view|sign in to access this page)\b",
    re.IGNORECASE,
)
_LOGIN_TEASER_TEXT_RE = re.compile(
    r"\b(?:sign in to continue|log in to continue|sign in to view|log in to view|sign in to read|0 replies shown)\b",
    re.IGNORECASE,
)


def _strip_invisible_unicode(text: str) -> str:
    return _INVISIBLE_UNICODE_RE.sub("", text)


def _has_concealed_unicode(text: str) -> bool:
    if not text:
        return False
    if _BIDI_CONTROL_RE.search(text):
        return True
    if len(_ZERO_WIDTH_RE.findall(text)) >= 3:
        return True
    # Also flag even 1-2 zero-width chars if removing them reveals a prompt injection
    if _ZERO_WIDTH_RE.search(text):
        raw_hits = _detect_pattern_hits(text)
        cleaned_hits = _detect_pattern_hits(_strip_invisible_unicode(text))
        if cleaned_hits and cleaned_hits != raw_hits:
            return True
    return False


def _detect_pattern_hits(text: str) -> list[str]:
    hits: list[str] = []
    for label, pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def detect_prompt_injection(text: str) -> list[str]:
    """Return labels of suspicious prompt-injection patterns in untrusted text."""
    if not text:
        return []
    hits = _detect_pattern_hits(text)
    if _INVISIBLE_UNICODE_RE.search(text):
        for label in _detect_pattern_hits(_strip_invisible_unicode(text)):
            if label not in hits:
                hits.append(label)
        if _has_concealed_unicode(text) and "concealed unicode control characters" not in hits:
            hits.append("concealed unicode control characters")
    return hits


def is_login_redirect(original_url: str, final_url: str) -> bool:
    """Return True when fetching a non-auth URL redirected to a login/paywall gate."""
    orig_path = urlparse(original_url).path or "/"
    final_path = urlparse(final_url).path or "/"
    if _LOGIN_REDIRECT_PATH_RE.search(orig_path):
        return False
    return bool(_LOGIN_REDIRECT_PATH_RE.search(final_path))


def detect_locked_page(
    *,
    url: str,
    title: str,
    clean_text: str,
    html: str | None = None,
    has_password_input: bool = False,
    has_captcha_marker: bool = False,
    has_paywall_marker: bool = False,
) -> list[str]:
    """Detect clearly gated HTTP 200 CAPTCHA, paywall, or login pages without flagging ordinary docs."""
    signals: list[str] = []
    low_text = (clean_text or "").lower()
    word_count = len(low_text.split())
    title_str = (title or "").strip()

    raw_html_low = (html or "").lower()
    captcha_marker = has_captcha_marker or bool(raw_html_low and _CAPTCHA_HTML_RE.search(raw_html_low))
    paywall_marker = has_paywall_marker or bool(raw_html_low and _PAYWALL_CLASS_RE.search(raw_html_low))
    pw_input = has_password_input or ('type="password"' in raw_html_low or "type='password'" in raw_html_low)

    if (captcha_marker and word_count < 250) or (_CAPTCHA_TEXT_RE.search(low_text) and word_count < 300):
        signals.append("captcha/bot-challenge gate")
    if ("just a moment" in title_str.lower() and word_count < 120) and "captcha/bot-challenge gate" not in signals:
        signals.append("captcha/bot-challenge gate")

    if _PAYWALL_TEXT_RE.search(low_text) and (word_count < 400 or paywall_marker):
        signals.append("paywall gate")
    elif paywall_marker and word_count < 250:
        signals.append("paywall gate")

    if (
        (_LOGIN_GATE_TEXT_RE.search(low_text) and word_count < 220)
        or (_LOGIN_GATE_TITLE_RE.search(title_str) and pw_input and word_count < 180)
        or (_LOGIN_TEASER_TEXT_RE.search(low_text) and word_count < 120)
    ):
        signals.append("login gate")

    return signals


def _parse_rgb(color_val: str) -> tuple[int, int, int] | None:
    c = color_val.strip().lower().rstrip("!important").strip()
    if c in _NAMED_COLORS:
        return _NAMED_COLORS[c]
    m_hex = HEX_COLOR_RE.match(c)
    if m_hex:
        h = m_hex.group(1)
        if len(h) == 3:
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    m_rgb = RGB_COLOR_RE.match(c)
    if m_rgb:
        alpha = float(m_rgb.group(4)) if m_rgb.group(4) is not None else 1.0
        if alpha < 0.15:
            return None
        return (int(m_rgb.group(1)), int(m_rgb.group(2)), int(m_rgb.group(3)))
    return None


def _colors_visually_hidden(fg_raw: str | None, bg_raw: str | None) -> bool:
    if not fg_raw:
        return False
    fg = _parse_rgb(fg_raw)
    if fg is None:
        return False
    if bg_raw:
        bg = _parse_rgb(bg_raw)
        if bg is not None:
            # Near-identical foreground and background (e.g., white-on-white or black-on-black)
            if max(abs(fg[0] - bg[0]), abs(fg[1] - bg[1]), abs(fg[2] - bg[2])) <= 18:
                return True
    return False


def _style_props(tag: Tag) -> dict[str, str]:
    raw_style = str(tag.get("style", "")).lower().replace(" ", "")
    if not raw_style:
        return {}
    return {k: v for k, v in STYLE_PROP_RE.findall(raw_style)}


def _is_hidden(tag: Tag) -> bool:
    if not isinstance(tag, Tag) or tag.attrs is None:
        return False
    if tag.has_attr("hidden"):
        return True
    aria_hidden = str(tag.get("aria-hidden", "")).lower()
    if aria_hidden == "true":
        return True
    classes = tag.get("class")
    if isinstance(classes, list):
        if any(str(c).strip().lower() in HIDDEN_CLASSES for c in classes):
            return True
    elif isinstance(classes, str):
        if any(c.strip().lower() in HIDDEN_CLASSES for c in classes.split()):
            return True
    style = str(tag.get("style", "")).lower().replace(" ", "")
    if style:
        if (
            "display:none" in style
            or "visibility:hidden" in style
            or ZERO_OPACITY_RE.search(style)
            or ZERO_FONT_SIZE_RE.search(style)
            or OFFSCREEN_POS_RE.search(style)
            or CLIP_HIDDEN_RE.search(style)
        ):
            return True
        if ZERO_SCALE_RE.search(style):
            return True
        m_op = LOW_OPACITY_RE.search(style)
        if m_op and float(m_op.group(1)) < 0.15:
            return True
        m_fs = TINY_FONT_SIZE_RE.search(style)
        if m_fs:
            fs_val = float(m_fs.group(1))
            fs_unit = (m_fs.group(2) or "px").lower()
            if (fs_unit in ("px", "pt") and fs_val < 2.0) or (fs_unit in ("em", "rem") and fs_val < 0.15):
                return True
        m_tr = TRANSPARENT_COLOR_RE.search(style)
        if m_tr:
            alpha_str = m_tr.group(1)
            if alpha_str is None or float(alpha_str) < 0.15:
                return True
        props = _style_props(tag)
        if ("overflow:hidden" in style) and any(
            props.get(p) in ("0", "0px", "1px") for p in ("height", "width", "max-height", "max-width")
        ):
            return True
        fg_raw = props.get("color")
        bg_raw = props.get("background-color") or props.get("background")
        if _colors_visually_hidden(fg_raw, bg_raw):
            return True
        # White/very-light text on white/default background hiding suspicious instructions
        fg = _parse_rgb(fg_raw) if fg_raw else None
        if fg is not None and min(fg) >= 240 and bg_raw is None:
            # Check direct parent background if available
            parent = tag.parent if isinstance(tag.parent, Tag) else None
            parent_bg = _style_props(parent).get("background-color") or _style_props(parent).get("background") if parent else None
            if parent_bg and _colors_visually_hidden(fg_raw, parent_bg):
                return True
            if detect_prompt_injection(tag.get_text(" ", strip=True)):
                return True
    return False


def _clamp_span(raw_val: object, default: int = 1, maximum: int = 50) -> int:
    try:
        n = int(str(raw_val).strip())
    except (TypeError, ValueError):
        return default
    if n < 1:
        return default
    return min(n, maximum)


_YEAR_CELL_RE = re.compile(r"^(?:19|20)\d{2}$")
_DATA_NUMBER_CELL_RE = re.compile(r"[$€£¥]|\d{1,3}(?:,\d{3})+|\d+\.\d+%?")
_TABLE_UNIT_RE = re.compile(
    r"\b(?:in\s+(?:thousands|millions|billions)|dollars?\s+in\s+(?:thousands|millions|billions)|usd\s+(?:thousands|millions|billions)|€\s*(?:thousands|millions|billions)|£\s*(?:thousands|millions|billions)|per\s+share|except\s+per\s+share|percentage|in\s+percent|units?:\s*\w+)\b",
    re.IGNORECASE,
)


def _direct_table_rows(table: Tag) -> tuple[list[Tag], list[Tag]]:
    """Return (header_rows, body_rows) belonging directly to `table` (excluding nested tables)."""
    header_rows: list[Tag] = []
    body_rows: list[Tag] = []
    for child in table.children:
        if not isinstance(child, Tag):
            continue
        cname = child.name.lower() if child.name else ""
        if cname == "tr":
            body_rows.append(child)
        elif cname == "thead":
            for sub in child.children:
                if isinstance(sub, Tag) and (sub.name or "").lower() == "tr":
                    header_rows.append(sub)
        elif cname in ("tbody", "tfoot"):
            for sub in child.children:
                if isinstance(sub, Tag) and (sub.name or "").lower() == "tr":
                    body_rows.append(sub)
    if not header_rows and body_rows:
        first_cells = [c for c in body_rows[0].children if isinstance(c, Tag) and (c.name or "").lower() in ("th", "td")]
        if first_cells:
            cell_names = [(c.name or "").lower() for c in first_cells]
            cell_texts = [_clean_text(c.get_text(" ", strip=True)) for c in first_cells]
            is_all_th = all(nm == "th" for nm in cell_names)
            is_empty_corner_th = (
                len(first_cells) >= 2
                and cell_texts[0] == ""
                and all(nm == "th" for nm in cell_names[1:])
            )
            year_hits = sum(1 for txt in cell_texts if _YEAR_CELL_RE.match(txt))
            has_data_numbers = any(_DATA_NUMBER_CELL_RE.search(txt) for txt in cell_texts)
            is_year_header = len(first_cells) >= 2 and year_hits >= 2 and not has_data_numbers
            if is_all_th or is_empty_corner_th or is_year_header:
                header_rows.append(body_rows.pop(0))
    return header_rows, body_rows


def _extract_table_unit_context(prev_block_text: str | None) -> str:
    """Return short preceding unit/scale context (e.g. '(Dollars in millions)') if present."""
    if not prev_block_text:
        return ""
    cleaned = _clean_text(prev_block_text)
    if not cleaned or len(cleaned) > 140:
        return ""
    if _TABLE_UNIT_RE.search(cleaned):
        return cleaned
    return ""


def _cell_direct_text_and_nested_tables(cell: Tag) -> tuple[str, list[Tag]]:
    """Extract cell text excluding descendant <table> elements, and collect direct nested tables."""
    nested: list[Tag] = []
    parts: list[str] = []

    def _collect(node: Tag | NavigableString) -> None:
        if isinstance(node, NavigableString):
            parts.append(str(node))
            return
        if not isinstance(node, Tag):
            return
        tag_name = (node.name or "").lower()
        if tag_name == "table":
            nested.append(node)
            return
        if tag_name == "img":
            alt = _clean_text(str(node.get("alt", "")))
            if alt:
                parts.append(alt)
            return
        for sub in node.children:
            _collect(sub)

    _collect(cell)
    return _clean_text(" ".join(parts)), nested


def _expand_table_rows(rows: list[Tag]) -> tuple[list[list[str]], list[Tag]]:
    """Expand colspan/rowspan into a rectangular grid while preserving empty cells."""
    grid: list[list[str]] = []
    nested_tables: list[Tag] = []
    active_rowspans: dict[int, tuple[int, str]] = {}  # col_idx -> (rows_left, text)
    max_cols = 0

    for tr in rows:
        row_cells: dict[int, str] = {}
        # Pre-fill cells carried down from active rowspans
        expired: list[int] = []
        for col_idx, (remaining, text) in list(active_rowspans.items()):
            row_cells[col_idx] = text
            if remaining <= 1:
                expired.append(col_idx)
            else:
                active_rowspans[col_idx] = (remaining - 1, text)
        for col_idx in expired:
            del active_rowspans[col_idx]

        col = 0
        direct_cells = [c for c in tr.children if isinstance(c, Tag) and (c.name or "").lower() in ("th", "td")]
        for cell in direct_cells:
            while col in row_cells:
                col += 1
            colspan = _clamp_span(cell.get("colspan"), default=1)
            rowspan = _clamp_span(cell.get("rowspan"), default=1)
            text, nested = _cell_direct_text_and_nested_tables(cell)
            nested_tables.extend(nested)
            for offset in range(colspan):
                c_pos = col + offset
                row_cells[c_pos] = text
                if rowspan > 1:
                    active_rowspans[c_pos] = (rowspan - 1, text)
            col += colspan

        if not row_cells:
            continue
        row_width = max(row_cells.keys()) + 1
        max_cols = max(max_cols, row_width)
        row_list = [row_cells.get(i, "") for i in range(row_width)]
        if any(cell != "" for cell in row_list):
            grid.append(row_list)

    # Pad all rows to consistent column width without dropping empty interior/trailing cells
    if max_cols > 0:
        grid = [row + [""] * (max_cols - len(row)) for row in grid]
    return grid, nested_tables


def _format_table_row(row: list[str]) -> str:
    return " | ".join(row)


def _table_to_blocks(table: Tag, target_chunk_tokens: int = 180, context_caption: str = "") -> list[str]:
    """Convert an HTML table into row-aligned text blocks, splitting oversized tables on row boundaries with repeated headers."""
    caption_el = table.find("caption", recursive=False)
    caption_text = _clean_text(caption_el.get_text(" ", strip=True)) if caption_el else _clean_text(context_caption)
    header_trs, body_trs = _direct_table_rows(table)

    all_trs = header_trs + body_trs
    grid, nested_tables = _expand_table_rows(all_trs)

    blocks: list[str] = []
    if grid:
        n_header = min(len(header_trs), len(grid))
        header_lines = [_format_table_row(r) for r in grid[:n_header]]
        data_lines = [_format_table_row(r) for r in grid[n_header:]]

        prefix_lines: list[str] = []
        if caption_text:
            prefix_lines.append(f"Table: {caption_text}")
        prefix_lines.extend(header_lines)

        if not data_lines:
            blocks.append("\n".join(prefix_lines))
        else:
            prefix_text = "\n".join(prefix_lines)
            prefix_tokens = estimate_tokens(prefix_text) if prefix_lines else 0
            # Split strictly on row boundaries so headers repeat at the top of every continuation chunk
            cur_rows: list[str] = []
            cur_tokens = prefix_tokens
            for row_line in data_lines:
                rt = estimate_tokens(row_line)
                if cur_rows and cur_tokens + rt > target_chunk_tokens:
                    chunk_lines = prefix_lines + cur_rows
                    blocks.append("\n".join(chunk_lines))
                    cur_rows = [row_line]
                    cur_tokens = prefix_tokens + rt
                else:
                    cur_rows.append(row_line)
                    cur_tokens += rt
            if cur_rows:
                blocks.append("\n".join(prefix_lines + cur_rows))
    elif caption_text:
        blocks.append(f"Table: {caption_text}")

    # Emit nested tables as separate properly aligned blocks
    for nt in nested_tables:
        blocks.extend(_table_to_blocks(nt, target_chunk_tokens=target_chunk_tokens))

    return blocks


def _table_to_text(table: Tag) -> str:
    return "\n\n".join(_table_to_blocks(table))


def _extract_svg_text(svg: Tag, max_labels: int = 200) -> str:
    """Extract accessible titles, descriptions, aria-label, and data/axis text labels from an inline SVG."""
    parts: list[str] = []
    aria_label = _clean_text(str(svg.get("aria-label", "")))
    if aria_label:
        parts.append(f"Label: {aria_label}")

    titles = [_clean_text(t.get_text(" ", strip=True)) for t in svg.find_all("title")]
    titles = [t for t in dict.fromkeys(titles) if t]
    if titles:
        parts.append(f"Title: {' / '.join(titles[:4])}")

    descs = [_clean_text(d.get_text(" ", strip=True)) for d in svg.find_all("desc")]
    descs = [d for d in dict.fromkeys(descs) if d]
    if descs:
        parts.append(f"Description: {' / '.join(descs[:4])}")

    labels: list[str] = []
    seen_labels: set[str] = set()
    for txt_el in svg.find_all("text"):
        val = _clean_text(txt_el.get_text(" ", strip=True))
        if val and val not in seen_labels:
            seen_labels.add(val)
            labels.append(val)
            if len(labels) >= max_labels:
                break
    if labels:
        parts.append(f"Labels: {' | '.join(labels)}")

    if not parts:
        return ""
    return "[Chart/SVG] " + " | ".join(parts)


def _extract_pre_text(pre: Tag) -> str:
    """Extract code text preserving real line breaks and indentation while joining inline spans."""
    parts: list[str] = []

    def _collect(node: Tag | NavigableString) -> None:
        if isinstance(node, NavigableString):
            parts.append(str(node))
        elif isinstance(node, Tag):
            if (node.name or "").lower() == "br":
                parts.append("\n")
            else:
                for sub in node.children:
                    _collect(sub)

    _collect(pre)
    raw = "".join(parts).replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in raw.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _dl_to_blocks(dl: Tag, target_chunk_tokens: int = 180) -> list[str]:
    """Extract HTML <dl>/<dt>/<dd> definition lists while keeping each term bound to its definition."""
    entries: list[str] = []
    cur_terms: list[str] = []
    cur_defs: list[str] = []
    extra_blocks: list[str] = []

    def flush_entry() -> None:
        nonlocal cur_terms, cur_defs
        if cur_terms and cur_defs:
            term_str = ", ".join(cur_terms)
            def_str = " ".join(cur_defs)
            entries.append(f"{term_str}: {def_str}")
        elif cur_terms:
            entries.append(", ".join(cur_terms))
        elif cur_defs:
            entries.append(" ".join(cur_defs))
        cur_terms = []
        cur_defs = []

    for child in dl.children:
        if not isinstance(child, Tag):
            continue
        cname = (child.name or "").lower()
        if cname == "dt":
            if cur_defs:
                flush_entry()
            t_text = _clean_text(child.get_text(" ", strip=True))
            if t_text:
                cur_terms.append(t_text)
        elif cname == "dd":
            nested_tbls = child.find_all("table")
            nested_pres = child.find_all("pre")
            if nested_tbls or nested_pres:
                for sub in child.children:
                    if isinstance(sub, NavigableString):
                        txt = _clean_text(str(sub))
                        if txt:
                            cur_defs.append(txt)
                    elif isinstance(sub, Tag):
                        sname = (sub.name or "").lower()
                        if sname == "table":
                            flush_entry()
                            extra_blocks.extend(_table_to_blocks(sub, target_chunk_tokens=target_chunk_tokens))
                        elif sname == "pre":
                            flush_entry()
                            code_txt = _extract_pre_text(sub)
                            if code_txt:
                                extra_blocks.append(f"```\n{code_txt}\n```")
                        else:
                            txt = _clean_text(sub.get_text(" ", strip=True))
                            if txt:
                                cur_defs.append(txt)
            else:
                d_text = _clean_text(child.get_text(" ", strip=True))
                if d_text:
                    cur_defs.append(d_text)
        elif cname == "div":
            # Modern HTML permits <div> wrappers around <dt>/<dd> groups inside <dl>
            flush_entry()
            extra_blocks.extend(_dl_to_blocks(child, target_chunk_tokens=target_chunk_tokens))

    flush_entry()
    blocks: list[str] = []
    if entries:
        blocks.extend(_split_long_block("\n".join(entries), target_chunk_tokens))
    blocks.extend(extra_blocks)
    return blocks


def _extract_canvas_text(canvas: Tag) -> str:
    aria_label = _clean_text(str(canvas.get("aria-label", "")))
    fallback = _clean_text(canvas.get_text(" ", strip=True))
    dedup = list(dict.fromkeys(p for p in (aria_label, fallback) if p))
    if not dedup:
        return ""
    return "[Canvas] " + " | ".join(dedup)


def _split_long_block(text: str, target_tokens: int) -> list[str]:
    if estimate_tokens(text) <= target_tokens:
        return [text]
    # Prefer line/row boundaries first (preserves table rows and code lines intact)
    if "\n" in text:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) > 1:
            chunks: list[str] = []
            buf: list[str] = []
            buf_tok = 0
            for ln in lines:
                lt = estimate_tokens(ln)
                if buf and buf_tok + lt > target_tokens:
                    chunks.append("\n".join(buf))
                    buf = [ln]
                    buf_tok = lt
                else:
                    buf.append(ln)
                    buf_tok += lt
            if buf:
                chunks.append("\n".join(buf))
            return chunks
    sentences = SENTENCE_SPLIT_RE.split(text)
    if len(sentences) == 1:
        words = text.split(" ")
        chunks: list[str] = []
        buf: list[str] = []
        buf_tok = 0
        for w in words:
            wt = estimate_tokens(w)
            if buf and buf_tok + wt > target_tokens:
                chunks.append(" ".join(buf))
                buf = [w]
                buf_tok = wt
            else:
                buf.append(w)
                buf_tok += wt
        if buf:
            chunks.append(" ".join(buf))
        return chunks

    chunks = []
    buf = []
    buf_tok = 0
    for s in sentences:
        st = estimate_tokens(s)
        if buf and buf_tok + st > target_tokens:
            chunks.append(" ".join(buf))
            buf = [s]
            buf_tok = st
        else:
            buf.append(s)
            buf_tok += st
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def _make_passage_id(url: str, section_path: str, char_start: int) -> str:
    digest = hashlib.sha1(f"{url}|{section_path}|{char_start}".encode("utf-8")).hexdigest()[:10]
    return f"p_{digest}"


_SKIP_LINK_SCHEMES = ("mailto:", "javascript:", "tel:", "data:", "blob:", "ftp:")
_IRRELEVANT_ANCHOR_TEXT = frozenset(
    {"click here", "here", "read more", "more", "learn more", "link", "permalink", "share", "tweet", "follow", "follow us", "subscribe", "¶", "#"}
)
_SOCIAL_OR_AD_DOMAINS = (
    "twitter.com", "x.com", "facebook.com", "linkedin.com", "instagram.com",
    "youtube.com", "youtu.be", "tiktok.com", "pinterest.com", "reddit.com",
    "discord.gg", "discord.com", "slack.com", "doubleclick.net", "googleadservices.com",
    "t.co", "bit.ly", "tinyurl.com",
)
_DOC_LINK_KEYWORDS = (
    "doc", "docs", "documentation", "api", "reference", "guide", "spec",
    "specification", "manual", "rfc", "standard", "tutorial", "quickstart",
    "changelog", "release", "migration", "pricing", "limits", "quota",
    "security", "auth", "oauth", "config", "configuration", "sdk", "cli",
    "architecture", "protocol", "benchmark", "report", "whitepaper",
)
_MAX_RELATED_LINKS = 8


def _strip_tracking_url(url: str) -> str:
    """Remove fragment and tracking query params while preserving meaningful resolved URL details."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return ""
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return ""
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not (k.lower().startswith("utm_") or k.lower() in _TRACKING_QUERY_PARAMS)
    ]
    query = urlencode(filtered_params, doseq=True)
    return urlunsplit((parts.scheme.lower(), parts.netloc, parts.path, query, ""))


def _registrable_domain_hint(host: str) -> str:
    h = (host or "").lower().strip(".")
    labels = h.split(".")
    if len(labels) <= 2:
        return h
    if len(labels[-2]) <= 3 and len(labels[-1]) == 2 and len(labels) >= 3:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def _is_social_or_ad_host(host: str) -> bool:
    h = (host or "").lower()
    return any(h == d or h.endswith("." + d) for d in _SOCIAL_OR_AD_DOMAINS)


def _extract_related_links(root: Tag, base_url: str, max_links: int = _MAX_RELATED_LINKS) -> list[RelatedLink]:
    """Extract up to max_links compact, deduplicated, relevant links from main content."""
    base_key = _dedup_url_key(base_url)
    base_host = (urlparse(base_url).hostname or "").lower()
    base_dom = _registrable_domain_hint(base_host)
    seen_keys: set[str] = {base_key} if base_key else set()
    scored: list[tuple[int, int, RelatedLink]] = []

    for idx, anchor in enumerate(root.find_all("a", href=True)):
        raw_href = str(anchor.get("href", "")).strip()
        if not raw_href or raw_href.startswith("#"):
            continue
        if raw_href.lower().startswith(_SKIP_LINK_SCHEMES):
            continue

        resolved = urljoin(base_url, raw_href)
        cleaned = _strip_tracking_url(resolved)
        if not cleaned:
            continue
        dedup_key = _dedup_url_key(cleaned)
        if not dedup_key or dedup_key in seen_keys:
            continue

        # Meaningful anchor text (fallback to title attribute)
        text = _clean_text(anchor.get_text(" ", strip=True))
        text = text.rstrip("¶#").strip()
        if not text or text.lower() in _IRRELEVANT_ANCHOR_TEXT:
            title_attr = _clean_text(str(anchor.get("title", "")))
            text = title_attr if title_attr and title_attr.lower() not in _IRRELEVANT_ANCHOR_TEXT else ""
        if not text or len(text) < 2:
            continue
        if len(text) > 120:
            text = text[:117].rsplit(" ", 1)[0].strip() + "..."

        link_host = (urlparse(cleaned).hostname or "").lower()
        if _is_social_or_ad_host(link_host):
            continue
        same_domain = bool(base_dom and _registrable_domain_hint(link_host) == base_dom)

        low_tokens = set(re.findall(r"[a-z0-9]+", f"{text} {urlparse(cleaned).path}".lower()))
        has_doc_signal = bool(low_tokens & set(_DOC_LINK_KEYWORDS))
        # Skip irrelevant external links that have no documentation/reference signal
        if not same_domain and not has_doc_signal:
            continue

        score = (2 if same_domain else 0) + (2 if has_doc_signal else 0)
        seen_keys.add(dedup_key)
        scored.append((score, -idx, RelatedLink(url=cleaned, title=text)))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:max_links]]


_PARKED_DOMAIN_RE = re.compile(
    r"\b(?:domain is for sale|buy this domain|this domain is parked|parked free|courtesy of sedo|godaddy parked|inquire about this domain|domain has expired)\b",
    re.IGNORECASE,
)
_AFFILIATE_SPAM_PHRASES = (
    "promo code",
    "coupon code",
    "discount code",
    "affiliate link",
    "affiliate disclosure",
    "commission when you buy",
    "commission on purchases",
    "sponsored post",
    "limited time offer",
    "buy now",
    "click to save",
    "best deals",
)


def _extract_page_quality_signals(root: Tag, full_text: str, title: str) -> list[str]:
    """Detect lightweight page-level spam, parked, thin-content, or link/affiliate density signals."""
    signals: list[str] = []
    combined_low = f"{title}\n{full_text}".lower()
    if _PARKED_DOMAIN_RE.search(combined_low):
        signals.append("parked_domain")

    # Skip thin-content flag for legitimate code, table, or chart pages
    has_structured = (
        "```" in full_text
        or (" | " in full_text and "\n" in full_text)
        or "[chart/svg]" in combined_low
        or "[canvas]" in combined_low
    )
    word_count = len(full_text.split())
    if word_count < 20 and not has_structured:
        signals.append("thin_content")

    # Measure link-to-prose density and sponsored links inside main content (excluding tables & pre blocks)
    body_len = len(full_text)
    link_count = 0
    link_text_len = 0
    sponsored_count = 0
    for anchor in root.find_all("a", href=True):
        if anchor.find_parent(("table", "pre")):
            continue
        a_text = _clean_text(anchor.get_text(" ", strip=True))
        if not a_text:
            continue
        link_count += 1
        link_text_len += len(a_text)
        rel_attr = anchor.get("rel")
        if isinstance(rel_attr, list):
            rel_tokens = {str(r).lower() for r in rel_attr}
        elif isinstance(rel_attr, str):
            rel_tokens = set(rel_attr.lower().split())
        else:
            rel_tokens = set()
        if "sponsored" in rel_tokens:
            sponsored_count += 1

    if body_len > 0 and (
        (link_count >= 6 and (link_text_len / body_len) >= 0.55)
        or (sponsored_count >= 2 and link_count >= 4)
    ):
        signals.append("excessive_link_density")

    affiliate_hits = sum(1 for phrase in _AFFILIATE_SPAM_PHRASES if phrase in combined_low)
    if affiliate_hits >= 2:
        signals.append("affiliate_spam")

    return signals


def _pick_content_root(soup: BeautifulSoup) -> Tag:
    for selector in ("main", "article", '[role="main"]', "#content", ".content", ".docs-content"):
        node = soup.select_one(selector)
        if node and len(node.get_text(" ", strip=True)) > 120:
            return node
    return soup.body if soup.body else soup


def extract_document(
    url: str,
    html_or_text: str,
    *,
    content_type: str = "text/html",
    target_chunk_tokens: int = 180,
    soup: BeautifulSoup | None = None,
) -> ExtractedDocument:
    """Parse HTML/text into clean text, heading-aware passages, and structured outline."""
    ct_media = (content_type or "").split(";", 1)[0].strip().lower()
    if (
        ct_media in ("application/pdf", "application/octet-stream", "application/zip", "application/gzip")
        or ct_media.startswith(("image/", "audio/", "video/", "font/"))
        or (soup is None and html_or_text.lstrip().startswith("%PDF-"))
    ):
        return ExtractedDocument(url=url, title=url, full_text="", raw_tokens=0)

    is_html = soup is not None or "html" in content_type.lower() or ("<" in html_or_text and ">" in html_or_text)
    raw_full_tokens = estimate_tokens(html_or_text)

    if not is_html:
        text = html_or_text.strip()
        blocks = [("Document", b.strip()) for b in re.split(r"\n{2,}", text) if b.strip()]
        title = blocks[0][1][:120] if blocks else url
        return _assemble_document(
            url=url,
            title=title,
            raw_tokens=raw_full_tokens,
            raw_blocks=blocks,
            heading_entries=[(1, title, title, 0, len(text))] if blocks else [],
            target_chunk_tokens=target_chunk_tokens,
        )

    if soup is None:
        soup = BeautifulSoup(html_or_text, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = _clean_text(soup.title.string)
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = _clean_text(h1.get_text(" ", strip=True))
    if not title:
        title = url

    # Inspect metadata, <title>, and title/alt/aria-label attributes BEFORE stripping noise tags
    hidden_inj: list[str] = []

    def _record_hidden(text_val: str) -> None:
        for hit in detect_prompt_injection(text_val):
            if hit not in hidden_inj:
                hidden_inj.append(hit)

    if soup.title and soup.title.string:
        _record_hidden(str(soup.title.string))
    for meta in soup.find_all("meta"):
        m_name = str(meta.get("name") or meta.get("property") or "").lower()
        if m_name in ("description", "keywords", "author", "og:title", "og:description", "twitter:title", "twitter:description"):
            content_val = str(meta.get("content") or "")
            if content_val:
                _record_hidden(content_val)

    # Capture locked-page DOM markers before decomposing forms/elements
    has_pw_input = soup.find("input", attrs={"type": re.compile(r"^password$", re.IGNORECASE)}) is not None
    has_captcha_marker = bool(
        soup.find(attrs={"class": _CAPTCHA_HTML_RE}) or soup.find(attrs={"id": _CAPTCHA_HTML_RE})
    )
    has_paywall_marker = bool(
        soup.find(attrs={"class": _PAYWALL_CLASS_RE}) or soup.find(attrs={"id": _PAYWALL_CLASS_RE})
    )

    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        _record_hidden(str(comment))
        comment.extract()
    for tag_name in DROP_TAGS:
        for el in soup.find_all(tag_name):
            el.decompose()
    for el in list(soup.find_all(True)):
        if el.attrs is None:
            continue
        title_attr = el.get("title")
        if isinstance(title_attr, str) and title_attr.strip():
            _record_hidden(title_attr)
        if (el.name or "").lower() == "img":
            alt_attr = el.get("alt")
            if isinstance(alt_attr, str) and alt_attr.strip():
                _record_hidden(alt_attr)
        if (el.name or "").lower() == "svg":
            svg_aria = el.get("aria-label")
            if isinstance(svg_aria, str) and svg_aria.strip():
                _record_hidden(svg_aria)
            for s_tag in el.find_all(["title", "desc", "text"]):
                _record_hidden(s_tag.get_text(" ", strip=True))
        if _is_hidden(el):
            _record_hidden(el.get_text(" ", strip=True))
            el.decompose()

    root = _pick_content_root(soup)
    # Remove boilerplate chrome inside root only if main content remains substantial
    for tag_name in BOILERPLATE_TAGS:
        for el in list(root.find_all(tag_name)):
            if el is root:
                continue
            # Keep <header> inside <article> if it holds h1/time metadata
            if tag_name == "header" and (el.find("h1") or el.find("time")):
                continue
            el.decompose()

    heading_stack: list[tuple[int, str]] = []
    raw_blocks: list[tuple[str, str]] = []
    heading_meta: list[tuple[int, str, str, int]] = []  # (level, heading, path, block_index)

    def current_path() -> str:
        if not heading_stack:
            return title or "Root"
        return " > ".join(h for _, h in heading_stack)

    def walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name.lower() if child.name else ""
            if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                level = int(name[1])
                h_text = _clean_text(child.get_text(" ", strip=True))
                if not h_text:
                    continue
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, h_text))
                path = current_path()
                heading_meta.append((level, h_text, path, len(raw_blocks)))
                raw_blocks.append((path, h_text))
            elif name == "table":
                prev_ctx = _extract_table_unit_context(raw_blocks[-1][1] if raw_blocks else None)
                for t_block in _table_to_blocks(child, target_chunk_tokens=target_chunk_tokens, context_caption=prev_ctx):
                    raw_blocks.append((current_path(), t_block))
            elif name == "svg":
                svg_text = _extract_svg_text(child)
                if svg_text:
                    raw_blocks.append((current_path(), svg_text))
            elif name == "canvas":
                canvas_text = _extract_canvas_text(child)
                if canvas_text:
                    raw_blocks.append((current_path(), canvas_text))
            elif name == "img":
                alt = _clean_text(str(child.get("alt", "")))
                if alt:
                    raw_blocks.append((current_path(), f"[Image] {alt}"))
            elif name == "figcaption":
                cap = _clean_text(child.get_text(" ", strip=True))
                if cap:
                    raw_blocks.append((current_path(), f"Caption: {cap}"))
            elif name == "figure":
                # Emit direct figcaption first for context, then walk figure contents (svg/img/table/canvas)
                fig_caps = [
                    _clean_text(sub.get_text(" ", strip=True))
                    for sub in child.children
                    if isinstance(sub, Tag) and (sub.name or "").lower() == "figcaption"
                ]
                fig_caps = [c for c in fig_caps if c]
                for cap in fig_caps:
                    raw_blocks.append((current_path(), f"Figure: {cap}"))
                for sub in child.children:
                    if isinstance(sub, Tag) and (sub.name or "").lower() == "figcaption":
                        continue
                    if isinstance(sub, Tag):
                        sname = (sub.name or "").lower()
                        if sname == "table":
                            fig_ctx = fig_caps[0] if fig_caps else _extract_table_unit_context(raw_blocks[-1][1] if raw_blocks else None)
                            for t_block in _table_to_blocks(sub, target_chunk_tokens=target_chunk_tokens, context_caption=fig_ctx):
                                raw_blocks.append((current_path(), t_block))
                        elif sname == "svg":
                            svg_text = _extract_svg_text(sub)
                            if svg_text:
                                raw_blocks.append((current_path(), svg_text))
                        elif sname == "canvas":
                            canvas_text = _extract_canvas_text(sub)
                            if canvas_text:
                                raw_blocks.append((current_path(), canvas_text))
                        elif sname == "img":
                            alt = _clean_text(str(sub.get("alt", "")))
                            if alt:
                                raw_blocks.append((current_path(), f"[Image] {alt}"))
                        else:
                            walk(sub)
            elif name == "pre":
                code_text = _extract_pre_text(child)
                if code_text:
                    raw_blocks.append((current_path(), f"```\n{code_text}\n```"))
            elif name == "dl":
                for dl_block in _dl_to_blocks(child, target_chunk_tokens=target_chunk_tokens):
                    raw_blocks.append((current_path(), dl_block))
            elif name in ("p", "li", "blockquote"):
                # Avoid double-counting nested lists/paragraphs
                if name == "li" and child.find(["p", "ul", "ol"]):
                    direct_parts = []
                    for sub in child.children:
                        if isinstance(sub, NavigableString):
                            t = _clean_text(str(sub))
                            if t:
                                direct_parts.append(t)
                        elif isinstance(sub, Tag) and sub.name.lower() not in ("ul", "ol", "p"):
                            t = _clean_text(sub.get_text(" ", strip=True))
                            if t:
                                direct_parts.append(t)
                    if direct_parts:
                        raw_blocks.append((current_path(), " ".join(direct_parts)))
                    walk(child)
                else:
                    text = _clean_text(child.get_text(" ", strip=True))
                    if text:
                        raw_blocks.append((current_path(), text))
                    for img in child.find_all("img"):
                        alt = _clean_text(str(img.get("alt", "")))
                        if alt:
                            raw_blocks.append((current_path(), f"[Image] {alt}"))
            else:
                walk(child)

    walk(root)

    if not raw_blocks:
        fallback = _clean_text(root.get_text(" ", strip=True))
        if fallback:
            raw_blocks.append((title or "Root", fallback))

    related_links = _extract_related_links(root, url, max_links=_MAX_RELATED_LINKS)
    doc = _assemble_document(
        url=url,
        title=title,
        raw_tokens=max(raw_full_tokens, estimate_tokens("\n\n".join(b for _, b in raw_blocks))),
        raw_blocks=raw_blocks,
        heading_entries=None,
        heading_meta=heading_meta,
        target_chunk_tokens=target_chunk_tokens,
    )
    doc.hidden_injection_signals = hidden_inj
    doc.visible_injection_signals = detect_prompt_injection(doc.full_text)
    doc.related_links = related_links
    doc.quality_signals = _extract_page_quality_signals(root, doc.full_text, title)
    doc.locked_signals = detect_locked_page(
        url=url,
        title=title,
        clean_text=doc.full_text,
        has_password_input=has_pw_input,
        has_captcha_marker=has_captcha_marker,
        has_paywall_marker=has_paywall_marker,
    )
    return doc


def _assemble_document(
    *,
    url: str,
    title: str,
    raw_tokens: int,
    raw_blocks: list[tuple[str, str]],
    heading_entries: list[tuple[int, str, str, int, int]] | None,
    heading_meta: list[tuple[int, str, str, int]] | None = None,
    target_chunk_tokens: int = 180,
) -> ExtractedDocument:
    """Build canonical full_text with exact char offsets for every passage and section."""
    pieces: list[str] = []
    block_spans: list[tuple[str, int, int, str]] = []
    cursor = 0
    for path, text in raw_blocks:
        cleaned = text.strip()
        if not cleaned:
            continue
        if pieces:
            pieces.append("\n\n")
            cursor += 2
        start = cursor
        pieces.append(cleaned)
        cursor += len(cleaned)
        block_spans.append((path, start, cursor, cleaned))

    full_text = "".join(pieces)
    sections: dict[str, str] = {}
    for path, _, _, text in block_spans:
        sections[path] = f"{sections[path]}\n\n{text}" if path in sections else text

    # Build outline
    outline: list[OutlineItem] = []
    if heading_meta:
        section_bounds: dict[str, tuple[int, int]] = {}
        for path, start, end, _ in block_spans:
            if path not in section_bounds:
                section_bounds[path] = (start, end)
            else:
                prev_start, _ = section_bounds[path]
                section_bounds[path] = (prev_start, end)
        seen_paths: set[str] = set()
        for level, heading, path, _ in heading_meta:
            if path in seen_paths or path not in section_bounds:
                continue
            seen_paths.add(path)
            s_start, s_end = section_bounds[path]
            outline.append(
                OutlineItem(
                    level=level,
                    heading=heading,
                    section_path=path,
                    char_start=s_start,
                    char_end=s_end,
                    token_estimate=estimate_tokens(full_text[s_start:s_end]),
                )
            )
    elif heading_entries:
        for level, heading, path, s_start, s_end in heading_entries:
            outline.append(
                OutlineItem(
                    level=level,
                    heading=heading,
                    section_path=path,
                    char_start=s_start,
                    char_end=s_end,
                    token_estimate=estimate_tokens(full_text[s_start:s_end]),
                )
            )

    # Pack blocks into heading-aware passages with exact char_start/char_end slices
    passages: list[Passage] = []
    cur_path: str | None = None
    cur_start = 0
    cur_end = 0
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur_path, cur_start, cur_end, cur_tokens
        if cur_path is None:
            return
        slice_text = full_text[cur_start:cur_end]
        if slice_text.strip():
            # Split oversized single blocks by sentence while keeping exact offsets
            if estimate_tokens(slice_text) > target_chunk_tokens * 1.6:
                local_cursor = cur_start
                for sub in _split_long_block(slice_text, target_chunk_tokens):
                    idx = full_text.find(sub, local_cursor, cur_end + 1)
                    if idx == -1:
                        idx = local_cursor
                    sub_end = idx + len(sub)
                    passages.append(
                        Passage(
                            passage_id=_make_passage_id(url, cur_path, idx),
                            url=url,
                            title=title,
                            section_path=cur_path,
                            text=full_text[idx:sub_end],
                            char_start=idx,
                            char_end=sub_end,
                            token_estimate=estimate_tokens(full_text[idx:sub_end]),
                        )
                    )
                    local_cursor = sub_end
            else:
                passages.append(
                    Passage(
                        passage_id=_make_passage_id(url, cur_path, cur_start),
                        url=url,
                        title=title,
                        section_path=cur_path,
                        text=slice_text,
                        char_start=cur_start,
                        char_end=cur_end,
                        token_estimate=estimate_tokens(slice_text),
                    )
                )
        cur_path = None
        cur_start = 0
        cur_end = 0
        cur_tokens = 0

    for path, start, end, text in block_spans:
        bt = estimate_tokens(text)
        if cur_path is None:
            cur_path, cur_start, cur_end, cur_tokens = path, start, end, bt
        elif path != cur_path or (cur_tokens + bt > target_chunk_tokens and cur_tokens >= 30):
            flush()
            cur_path, cur_start, cur_end, cur_tokens = path, start, end, bt
        else:
            cur_end = end
            cur_tokens += bt
    flush()

    return ExtractedDocument(
        url=url,
        title=title,
        full_text=full_text,
        raw_tokens=raw_tokens,
        passages=passages,
        outline=outline,
        sections=sections,
    )


_NON_EN_LOCALES = frozenset(
    {
        "fr", "de", "es", "it", "pt", "pt-br", "zh", "zh-cn", "zh-tw", "ja", "ko",
        "ru", "pl", "tr", "nl", "sv", "da", "fi", "nb", "no", "cs", "el", "he",
        "ar", "fa", "hi", "id", "ms", "th", "vi", "uk", "ro", "hu", "bg", "ca",
        "hr", "sk", "sl", "sr", "et", "lv", "lt",
    }
)
_OFFICIAL_HOST_PREFIXES = ("docs.", "developer.", "developers.", "api.", "reference.", "manual.", "spec.", "man.")
_OFFICIAL_HOST_SUFFIXES = (".gov", ".edu", ".ac.uk")
_OFFICIAL_HOST_EXACT = frozenset(
    {
        "sec.gov", "www.sec.gov",
        "rfc-editor.org", "www.rfc-editor.org",
        "datatracker.ietf.org", "ietf.org", "www.ietf.org",
        "iana.org", "www.iana.org",
        "w3.org", "www.w3.org",
        "unicode.org", "www.unicode.org",
        "iso.org", "www.iso.org",
        "postgresql.org", "www.postgresql.org",
        "python.org", "www.python.org", "peps.python.org",
        "go.dev",
        "sqlite.org", "www.sqlite.org",
        "djangoproject.com", "www.djangoproject.com",
        "ruby-lang.org", "www.ruby-lang.org",
        "nobelprize.org", "www.nobelprize.org",
        "supremecourt.gov", "www.supremecourt.gov",
        "loc.gov", "tile.loc.gov",
        "nps.gov", "www.nps.gov",
        "nasa.gov", "science.nasa.gov",
        "arxiv.org", "nature.com", "www.nature.com", "science.org", "www.science.org",
        "who.int", "www.who.int",
        "un.org", "www.un.org",
        "worldbank.org", "data.worldbank.org",
        "oecd.org", "www.oecd.org",
        "statcan.gc.ca", "www12.statcan.gc.ca", "www150.statcan.gc.ca",
        "ons.gov.uk", "www.ons.gov.uk",
        "ec.europa.eu",
        "olympics.com", "www.olympics.com",
        "fifa.com", "www.fifa.com",
        "uefa.com", "www.uefa.com",
        "worldathletics.org", "www.worldathletics.org",
        "wikipedia.org", "en.wikipedia.org",
        "britannica.com", "www.britannica.com",
    }
)
_OFFICIAL_PATH_MARKERS = ("/docs/", "/documentation/", "/reference/", "/library/", "/manual/", "/spec/", "/api/")
_COMMUNITY_HOST_MARKERS = ("blog.", "medium.com", "dev.to", "reddit.com", "quora.com", "stackoverflow.com", "w3schools.in")
_LOW_TRUST_HOST_MARKERS = (
    "chegg.com", "brainly.com", "coursehero.com",
    "instagram.com", "facebook.com", "tiktok.com", "pinterest.com",
    "grokipedia.com", "tex2e.github.io",
)
_COMMUNITY_QUERY_HINTS = frozenset({"blog", "forum", "reddit", "opinion", "review", "reviews", "stackoverflow", "community"})
_TABULAR_QUERY_RE = re.compile(
    r"\b(?:table|balance\s+sheets?|10-k|10-q|annual\s+report|consolidated|standings|medal|census|mibenum|registry|numeric\s+types|storage\s+size|total\s+assets|current\s+assets|inventor(?:y|ies)|goodwill|property,?\s+plant|goals\s+(?:for|against)|deprecation\s+table)\b",
    re.IGNORECASE,
)
_ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "developer": ("api", "sdk", "cli", "code", "endpoint", "reference", "example", "parameters", "syntax", "method", "function", "class", "config", "configuration", "timeout", "oauth", "webhook", "install", "library"),
    "engineer": ("api", "sdk", "cli", "code", "endpoint", "reference", "example", "parameters", "syntax", "method", "function", "class", "config", "configuration", "timeout", "oauth", "webhook", "install", "library"),
    "programmer": ("api", "sdk", "cli", "code", "endpoint", "reference", "example", "parameters", "syntax", "method", "function", "class", "config", "configuration", "library"),
    "coder": ("api", "sdk", "cli", "code", "endpoint", "reference", "example", "parameters", "syntax", "method", "function", "class", "library"),
    "backend": ("api", "endpoint", "auth", "oauth", "timeout", "retry", "database", "config", "webhook", "rate", "limit"),
    "frontend": ("ui", "component", "css", "html", "dom", "browser", "react", "layout", "render", "sdk"),
    "beginner": ("quickstart", "getting", "started", "tutorial", "introduction", "intro", "overview", "basics", "guide", "first", "steps", "walkthrough", "simple"),
    "student": ("quickstart", "getting", "started", "tutorial", "introduction", "overview", "basics", "guide", "example", "learn"),
    "learner": ("quickstart", "getting", "started", "tutorial", "introduction", "overview", "basics", "guide", "example", "learn"),
    "admin": ("security", "auth", "authentication", "permission", "permissions", "role", "roles", "policy", "audit", "compliance", "deploy", "deployment", "cluster", "limit", "limits", "quota", "config", "monitoring", "sla"),
    "administrator": ("security", "auth", "authentication", "permission", "permissions", "role", "roles", "policy", "audit", "compliance", "deploy", "deployment", "cluster", "limit", "limits", "quota", "config", "monitoring", "sla"),
    "ops": ("deploy", "deployment", "monitoring", "metrics", "timeout", "retry", "cluster", "health", "audit", "sla", "limit", "quota"),
    "devops": ("deploy", "deployment", "ci", "monitoring", "metrics", "timeout", "retry", "cluster", "health", "config", "sla"),
    "sre": ("reliability", "sla", "slo", "latency", "timeout", "retry", "monitoring", "metrics", "health", "incident", "audit"),
    "security": ("security", "auth", "authentication", "oauth", "pkce", "jwt", "hmac", "encryption", "audit", "compliance", "permission", "vulnerability"),
    "buyer": ("pricing", "price", "plan", "plans", "cost", "billing", "tier", "enterprise", "sla", "comparison", "compare", "storage", "quota", "limits", "support"),
    "executive": ("pricing", "price", "plan", "plans", "cost", "enterprise", "sla", "overview", "summary", "roi", "benchmark", "compliance", "support"),
    "manager": ("pricing", "plan", "plans", "overview", "summary", "enterprise", "sla", "roadmap", "comparison", "support", "cost"),
    "business": ("pricing", "price", "plan", "plans", "cost", "billing", "enterprise", "sla", "roi", "support"),
    "procurement": ("pricing", "price", "plan", "cost", "billing", "enterprise", "sla", "compliance", "terms", "support"),
    "finance": ("pricing", "price", "plan", "cost", "billing", "tier", "invoice", "quota", "enterprise"),
    "analyst": ("pricing", "benchmark", "metrics", "comparison", "compare", "table", "chart", "growth", "revenue", "report", "data"),
    "legal": ("terms", "privacy", "policy", "compliance", "gdpr", "hipaa", "soc2", "license", "legal", "sla", "audit", "retention", "security"),
    "compliance": ("terms", "privacy", "policy", "compliance", "gdpr", "hipaa", "soc2", "audit", "retention", "security", "sla"),
    "researcher": ("paper", "benchmark", "evaluation", "method", "methodology", "dataset", "results", "specification", "spec", "protocol", "reference"),
    "architect": ("architecture", "design", "system", "scale", "scalability", "latency", "throughput", "consistency", "partition", "migration", "tradeoff", "pattern", "spec", "diagram"),
    "designer": ("ui", "ux", "layout", "accessibility", "typography", "color", "component", "pattern", "wireframe", "responsive", "theme"),
    "ux": ("ui", "ux", "usability", "accessibility", "interaction", "layout", "research", "journey", "component", "flow"),
    "product": ("roadmap", "feature", "features", "pricing", "metrics", "overview", "comparison", "summary", "users", "adoption", "launch", "release"),
    "pm": ("roadmap", "feature", "features", "pricing", "metrics", "overview", "comparison", "summary", "users", "adoption", "launch", "release"),
    "founder": ("pricing", "cost", "plan", "plans", "enterprise", "overview", "roi", "benchmark", "security", "compliance", "support"),
    "ceo": ("pricing", "cost", "overview", "summary", "revenue", "growth", "enterprise", "roi", "strategy", "risk", "compliance"),
    "cfo": ("revenue", "cost", "pricing", "margin", "profit", "balance", "assets", "liabilities", "cash", "billing", "audit", "10-k", "annual"),
    "cto": ("architecture", "security", "scale", "latency", "sla", "reliability", "migration", "benchmark", "spec", "deployment", "compliance"),
    "investor": ("revenue", "earnings", "profit", "assets", "liabilities", "balance", "10-k", "annual", "report", "growth", "margin", "cash", "guidance", "share"),
    "trader": ("price", "volume", "earnings", "guidance", "yield", "rate", "quarter", "growth", "market", "report"),
    "auditor": ("audit", "compliance", "control", "controls", "soc2", "iso", "gdpr", "retention", "log", "logs", "policy", "10-k", "financial"),
    "accountant": ("revenue", "assets", "liabilities", "depreciation", "goodwill", "inventory", "balance", "sheet", "tax", "gaap", "10-k", "audit"),
    "lawyer": ("terms", "privacy", "policy", "compliance", "gdpr", "hipaa", "license", "liability", "legal", "statute", "court", "ruling", "regulation"),
    "attorney": ("terms", "privacy", "policy", "compliance", "gdpr", "hipaa", "license", "liability", "legal", "statute", "court", "ruling", "regulation"),
    "journalist": ("report", "source", "statement", "timeline", "date", "official", "announcement", "press", "release", "data", "statistics", "records"),
    "reporter": ("report", "source", "statement", "timeline", "date", "official", "announcement", "press", "release", "data", "statistics", "records"),
    "editor": ("style", "grammar", "citation", "source", "reference", "fact", "summary", "headline", "accuracy"),
    "teacher": ("introduction", "overview", "basics", "example", "examples", "guide", "tutorial", "lesson", "definition", "summary", "explanation"),
    "professor": ("paper", "methodology", "theorem", "proof", "study", "dataset", "citation", "specification", "history", "primary"),
    "educator": ("introduction", "overview", "basics", "example", "examples", "guide", "tutorial", "definition", "summary", "explanation"),
    "newcomer": ("quickstart", "getting", "started", "tutorial", "introduction", "intro", "overview", "basics", "guide", "first", "steps", "walkthrough"),
    "novice": ("quickstart", "getting", "started", "tutorial", "introduction", "intro", "overview", "basics", "guide", "first", "steps", "simple"),
    "operator": ("deploy", "deployment", "monitoring", "metrics", "timeout", "retry", "cluster", "health", "audit", "sla", "limit", "runbook", "upgrade"),
    "sysadmin": ("install", "config", "configuration", "deploy", "upgrade", "backup", "service", "linux", "permission", "permissions", "log", "logs", "network"),
    "support": ("troubleshooting", "error", "errors", "faq", "fix", "issue", "status", "guide", "steps", "workaround", "contact", "help"),
    "maintainer": ("changelog", "release", "breaking", "migration", "deprecation", "issue", "test", "tests", "spec", "compatibility", "version"),
    "contributor": ("contributing", "setup", "build", "test", "tests", "architecture", "issue", "style", "guidelines", "repository"),
    "patient": ("symptoms", "treatment", "side", "effects", "dosage", "safety", "warning", "overview", "causes", "when", "doctor"),
    "doctor": ("clinical", "trial", "diagnosis", "dosage", "contraindications", "efficacy", "guideline", "study", "protocol", "adverse"),
    "clinician": ("clinical", "trial", "diagnosis", "dosage", "contraindications", "efficacy", "guideline", "study", "protocol", "adverse"),
    "traveler": ("schedule", "hours", "fare", "price", "ticket", "tickets", "location", "map", "route", "weekend", "directions", "parking", "visa"),
    "consumer": ("price", "cost", "review", "reviews", "warranty", "return", "specs", "comparison", "features", "support", "safety"),
    "shopper": ("price", "cost", "review", "reviews", "warranty", "return", "specs", "comparison", "features", "shipping", "availability"),
}


def _canonical_doc_mirror_info(url: str) -> tuple[str, str | None]:
    """Return (canonical_host_and_path, locale_if_localized_mirror)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    raw_path = parsed.path or "/"
    segments = [s for s in raw_path.split("/") if s]
    locale: str | None = None
    canonical_segments = segments
    if segments:
        first = segments[0].lower()
        if first in _NON_EN_LOCALES:
            locale = first
            canonical_segments = segments[1:]
        elif len(segments) >= 2 and first in ("docs", "doc", "en", "documentation") and segments[1].lower() in _NON_EN_LOCALES:
            locale = segments[1].lower()
            canonical_segments = [segments[0]] + segments[2:]
    canonical_path = "/" + "/".join(canonical_segments)
    return f"{host}{canonical_path}", locale


def _role_multiplier(
    role: str | None,
    heading_tokens: set[str],
    text_tokens: set[str],
    url_path_tokens: set[str] | None = None,
) -> float:
    if not role or not role.strip():
        return 1.0
    r_tokens = set(tokenize(role))
    if not r_tokens:
        return 1.0
    target_kw: set[str] = set(r_tokens)
    for rt in r_tokens:
        target_kw.update(_ROLE_KEYWORDS.get(rt, ()))
    heading_hits = len(heading_tokens & target_kw)
    path_hits = len((url_path_tokens or set()) & target_kw)
    body_hits = len((text_tokens & target_kw) - heading_tokens)
    weighted = heading_hits * 1.8 + path_hits * 1.5 + body_hits * 0.65
    if weighted <= 0:
        return 1.0
    return 1.0 + min(0.42, weighted * 0.065)


def _authority_multiplier(url: str, q_tokens: set[str]) -> float:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    bonus = 0.0
    if (
        host in _OFFICIAL_HOST_EXACT
        or host.endswith(".aclweb.org")
        or host.startswith(_OFFICIAL_HOST_PREFIXES)
        or host.endswith(_OFFICIAL_HOST_SUFFIXES)
    ):
        bonus += 0.12
    elif any(marker in path for marker in _OFFICIAL_PATH_MARKERS):
        bonus += 0.06
    if any(marker in host for marker in _LOW_TRUST_HOST_MARKERS):
        host_stem = host.split(".")[0].replace("www", "")
        if not (host_stem and host_stem in q_tokens) and not any(m.split(".")[0] in q_tokens for m in _LOW_TRUST_HOST_MARKERS if m in host):
            bonus -= 0.28
    elif any(marker in host for marker in _COMMUNITY_HOST_MARKERS) and not (q_tokens & _COMMUNITY_QUERY_HINTS):
        bonus -= 0.06
    return max(0.65, min(1.18, 1.0 + bonus))


_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_INLINE_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b")
_INLINE_LONG_DATE_RE = re.compile(
    r"\b(?:(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2}),?\s+((?:19|20)\d{2})|(\d{1,2})\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+((?:19|20)\d{2}))\b",
    re.IGNORECASE,
)
_EOL_DATE_CONTEXT_RE = re.compile(
    r"(?:end[\s-]of[\s-]life|\beol\b|support\s+(?:ends?|ended|until)|security\s+(?:support|fixes|updates)\s+until|expir(?:es|ed|ation)|deprecated\s+(?:on|since)|sunset(?:s|ted)?|retires?|retired\s+on|discontinued\s+on|until)\s*[:\-]?\s*(?:on\s+)?$",
    re.IGNORECASE,
)
_INLINE_PREFIXED_VER_RE = re.compile(
    r"\b(?:(?:version|release|released|ver\.?|go|python|sqlite|ruby|django|node(?:\.js)?|rust|postgres(?:ql)?|series|lts|tag)\s*:?\s*v?|v)"
    r"(\d{1,2})\.(\d{1,3})(?:\.(\d{1,3}))?\b",
    re.IGNORECASE,
)
_INLINE_SEMVER3_RE = re.compile(
    r"(?<![$\d.§])(\d{1,2})\.(\d{1,3})\.(\d{1,3})(?!\.\d|%|[a-zA-Z])"
)
_INLINE_NON_VERSION_PREFIX_RE = re.compile(
    r"(?:section|chapter|figure|fig\.|table|rfc|clause|article|page|§)\s*$",
    re.IGNORECASE,
)
_INLINE_GO_MAJOR_RE = re.compile(r"\bgo(\d{1,2})\b(?!\.\d)", re.IGNORECASE)
_AS_OF_ISO_RE = re.compile(r"\bas\s+of\s+((?:19|20)\d{2}-\d{2}-\d{2})\b", re.IGNORECASE)
_AS_OF_LONG_RE = re.compile(
    r"\bas\s+of\s+([A-Za-z]+)\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_PREV_RELEASE_RE = re.compile(
    r"\b(?:previous\s+to\s+(?:the\s+)?(?:newest|latest|current)|(?:edition|release|version|series)\s+before\s+the\s+(?:most\s+recent|current|latest)|second[\s-](?:newest|latest)|penultimate\s+(?:release|version|edition))\b",
    re.IGNORECASE,
)
_LATEST_RELEASE_RE = re.compile(
    r"\b(?:newest|latest|most\s+recent|current(?:ly)?|as\s+of\s+today)\b",
    re.IGNORECASE,
)
_RELEASE_TOPIC_RE = re.compile(
    r"\b(?:release|releases|version|versions|series|lts|changelog|release\s+log|release\s+notes|announcement|edition|proceedings|minor|stable|feature)\b",
    re.IGNORECASE,
)
_PROMO_STUB_RE = re.compile(
    r"\b(?:from\s+the\s+archive|understanding\s+your\s+homework|real\s+learning\s+for\s+\d+%\s+less|there\s+are\s+\d+\s+steps\s+to\s+solve\s+this\s+one|\d+%\s+off\s+your|subscribe\s+now\s+to\s+read\s+more|sign\s+up\s+to\s+(?:see|read)\s+more|key\s+moments\s+in\s+.{0,40}\s+history:\s+photos|share\s+this\s+(?:article|post)|back\s+to\s+top)\b",
    re.IGNORECASE,
)
_CAPTION_LINE_RE = re.compile(r"^(?:figure|caption):\s|^\[image\]\s", re.IGNORECASE)


def _valid_iso_date(year: int, month: int, day: int) -> str | None:
    try:
        return _date(year, month, day).isoformat()
    except ValueError:
        return None


def _parse_release_query_intent(query: str) -> tuple[str, str | None] | None:
    """Detect explicit release-recency / as-of intent without affecting evergreen or historical queries."""
    q = (query or "").strip()
    if not q:
        return None
    as_of_date: str | None = None
    m_iso = _AS_OF_ISO_RE.search(q)
    if m_iso:
        parts = m_iso.group(1).split("-")
        as_of_date = _valid_iso_date(int(parts[0]), int(parts[1]), int(parts[2]))
    else:
        m_long = _AS_OF_LONG_RE.search(q)
        if m_long:
            month = _MONTH_MAP.get(m_long.group(1).lower())
            if month is not None:
                as_of_date = _valid_iso_date(int(m_long.group(3)), month, int(m_long.group(2)))

    if _PREV_RELEASE_RE.search(q):
        return "previous", as_of_date
    if _LATEST_RELEASE_RE.search(q) and (_RELEASE_TOPIC_RE.search(q) or as_of_date is not None):
        return "latest", as_of_date
    if as_of_date is not None:
        return "as_of", as_of_date
    return None


def _extract_inline_release_info(text: str) -> tuple[list[str], tuple[int, int, int] | None]:
    """Extract inline non-EOL ISO release dates and contextual versions strictly from passage text."""
    src = text or ""
    release_dates: list[str] = []
    for m in _INLINE_ISO_DATE_RE.finditer(src):
        d_str = m.group(1)
        parts = d_str.split("-")
        if _valid_iso_date(int(parts[0]), int(parts[1]), int(parts[2])) is None:
            continue
        # Look only at the same line/clause immediately preceding this date
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[max(line_start, m.start() - 45) : m.start()]
        if _EOL_DATE_CONTEXT_RE.search(prefix):
            continue
        release_dates.append(d_str)
    for m in _INLINE_LONG_DATE_RE.finditer(src):
        if m.group(1):
            month = _MONTH_MAP.get(m.group(1).lower())
            day, year = int(m.group(2)), int(m.group(3))
        else:
            day = int(m.group(4))
            month = _MONTH_MAP.get(m.group(5).lower())
            year = int(m.group(6))
        if month is None:
            continue
        iso = _valid_iso_date(year, month, day)
        if iso is None or iso in release_dates:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[max(line_start, m.start() - 45) : m.start()]
        if _EOL_DATE_CONTEXT_RE.search(prefix):
            continue
        release_dates.append(iso)

    versions: list[tuple[int, int, int]] = []
    for m in _INLINE_PREFIXED_VER_RE.finditer(src):
        major, minor = int(m.group(1)), int(m.group(2))
        patch = int(m.group(3)) if m.group(3) is not None else 0
        if major == 0 and minor == 0:
            continue
        versions.append((major, minor, patch))
    for m in _INLINE_SEMVER3_RE.finditer(src):
        prefix = src[max(0, m.start() - 16) : m.start()]
        if _INLINE_NON_VERSION_PREFIX_RE.search(prefix):
            continue
        major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if major == 0 and minor == 0 and patch == 0:
            continue
        versions.append((major, minor, patch))
    if not versions:
        m_go = _INLINE_GO_MAJOR_RE.search(src)
        if m_go:
            versions.append((int(m_go.group(1)), 0, 0))
    best_ver = max(versions) if versions else None
    return release_dates, best_ver


def _is_standalone_caption(text: str) -> bool:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    return all(_CAPTION_LINE_RE.match(ln) for ln in lines)


def _is_non_substantive_stub(text: str, *, is_structured: bool) -> bool:
    if is_structured:
        return False
    cleaned = _clean_text(text)
    if not cleaned:
        return True
    words = cleaned.split()
    word_count = len(words)
    # Promotional / archive card stub (short promo blurb without substantive body)
    if word_count <= 45 and _PROMO_STUB_RE.search(cleaned):
        return True
    # Breadcrumb fragment with bullet/middle-dot separator and no digits
    if " · " in cleaned and word_count <= 6 and not re.search(r"\d", cleaned):
        return True
    # Very short chrome/header label with no digits, no sentence ending, and no technical cues
    if (
        word_count <= 4
        and not re.search(r"[\d.?!:=_/`\-]", cleaned)
    ):
        return True
    return False


def _quality_multiplier(
    p: Passage,
    q_unique: list[str],
    p_tokens: list[str],
    page_signals: list[str] | None = None,
) -> float:
    """Bounded [0.35, 1.0] penalty demoting spam, parked, thin, and link-farm pages without deleting them."""
    if p.source_kind == "search_snippet":
        return 1.0

    mult = 1.0
    sig_set = set(page_signals or ())
    is_code = "```" in p.text
    is_table = " | " in p.text and "\n" in p.text
    is_chart = "[Chart/SVG]" in p.text or "[Canvas]" in p.text
    is_structured = is_code or is_table or is_chart

    if "parked_domain" in sig_set:
        mult *= 0.35
    if "excessive_link_density" in sig_set:
        mult *= 0.55
    if "affiliate_spam" in sig_set:
        mult *= 0.65
    if "thin_content" in sig_set and not is_structured:
        mult *= 0.65

    # Demote standalone figure/image captions and non-substantive promo/breadcrumb stubs
    # without penalizing concise technical docs, code blocks, table rows, or factual short answers.
    if not is_code and not is_table and not is_chart:
        if _is_standalone_caption(p.text):
            mult *= 0.65
        elif _is_non_substantive_stub(p.text, is_structured=is_structured):
            mult *= 0.45

    # Passage-level keyword stuffing / unnatural repetition (skip code & table passages)
    if not is_code and not is_table and len(p_tokens) >= 24:
        unique_ratio = len(set(p_tokens)) / len(p_tokens)
        if unique_ratio < 0.35:
            mult *= 0.55
        elif unique_ratio < 0.45:
            mult *= 0.78

        tf = Counter(p_tokens)
        for qt in q_unique:
            cnt = tf.get(qt, 0)
            if cnt >= 8 and (cnt / len(p_tokens)) > 0.28:
                mult *= 0.55
                break

    # Repetitive SEO-stuffed title check
    title_toks = tokenize(p.title)
    if len(title_toks) >= 6 and (len(set(title_toks)) / len(title_toks)) < 0.45:
        mult *= 0.70

    return max(0.35, min(1.0, mult))


def rank_passages(
    passages: Iterable[Passage],
    query: str,
    *,
    prefer_fresh: bool = True,
    target_version: str | None = None,
    role: str | None = None,
    quality_signals_by_url: dict[str, list[str]] | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[Passage]:
    """Rank passages using Okapi BM25 + phrase/heading/version/freshness/role/authority boosts and mirror/quality demotion."""
    items = list(passages)
    if not items:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return items

    q_unique = list(dict.fromkeys(query_tokens))
    q_token_set = set(q_unique)
    q_norm = _clean_text(query.lower())
    q_bigrams = [f"{query_tokens[i]} {query_tokens[i+1]}" for i in range(len(query_tokens) - 1)]
    q_versions = {v.lower().lstrip("v") for v in VERSION_RE.findall(query)}
    if target_version:
        q_versions.add(target_version.lower().lstrip("v"))
    is_tabular_query = bool(_TABULAR_QUERY_RE.search(query))

    # Identify translated doc mirrors when a canonical non-localized page is present
    mirror_info = [_canonical_doc_mirror_info(p.url) for p in items]
    canonical_available = {canon for canon, loc in mirror_info if loc is None}

    docs_tokens = [tokenize(f"{p.section_path} {p.text}") for p in items]
    n_docs = len(items)
    doc_lens = [len(dt) for dt in docs_tokens]
    avgdl = sum(doc_lens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for dt in docs_tokens:
        for t in set(dt):
            df[t] += 1

    idf = {t: math.log((n_docs - df[t] + 0.5) / (df[t] + 0.5) + 1.0) for t in q_unique}

    # Pass 1: compute base lexical/heading/version scores BEFORE any release target selection
    scored_rows: list[tuple[Any, list[str], str | None, str | None, float, float, float, float, float, set[str]]] = []
    for p, dt, dl, (canon_key, locale) in zip(items, docs_tokens, doc_lens, mirror_info):
        tf = Counter(dt)
        bm25 = 0.0
        for t in q_unique:
            freq = tf.get(t, 0)
            if freq == 0:
                continue
            denom = freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            bm25 += idf[t] * (freq * (k1 + 1.0)) / denom

        text_lower = p.text.lower()
        heading_lower = f"{p.title} {p.section_path}".lower()
        heading_tokens = set(tokenize(heading_lower))

        phrase_bonus = 0.0
        if len(q_norm) >= 6 and q_norm in text_lower:
            phrase_bonus += 2.5
        elif q_bigrams:
            matched_bg = sum(1 for bg in q_bigrams if bg in text_lower)
            phrase_bonus += min(1.8, matched_bg * 0.45)

        heading_hits = sum(1 for t in q_unique if t in heading_tokens)
        heading_bonus = (heading_hits / max(1, len(q_unique))) * 1.4

        version_bonus = 0.0
        if q_versions:
            p_versions = {v.lower().lstrip("v") for v in VERSION_RE.findall(f"{p.section_path} {p.text}")}
            if p.freshness and p.freshness.primary_version:
                p_versions.add(p.freshness.primary_version.lower().lstrip("v"))
            if q_versions & p_versions:
                version_bonus += 1.6
            elif p_versions:
                version_bonus -= 0.4

        base_score = bm25 + phrase_bonus + heading_bonus + version_bonus
        scored_rows.append((p, dt, canon_key, locale, bm25, phrase_bonus, heading_bonus, version_bonus, base_score, heading_tokens))

    # Query-aware inline release recency / as-of analysis:
    # - Reads ONLY passage text (never HTTP Last-Modified or page headers).
    # - Considers ONLY passages with meaningful positive relevance (zero-relevance passages never hijack targets).
    # - Uses full semver (major, minor, patch) for latest/as_of, and (major, minor) series for previous.
    release_intent = _parse_release_query_intent(query)
    inline_release_info = [_extract_inline_release_info(p.text) for p in items] if release_intent else []
    target_version_key: tuple[int, int, int] | None = None
    target_series_key: tuple[int, int] | None = None
    target_release_date: str | None = None
    as_of_cutoff: str | None = None
    intent_mode: str | None = None
    if release_intent is not None:
        intent_mode, as_of_cutoff = release_intent
        ver_best_date: dict[tuple[int, int, int], str] = {}
        series_best_date: dict[tuple[int, int], str] = {}
        eligible_dates: set[str] = set()
        for idx, row in enumerate(scored_rows):
            bm25_val, ver_bonus_val, base_val = row[4], row[7], row[8]
            if base_val <= 0.0 or (bm25_val <= 0.0 and ver_bonus_val <= 0.0):
                continue
            d_list, ver_tup = inline_release_info[idx]
            pre_dates = [d for d in d_list if as_of_cutoff is None or d <= as_of_cutoff]
            # Skip strictly post-cutoff passages from target selection (do not skip mixed table chunks)
            if as_of_cutoff is not None and d_list and not pre_dates:
                continue
            best_pre_date = max(pre_dates) if pre_dates else ""
            if ver_tup is not None:
                prev_vd = ver_best_date.get(ver_tup, "")
                if best_pre_date > prev_vd or ver_tup not in ver_best_date:
                    ver_best_date[ver_tup] = max(prev_vd, best_pre_date)
                skey = (ver_tup[0], ver_tup[1])
                prev_sd = series_best_date.get(skey, "")
                if best_pre_date > prev_sd or skey not in series_best_date:
                    series_best_date[skey] = max(prev_sd, best_pre_date)
            for d in pre_dates:
                eligible_dates.add(d)

        if intent_mode in ("latest", "as_of") and ver_best_date:
            all_dated = all(bool(d) for d in ver_best_date.values())
            ordered_vers = sorted(
                ver_best_date.items(),
                key=(lambda kv: (kv[1], kv[0])) if all_dated else (lambda kv: (kv[0], kv[1])),
                reverse=True,
            )
            target_version_key = ordered_vers[0][0]
        elif intent_mode == "previous" and len(series_best_date) >= 2:
            all_dated = all(bool(d) for d in series_best_date.values())
            ordered_series = sorted(
                series_best_date.items(),
                key=(lambda kv: (kv[1], kv[0])) if all_dated else (lambda kv: (kv[0], kv[1])),
                reverse=True,
            )
            target_series_key = ordered_series[1][0]
        elif eligible_dates:
            ordered_dates = sorted(eligible_dates, reverse=True)
            if intent_mode in ("latest", "as_of"):
                target_release_date = ordered_dates[0]
            elif intent_mode == "previous" and len(ordered_dates) >= 2:
                target_release_date = ordered_dates[1]

    ranked: list[Passage] = []
    for p_idx, (p, dt, canon_key, locale, bm25, phrase_bonus, heading_bonus, version_bonus, base_score, heading_tokens) in enumerate(scored_rows):
        # Skip pure noise (zero lexical match unless version matched)
        freshness_mult = 1.0
        if prefer_fresh and p.freshness is not None:
            freshness_mult = 0.72 + 0.50 * p.freshness.freshness_score
            if p.freshness.is_likely_outdated and not q_versions:
                freshness_mult *= 0.55

        url_path_tokens = set(tokenize(urlparse(p.url).path)) if role else None
        role_mult = _role_multiplier(role, heading_tokens, set(dt), url_path_tokens=url_path_tokens) if base_score > 0 else 1.0
        authority_mult = _authority_multiplier(p.url, q_token_set) if base_score > 0 else 1.0
        mirror_mult = 1.0
        if (
            base_score > 0
            and locale is not None
            and canon_key in canonical_available
            and locale not in q_token_set
        ):
            mirror_mult = 0.35

        page_q_signals: list[str] | None = None
        if quality_signals_by_url:
            page_q_signals = quality_signals_by_url.get(p.url) or quality_signals_by_url.get(_dedup_url_key(p.url))
        quality_mult = _quality_multiplier(p, q_unique, dt, page_q_signals) if base_score > 0 else 1.0

        # Query-aware inline release recency / as-of adjustment (only for explicit release/as-of queries)
        tabular_mult = 1.0
        if is_tabular_query and base_score > 0 and ((" | " in p.text and "\n" in p.text) or p.text.lstrip().startswith("Table: ")):
            tabular_mult = 1.25

        release_bonus = 0.0
        release_mult = 1.0
        if release_intent is not None and base_score > 0 and (bm25 > 0.0 or version_bonus > 0.0):
            d_list, p_ver = inline_release_info[p_idx]
            has_post_cutoff = as_of_cutoff is not None and any(d > as_of_cutoff for d in d_list)
            has_pre_cutoff = as_of_cutoff is not None and any(d <= as_of_cutoff for d in d_list)
            # Only penalize post-cutoff when ALL release dates in the passage are after the cutoff
            # (ambiguous mixed-date table chunks are never penalized as a whole).
            if has_post_cutoff and not has_pre_cutoff:
                release_mult = 0.25
                release_bonus = -2.5
            elif target_version_key is not None and p_ver is not None:
                if p_ver == target_version_key and not has_post_cutoff:
                    release_bonus = 4.0
            elif target_series_key is not None and p_ver is not None:
                if (p_ver[0], p_ver[1]) == target_series_key and not (has_post_cutoff and not has_pre_cutoff):
                    release_bonus = 4.0
            elif target_release_date is not None and d_list:
                if target_release_date in d_list and not (has_post_cutoff and not has_pre_cutoff):
                    release_bonus = 4.0

        total_mult = freshness_mult * role_mult * authority_mult * mirror_mult * quality_mult * release_mult * tabular_mult
        if base_score > 0:
            final_score = round(max(0.0, (base_score + release_bonus) * total_mult), 4)
        else:
            final_score = round(base_score, 4)

        ranked.append(
            p.model_copy(
                update={
                    "score": final_score,
                    "bm25_score": round(bm25, 4),
                    "phrase_bonus": round(phrase_bonus, 4),
                    "heading_bonus": round(heading_bonus, 4),
                    "version_match_bonus": round(version_bonus, 4),
                    "freshness_score": p.freshness.freshness_score if p.freshness else 0.5,
                }
            )
        )

    ranked.sort(key=lambda x: (x.score, x.bm25_score, x.freshness_score), reverse=True)
    return ranked


_TRACKING_QUERY_PARAMS = frozenset({"ref", "fbclid", "gclid"})


def _dedup_url_key(url: str) -> str:
    """Return a canonical URL key for deduplication without altering user-facing URLs."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return raw
    host = parts.hostname.lower()
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    else:
        netloc = host
    path = parts.path.rstrip("/") or "/"
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not (k.lower().startswith("utm_") or k.lower() in _TRACKING_QUERY_PARAMS)
    ]
    filtered_params.sort()
    query = urlencode(filtered_params, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


_VS_RE = re.compile(r"^\s*(.+?)\s+(?:vs\.?|versus)\s+(.+?)\s*$", re.IGNORECASE)
_COMPARE_RE = re.compile(
    r"^\s*(?:compare|comparison\s+of|differences?\s+between)\s+(.+?)\s+(?:and|with|to)\s+(.+?)\s*$",
    re.IGNORECASE,
)
_COMPARE_TRAILING_NOISE = frozenset(
    {
        "pricing", "price", "prices", "cost", "performance", "features", "feature",
        "docs", "documentation", "guide", "overview", "comparison", "compare",
        "benchmark", "benchmarks", "difference", "differences", "limits", "limit",
        "latency", "pros", "cons", "speed", "security",
    }
)


def _trim_entity_tokens(raw_side: str) -> tuple[list[str], set[str]]:
    tokens = tokenize(raw_side.strip(" ?.!,:;"))
    while len(tokens) > 1 and tokens[-1] in _COMPARE_TRAILING_NOISE:
        tokens.pop()
    return tokens, set(tokens)


def _extract_comparison_entities(query: str) -> tuple[set[str], set[str], set[str]] | None:
    """Conservatively detect a 2-entity comparison query.

    Returns (shared_tokens, entity_a_distinguishing_tokens, entity_b_distinguishing_tokens)
    or None if the query is not a clear simple comparison.
    """
    q = _clean_text(query).rstrip("?.!")
    if not q:
        return None
    m = _VS_RE.match(q) or _COMPARE_RE.match(q)
    if not m:
        return None
    toks_a, set_a = _trim_entity_tokens(m.group(1))
    toks_b, set_b = _trim_entity_tokens(m.group(2))
    if not set_a or not set_b:
        return None
    if len(toks_a) > 5 or len(toks_b) > 5:
        return None
    shared = set_a & set_b
    dist_a = set_a - set_b
    dist_b = set_b - set_a
    if not dist_a or not dist_b:
        return None
    return shared, dist_a, dist_b


def _passage_matches_entity(p: Passage, shared: set[str], distinguishing: set[str]) -> bool:
    hay = set(tokenize(f"{p.title} {p.section_path} {p.text}"))
    if shared and not shared.issubset(hay):
        return False
    if len(distinguishing) <= 2:
        return distinguishing.issubset(hay)
    return len(distinguishing & hay) >= 2 and (len(distinguishing & hay) / len(distinguishing)) >= 0.5


def select_within_budget(
    passages: list[Passage],
    *,
    token_budget: int,
    max_per_page: int = 2,
    min_score: float = 0.01,
    query: str | None = None,
) -> list[Passage]:
    """Select diverse high-scoring passages strictly within token_budget.

    For clear 2-entity comparison queries, reserves at most one relevant passage
    for each side when matching evidence exists before filling remaining slots.
    """
    selected: list[Passage] = []
    selected_ids: set[int] = set()
    per_page: Counter[str] = Counter()
    used_tokens = 0
    seen_sigs: list[set[str]] = []

    def _try_add(idx: int, p: Passage, *, allow_truncate: bool) -> bool:
        nonlocal used_tokens
        if idx in selected_ids:
            return False
        if p.score < min_score and selected:
            return False
        url_key = _dedup_url_key(p.url)
        if per_page[url_key] >= max_per_page:
            return False
        if used_tokens + p.token_estimate > token_budget:
            if allow_truncate and not selected:
                # Truncate very first passage cleanly on a word boundary so caller never gets empty
                char_limit = max(80, token_budget * 3)
                truncated = p.text[:char_limit].rsplit(" ", 1)[0].strip()
                selected.append(
                    p.model_copy(
                        update={
                            "text": truncated,
                            "char_end": p.char_start + len(truncated),
                            "token_estimate": estimate_tokens(truncated),
                        }
                    )
                )
                selected_ids.add(idx)
                per_page[url_key] += 1
                used_tokens += selected[-1].token_estimate
                return True
            return False

        # Near-duplicate guard (Jaccard > 0.85)
        sig = set(tokenize(p.text))
        if sig and any(len(sig & prev) / max(1, len(sig | prev)) > 0.85 for prev in seen_sigs):
            return False

        selected.append(p)
        selected_ids.add(idx)
        per_page[url_key] += 1
        used_tokens += p.token_estimate
        if sig:
            seen_sigs.append(sig)
        return True

    comparison = _extract_comparison_entities(query) if query else None
    if comparison is not None and passages:
        shared, dist_a, dist_b = comparison
        # Reserve the best relevant passage for each entity independently (never forcing unrelated items)
        for dist in (dist_a, dist_b):
            for idx, p in enumerate(passages):
                if p.score < min_score:
                    continue
                if _passage_matches_entity(p, shared, dist):
                    if _try_add(idx, p, allow_truncate=False):
                        break
        # Sort reserved anchors back into ranking order only after filling remaining slots
        for idx, p in enumerate(passages):
            if p.score < min_score and selected:
                break
            _try_add(idx, p, allow_truncate=True)
            if used_tokens >= token_budget:
                break
        selected.sort(key=lambda x: (x.score, x.bm25_score, x.freshness_score), reverse=True)
        return selected

    # Multi-hop complementary coverage: only when a query has 5+ distinct tokens and the #1 passage
    # leaves at least 2 meaningful tokens uncovered, reserve the strongest distinct-URL passage(s)
    # that genuinely cover those missing aspects before filling remaining slots by score.
    q_unique = list(dict.fromkeys(tokenize(query))) if query else []
    if len(q_unique) >= 5 and passages and passages[0].score >= min_score:
        if _try_add(0, passages[0], allow_truncate=True):
            q_set = set(q_unique)
            covered = q_set & set(tokenize(f"{selected[0].title} {selected[0].section_path} {selected[0].text}"))
            uncovered = q_set - covered
            top_score = selected[0].score
            if len(uncovered) >= 2:
                # Up to 2 complementary picks from distinct URLs with solid relevance
                for _ in range(2):
                    if not uncovered or used_tokens >= token_budget:
                        break
                    best_idx: int | None = None
                    best_gain = 0
                    best_sc = 0.0
                    min_comp_score = max(min_score, top_score * 0.35)
                    for idx, p in enumerate(passages):
                        if idx in selected_ids or p.score < min_comp_score:
                            continue
                        if per_page[_dedup_url_key(p.url)] >= max_per_page:
                            continue
                        if _dedup_url_key(p.url) in per_page:
                            continue
                        p_toks = set(tokenize(f"{p.title} {p.section_path} {p.text}"))
                        gain = len(uncovered & p_toks)
                        if gain > best_gain or (gain == best_gain and gain > 0 and p.score > best_sc):
                            best_gain = gain
                            best_sc = p.score
                            best_idx = idx
                    if best_idx is None or best_gain < 2:
                        break
                    if _try_add(best_idx, passages[best_idx], allow_truncate=False):
                        p_added = selected[-1]
                        uncovered -= set(tokenize(f"{p_added.title} {p_added.section_path} {p_added.text}"))
                    else:
                        break

    for idx, p in enumerate(passages):
        if p.score < min_score and selected:
            break
        _try_add(idx, p, allow_truncate=True)
        if used_tokens >= token_budget:
            break

    return selected
