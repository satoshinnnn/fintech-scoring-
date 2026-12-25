"""Smart page relevance filtering using BM25 + weighted domain keywords."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

from rank_bm25 import BM25Okapi


@dataclass
class PageContent:
    """Extracted text and metadata for a single PDF page."""

    page_number: int
    text: str
    char_count: int
    is_scanned_suspect: bool = False
    tables_markdown: list[str] = field(default_factory=list)


@dataclass
class FilteredPagesResult:
    """Pages selected for downstream extraction along with relevance scores."""

    selected_pages: list[PageContent]
    tech_page_numbers: list[int]
    financial_page_numbers: list[int]
    page_scores: dict[int, dict[str, float]]


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?")
_TOC_DOTS_RE = re.compile(r"\.{4,}")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _normalize_scores(raw: list[float]) -> list[float]:
    if not raw:
        return []
    max_val = max(raw)
    if max_val <= 0:
        return [0.0] * len(raw)
    return [val / max_val for val in raw]


def _keyword_score(text_lower: str, keyword_weights: dict[str, float]) -> float:
    """Reward distinct keyword hits more than single-term repetition."""
    if not text_lower or not keyword_weights:
        return 0.0
    score = 0.0
    for kw, weight in keyword_weights.items():
        kw_lower = kw.lower()
        hits = text_lower.count(kw_lower)
        if hits > 0:
            score += float(weight) * (1.0 + math.log1p(hits - 1) * 0.35)
    return score


def _numeric_density_bonus(text: str) -> float:
    """Estimate how table/metric-rich a page is (useful for financial highlights)."""
    if not text:
        return 0.0
    tokens = text.split()
    if not tokens:
        return 0.0
    numeric_tokens = sum(1 for tok in tokens if _NUMBER_RE.search(tok))
    ratio = numeric_tokens / len(tokens)
    return min(ratio * 2.5, 1.0)


def _toc_penalty(text_lower: str) -> float:
    """Penalize Table-of-Contents pages that list keywords without real content."""
    dots_count = len(_TOC_DOTS_RE.findall(text_lower))
    if "table of contents" in text_lower or dots_count >= 5:
        return 0.35
    return 1.0


def filter_relevant_pages(
    pages: list[PageContent],
    filtering_cfg: dict[str, Any],
) -> FilteredPagesResult:
    """Select the most informative Fintech and Financial pages from an annual report."""
    if not pages:
        return FilteredPagesResult([], [], [], {})

    tech_keywords: dict[str, float] = filtering_cfg.get("tech_keywords", {})
    financial_keywords: dict[str, float] = filtering_cfg.get("financial_keywords", {})
    bm25_weight = float(filtering_cfg.get("bm25_weight", 0.45))
    keyword_weight = float(filtering_cfg.get("keyword_weight", 0.55))
    top_tech = int(filtering_cfg.get("top_tech_pages", 10))
    top_fin = int(filtering_cfg.get("top_financial_pages", 6))
    max_total = int(filtering_cfg.get("max_total_pages_to_ai", 16))

    tokenized_docs = [_tokenize(p.text) or ["empty"] for p in pages]
    bm25 = BM25Okapi(tokenized_docs)

    tech_query = _tokenize(" ".join(tech_keywords.keys()))
    fin_query = _tokenize(" ".join(financial_keywords.keys()))

    bm25_tech_norm = _normalize_scores(
        list(bm25.get_scores(tech_query)) if tech_query else [0.0] * len(pages)
    )
    bm25_fin_norm = _normalize_scores(
        list(bm25.get_scores(fin_query)) if fin_query else [0.0] * len(pages)
    )

    raw_kw_tech: list[float] = []
    raw_kw_fin: list[float] = []
    penalties: list[float] = []
    num_bonuses: list[float] = []

    for page in pages:
        text_lower = page.text.lower()
        penalties.append(_toc_penalty(text_lower))
        raw_kw_tech.append(_keyword_score(text_lower, tech_keywords))
        raw_kw_fin.append(_keyword_score(text_lower, financial_keywords))
        num_bonuses.append(_numeric_density_bonus(page.text))

    kw_tech_norm = _normalize_scores(raw_kw_tech)
    kw_fin_norm = _normalize_scores(raw_kw_fin)

    page_scores: dict[int, dict[str, float]] = {}
    tech_ranked: list[tuple[float, int]] = []
    fin_ranked: list[tuple[float, int]] = []

    for idx, page in enumerate(pages):
        penalty = penalties[idx]
        if page.is_scanned_suspect:
            t_score = 0.0
            f_score = 0.0
        else:
            t_score = (
                bm25_weight * bm25_tech_norm[idx] + keyword_weight * kw_tech_norm[idx]
            ) * penalty
            f_score = (
                bm25_weight * bm25_fin_norm[idx]
                + keyword_weight * kw_fin_norm[idx]
                + 0.15 * num_bonuses[idx]
            ) * penalty

        page_scores[page.page_number] = {
            "tech_score": round(t_score, 4),
            "financial_score": round(f_score, 4),
        }
        if t_score > 0:
            tech_ranked.append((t_score, page.page_number))
        if f_score > 0:
            fin_ranked.append((f_score, page.page_number))

    tech_ranked.sort(reverse=True)
    fin_ranked.sort(reverse=True)

    selected_tech_nums = [pnum for _, pnum in tech_ranked[:top_tech]]
    selected_fin_nums = [pnum for _, pnum in fin_ranked[:top_fin]]

    # Merge preserving top candidates from both pools up to max_total
    merged_set: list[int] = []
    for pnum in selected_fin_nums + selected_tech_nums:
        if pnum not in merged_set:
            merged_set.append(pnum)
        if len(merged_set) >= max_total:
            break

    # Fallback if very short/sparse PDF had zero keyword hits
    if not merged_set:
        merged_set = [
            p.page_number for p in pages if not p.is_scanned_suspect
        ][:max_total]

    selected_num_set = set(merged_set)
    selected_pages = [p for p in pages if p.page_number in selected_num_set]

    return FilteredPagesResult(
        selected_pages=selected_pages,
        tech_page_numbers=selected_tech_nums,
        financial_page_numbers=selected_fin_nums,
        page_scores=page_scores,
    )
