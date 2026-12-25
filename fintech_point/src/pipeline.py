"""End-to-end pipeline orchestration for scoring bank annual reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from src.config_loader import load_config
from src.extractor import (
    compute_source_hash,
    extract_with_gemini,
    extract_with_heuristic,
    get_cache_path,
    load_cached_extraction,
    save_cached_extraction,
    select_pages_visually,
)
from src.models import BankScoreResult, ExtractedBankReport
from src.page_filter import filter_relevant_pages
from src.pdf_reader import (
    enrich_pages_with_tables,
    read_pdf_pages,
    render_pages_as_jpeg,
)
from src.scorer import score_bank_report


def _build_preview_page_numbers(total_pages: int, max_previews: int = 16) -> list[int]:
    """Select cover/TOC pages plus evenly spaced samples across a scanned PDF."""
    if total_pages <= max_previews:
        return list(range(1, total_pages + 1))
    front = list(range(1, min(8, total_pages) + 1))
    remaining_budget = max_previews - len(front)
    if remaining_budget <= 0:
        return front
    start = front[-1] + 1
    span = total_pages - start
    if span <= 0:
        return front
    if remaining_budget == 1:
        return sorted(set(front + [total_pages]))
    step = span / (remaining_budget - 1)
    samples = [min(total_pages, start + round(i * step)) for i in range(remaining_budget)]
    return sorted(set(front + samples))


def _pick_priority_vision_pages(
    financial_pages: list[int],
    tech_pages: list[int],
    fallback_pages: list[int],
    limit: int,
) -> list[int]:
    """Interleave top financial and tech pages so infographics/charts get visual inspection."""
    if limit <= 0:
        return []
    ordered: list[int] = []
    max_len = max(len(financial_pages), len(tech_pages), len(fallback_pages))
    for i in range(max_len):
        if i < len(financial_pages) and financial_pages[i] not in ordered:
            ordered.append(financial_pages[i])
        if len(ordered) >= limit:
            break
        if i < len(tech_pages) and tech_pages[i] not in ordered:
            ordered.append(tech_pages[i])
        if len(ordered) >= limit:
            break
    for p in fallback_pages:
        if len(ordered) >= limit:
            break
        if p not in ordered:
            ordered.append(p)
    return sorted(ordered[:limit])


def analyze_annual_report(
    source: str | Path | bytes,
    filename: Optional[str] = None,
    mode: Literal["gemini", "heuristic"] = "gemini",
    api_key: Optional[str] = None,
    force_refresh: bool = False,
    cfg: Optional[dict[str, Any]] = None,
) -> tuple[ExtractedBankReport, BankScoreResult]:
    """Run ingestion -> smart filtering -> extraction (cached) -> deterministic scoring."""
    active_cfg = cfg or load_config()
    source_name = filename or (
        Path(source).name
        if not isinstance(source, (bytes, bytearray))
        else "uploaded_report.pdf"
    )
    source_hash = compute_source_hash(source)
    cache_dir = active_cfg.get("project", {}).get("cache_dir", "data/cache")
    cache_path = get_cache_path(cache_dir, source_name, source_hash, mode)

    extracted: Optional[ExtractedBankReport] = None
    if not force_refresh:
        extracted = load_cached_extraction(cache_path)

    if extracted is None:
        filtering_cfg = active_cfg.get("filtering", {})
        gemini_cfg = active_cfg.get("gemini", {})
        min_chars = int(filtering_cfg.get("min_chars_per_page", 80))

        pdf_summary = read_pdf_pages(
            source, min_chars_per_page=min_chars, filename=source_name
        )
        filtered = filter_relevant_pages(pdf_summary.pages, filtering_cfg)
        enrich_pages_with_tables(source, filtered.selected_pages, filename=source_name)

        if mode == "gemini":
            is_mostly_scanned = (
                len(filtered.selected_pages) == 0
                or pdf_summary.scanned_pages >= max(1, int(pdf_summary.total_pages * 0.6))
            )

            page_images: dict[int, bytes] = {}
            if is_mostly_scanned and pdf_summary.total_pages > 0:
                scan_limit = int(gemini_cfg.get("vision_pages_for_scanned_pdf", 16))
                preview_nums = _build_preview_page_numbers(pdf_summary.total_pages, max_previews=16)
                preview_imgs = render_pages_as_jpeg(
                    source, preview_nums, dpi=95, jpg_quality=75, filename=source_name
                )
                chosen_pages = select_pages_visually(
                    preview_images=preview_imgs,
                    total_pages=pdf_summary.total_pages,
                    cfg=active_cfg,
                    api_key=api_key,
                    max_pages=scan_limit,
                )
                page_images = render_pages_as_jpeg(
                    source, chosen_pages, dpi=140, jpg_quality=82, filename=source_name
                )
            else:
                vision_limit = int(gemini_cfg.get("vision_pages_for_text_pdf", 8))
                vision_pages = _pick_priority_vision_pages(
                    filtered.financial_page_numbers,
                    filtered.tech_page_numbers,
                    [p.page_number for p in filtered.selected_pages],
                    limit=vision_limit,
                )
                page_images = render_pages_as_jpeg(
                    source, vision_pages, dpi=115, jpg_quality=78, filename=source_name
                )

            extracted = extract_with_gemini(
                source_name=pdf_summary.source_name,
                total_pages=pdf_summary.total_pages,
                scanned_pages=pdf_summary.scanned_pages,
                filtered=filtered,
                cfg=active_cfg,
                api_key=api_key,
                page_images=page_images,
            )
        else:
            extracted = extract_with_heuristic(
                source_name=pdf_summary.source_name,
                total_pages=pdf_summary.total_pages,
                scanned_pages=pdf_summary.scanned_pages,
                filtered=filtered,
            )

        save_cached_extraction(cache_path, extracted)

    score_result = score_bank_report(extracted, active_cfg)
    return extracted, score_result
