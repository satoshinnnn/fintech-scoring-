"""Hybrid AI & local heuristic extractors with JSON caching."""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.config_loader import resolve_project_path
from src.models import (
    ChannelsAndAdoptionExtraction,
    CoreTechExtraction,
    EvidenceItem,
    ExtractedBankReport,
    ExtractionMetadata,
    FinancialMetricsExtraction,
    GeminiBankPayload,
    QuantitativeMetric,
    StrategicInvestmentExtraction,
)
from src.page_filter import FilteredPagesResult, PageContent

load_dotenv()

_EXTRACTION_SYSTEM_PROMPT = """
You are a senior financial and banking technology analyst evaluating English Annual Reports of Vietnamese commercial banks (e.g., MB Bank, Techcombank, ACB, Vietcombank, TPBank, VPBank, Sacombank, Saigonbank).

Extract ONLY facts supported by the provided filtered annual report pages (both extracted text/tables AND any attached page images such as charts, KPI infographics, or scanned pages). Do NOT invent or assume missing figures.

Scoring depth rubric for qualitative EvidenceItem fields:
- depth = 0: Not mentioned in the provided pages.
- depth = 1: Mentioned only as generic vision/buzzwords without concrete execution.
- depth = 2: Concrete digital product, platform, or initiative is named and launched/deployed.
- depth = 3: Concrete execution backed by quantified KPIs, percentages, user counts, or measurable operational impact.

Metric rules for QuantitativeMetric fields:
- Normalize percentages as plain numbers (e.g., 40.4 for 40.4%, NOT 0.404).
- cir_pct: Cost-to-Income Ratio (CIR). Prefer explicitly stated CIR; if absent but an Income Statement shows both Operating Expenses and Total Operating Income for the report year, compute (Operating Expenses / Total Operating Income * 100) and show the figures in quote.
- casa_pct: Current and Savings Account ratio (CASA). Look for "CASA", "Current and Savings Account", "Demand deposits", or "low-cost deposits". If Balance Sheet/Notes report Demand/Current+Savings deposits and Total Customer Deposits, you may compute (CASA / Total Deposits * 100) and show the figures in quote.
- non_interest_income_pct: Share of Non-Interest Income out of Total Operating Income (%). If not printed directly as a %, check Income Statement tables for Total Operating Income (TOI) and Net Interest Income (NII) (or Net Fee & Commission + other non-interest income) and compute ((TOI - NII) / TOI * 100), showing the exact calculation in quote.
- digital_transaction_ratio_pct: Share of transactions executed via digital/online/mobile channels (%). Check infographics and charts carefully!
- digital_customer_penetration_pct: Share of total customer base active on digital channels (%).
- digital_users_millions: Total active or registered digital banking users expressed in millions (e.g., 30.2 for 30.2 million users).
- If a metric is NOT explicitly found or directly derivable from the pages/images, set disclosed=false and value=null.
- Always attach 1-based page_number / page_numbers and a short verbatim English quote (or chart/table transcription) from the pages.
- In extraction_notes, explicitly note if the PDF appears to be only a Sustainability/ESG report, a summary presentation, or scanned images missing full financial statements.
""".strip()


class VisualPageSelection(BaseModel):
    """Schema for picking informative PDF page numbers from preview thumbnails."""

    selected_pages: list[int] = Field(
        default_factory=list,
        description="Up to 16 1-based PDF page numbers covering Financial Highlights, Income Statement, Balance Sheet, Digital Banking, and IT/Fintech.",
    )
    reason: str = Field(default="", description="Brief rationale for page selection.")


def compute_source_hash(source: str | Path | bytes) -> str:
    """Compute a stable short SHA-256 fingerprint for PDF bytes or file."""
    hasher = hashlib.sha256()
    if isinstance(source, (bytes, bytearray)):
        hasher.update(source)
    else:
        with Path(source).open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
    return hasher.hexdigest()[:12]


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(name).stem).strip("_")
    return slug[:48] or "bank_report"


def get_cache_path(
    cache_dir: str | Path,
    source_name: str,
    source_hash: str,
    mode: Literal["gemini", "heuristic"],
) -> Path:
    resolved_dir = resolve_project_path(cache_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    return resolved_dir / f"{_sanitize_slug(source_name)}_{source_hash}_{mode}_v2.json"


def load_cached_extraction(cache_path: Path) -> Optional[ExtractedBankReport]:
    if not cache_path.exists():
        return None
    report = ExtractedBankReport.model_validate_json(
        cache_path.read_text(encoding="utf-8")
    )
    report.metadata.from_cache = True
    return report


def save_cached_extraction(cache_path: Path, report: ExtractedBankReport) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


def build_context_bundle(pages: list[PageContent], max_chars_per_page: int = 5500) -> str:
    """Format filtered pages and detected tables into a compact prompt bundle."""
    blocks: list[str] = []
    for page in pages:
        text_chunk = page.text[:max_chars_per_page]
        if len(page.text) > max_chars_per_page:
            text_chunk += "\n...[truncated]..."
        block = [f"=== PAGE {page.page_number} ===", text_chunk]
        if page.tables_markdown:
            block.append("--- Detected Tables ---")
            block.extend(page.tables_markdown)
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def _build_gemini_client(cfg: dict[str, Any], api_key: Optional[str] = None):
    from google import genai
    from google.genai import types

    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to .env, pass it in the UI, or use heuristic mode."
        )
    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=45000,
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=0.5,
                max_delay=2.0,
            ),
        ),
    )
    gemini_cfg = cfg.get("gemini", {})
    model_name = str(gemini_cfg.get("model", "gemini-3.8-flash"))
    fallback_models = [
        str(m) for m in gemini_cfg.get("fallback_models", []) if str(m) != model_name
    ]
    return client, [model_name] + fallback_models


def _call_gemini_with_fallback(
    client,
    candidate_models: list[str],
    contents: Any,
    system_instruction: str,
    response_schema: type[BaseModel],
    temperature: float = 0.0,
) -> tuple[Any, str]:
    from google.genai import errors, types

    response = None
    used_model = candidate_models[0]
    last_error: Optional[Exception] = None

    for idx, candidate in enumerate(candidate_models):
        try:
            response = client.models.generate_content(
                model=candidate,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                ),
            )
            used_model = candidate
            break
        except errors.APIError as exc:
            last_error = exc
            if exc.code in (404, 429, 500, 503, 504) and idx < len(candidate_models) - 1:
                time.sleep(1.0)
                continue
            raise

    if response is None:
        raise RuntimeError(
            f"All Gemini candidate models failed ({candidate_models}). Last error: {last_error}"
        )
    return response, used_model


def select_pages_visually(
    preview_images: dict[int, bytes],
    total_pages: int,
    cfg: dict[str, Any],
    api_key: Optional[str] = None,
    max_pages: int = 16,
) -> list[int]:
    """Use Gemini Vision on preview thumbnails (TOC + samples) to locate target pages in scanned PDFs."""
    from google.genai import types

    if not preview_images:
        return []

    client, candidate_models = _build_gemini_client(cfg, api_key=api_key)
    contents: list[Any] = [
        (
            f"You are inspecting low-resolution preview pages from a {total_pages}-page scanned bank Annual Report. "
            f"Using any visible Table of Contents or section headings (accounting for cover-page offset if visible), "
            f"return up to {max_pages} 1-based PDF page numbers most likely to contain: "
            f"Financial Highlights, Key Ratios (CIR, CASA), Income Statement, Balance Sheet, Digital Banking, Mobile App, eKYC, Cloud, AI, APIs, Cybersecurity, and IT Investment."
        )
    ]
    for pnum in sorted(preview_images.keys()):
        contents.append(f"=== PDF PAGE {pnum} ===")
        contents.append(types.Part.from_bytes(data=preview_images[pnum], mime_type="image/jpeg"))

    try:
        response, _ = _call_gemini_with_fallback(
            client=client,
            candidate_models=candidate_models,
            contents=contents,
            system_instruction="Return only valid 1-based PDF page numbers within the document range.",
            response_schema=VisualPageSelection,
            temperature=0.0,
        )
        parsed = getattr(response, "parsed", None)
        if not isinstance(parsed, VisualPageSelection) and response.text:
            parsed = VisualPageSelection.model_validate_json(response.text)
        pages = [
            p for p in (parsed.selected_pages if parsed else [])
            if 1 <= int(p) <= total_pages
        ]
        # Preserve order and deduplicate
        deduped = list(dict.fromkeys(int(p) for p in pages))[:max_pages]
        if deduped:
            return deduped
    except Exception:
        pass

    # Fallback: stratified sample across the scanned report
    if total_pages <= max_pages:
        return list(range(1, total_pages + 1))
    step = (total_pages - 1) / (max_pages - 1)
    return sorted({1 + round(i * step) for i in range(max_pages)})


def extract_with_gemini(
    source_name: str,
    total_pages: int,
    scanned_pages: int,
    filtered: FilteredPagesResult,
    cfg: dict[str, Any],
    api_key: Optional[str] = None,
    page_images: Optional[dict[int, bytes]] = None,
) -> ExtractedBankReport:
    """Extract structured bank Fintech data from filtered pages (text + optional page images) via Gemini."""
    from google.genai import types

    client, candidate_models = _build_gemini_client(cfg, api_key=api_key)
    gemini_cfg = cfg.get("gemini", {})
    temperature = float(gemini_cfg.get("temperature", 0.0))
    max_chars = int(gemini_cfg.get("max_chars_per_page", 12000))

    pages_by_num = {p.page_number: p for p in filtered.selected_pages}
    image_map = page_images or {}
    all_page_nums = sorted(set(pages_by_num.keys()) | set(image_map.keys()))

    contents: list[Any] = [
        (
            f"Source filename: {source_name}\n"
            f"Total report pages: {total_pages} (scanned/image-only pages: {scanned_pages}; "
            f"inspecting {len(all_page_nums)} selected pages, with {len(image_map)} visual page images attached).\n\n"
            f"Analyze the pages below (both text/tables and attached page images/infographics) and populate the JSON schema accurately:"
        )
    ]

    for pnum in all_page_nums:
        page_obj = pages_by_num.get(pnum)
        text_parts: list[str] = [f"=== PAGE {pnum} ==="]
        if page_obj and page_obj.text:
            chunk = page_obj.text[:max_chars]
            if len(page_obj.text) > max_chars:
                chunk += "\n...[truncated]..."
            text_parts.append(chunk)
            if page_obj.tables_markdown:
                text_parts.append("--- Detected Tables ---")
                text_parts.extend(page_obj.tables_markdown)
        elif pnum in image_map:
            text_parts.append("[Scanned/image page — read content directly from the attached page image]")

        contents.append("\n".join(text_parts))
        if pnum in image_map:
            contents.append(
                types.Part.from_bytes(data=image_map[pnum], mime_type="image/jpeg")
            )

    response, used_model = _call_gemini_with_fallback(
        client=client,
        candidate_models=candidate_models,
        contents=contents,
        system_instruction=_EXTRACTION_SYSTEM_PROMPT,
        response_schema=GeminiBankPayload,
        temperature=temperature,
    )

    if getattr(response, "parsed", None) is not None and isinstance(
        response.parsed, GeminiBankPayload
    ):
        payload = response.parsed
    elif response.text:
        payload = GeminiBankPayload.model_validate_json(response.text)
    else:
        raise RuntimeError("Gemini API returned an empty response.")

    metadata = ExtractionMetadata(
        source_file=source_name,
        total_pages=total_pages,
        scanned_pages=scanned_pages,
        selected_tech_pages=filtered.tech_page_numbers,
        selected_financial_pages=filtered.financial_page_numbers,
        pages_sent_to_extractor=all_page_nums,
        extractor_mode="gemini",
        model_name=used_model,
        from_cache=False,
    )
    return ExtractedBankReport(**payload.model_dump(), metadata=metadata)


# ---------------------------------------------------------------------------
# Offline Heuristic Extractor (Zero-API fallback & deterministic baseline)
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(20[1-3]\d)\b")
_QUANT_HINT_RE = re.compile(
    r"(\b\d+(?:[.,]\d+)?\s*%|\b\d+(?:[.,]\d+)?\s*(?:million|billion|trillion)\b)",
    re.IGNORECASE,
)
_DEPLOY_HINT_RE = re.compile(
    r"\b(launch(?:ed)?|deploy(?:ed)?|implement(?:ed)?|platform|app|system|engine|certified|iso\s*27001|portal)\b",
    re.IGNORECASE,
)


def _infer_bank_name(source_name: str, pages: list[PageContent]) -> str:
    stem = Path(source_name).stem.upper()
    known = {
        "MB": "MB Bank (MBB)",
        "MBB": "MB Bank (MBB)",
        "TCB": "Techcombank (TCB)",
        "TECHCOMBANK": "Techcombank (TCB)",
        "ACB": "Asia Commercial Bank (ACB)",
        "VCB": "Vietcombank (VCB)",
        "VIETCOMBANK": "Vietcombank (VCB)",
        "TPB": "TPBank (TPB)",
        "TPBANK": "TPBank (TPB)",
        "VPB": "VPBank (VPB)",
        "VPBANK": "VPBank (VPB)",
        "BIDV": "BIDV",
        "CTG": "VietinBank (CTG)",
        "VIETINBANK": "VietinBank (CTG)",
    }
    for token, label in known.items():
        if token in stem:
            return label
    for page in pages[:3]:
        for token, label in known.items():
            if token in page.text.upper():
                return label
    return Path(source_name).stem


def _infer_report_year(source_name: str, pages: list[PageContent]) -> Optional[int]:
    match = _YEAR_RE.search(source_name)
    if match:
        return int(match.group(1))
    for page in pages[:3]:
        m = _YEAR_RE.search(page.text)
        if m:
            return int(m.group(1))
    return None


def _extract_snippet(text: str, start: int, end: int, radius: int = 90) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return " ".join(text[lo:hi].split())


def _extract_metric_by_patterns(
    pages: list[PageContent],
    patterns: list[str],
    unit: str,
    min_val: float,
    max_val: float,
) -> QuantitativeMetric:
    for page in pages:
        for pat in patterns:
            regex = re.compile(pat, re.IGNORECASE)
            match = regex.search(page.text)
            if not match:
                continue
            try:
                val = float(match.group(1).replace(",", "."))
            except (ValueError, IndexError):
                continue
            if min_val <= val <= max_val:
                return QuantitativeMetric(
                    value=val,
                    unit=unit,
                    disclosed=True,
                    page_number=page.page_number,
                    quote=_extract_snippet(page.text, match.start(), match.end()),
                )
    return QuantitativeMetric(disclosed=False, unit=unit)


def _assess_evidence(pages: list[PageContent], keywords: list[str], label: str) -> EvidenceItem:
    matched_pages: list[int] = []
    best_depth = 0
    best_quote: Optional[str] = None

    for page in pages:
        text_lower = page.text.lower()
        for kw in keywords:
            idx = text_lower.find(kw.lower())
            if idx == -1:
                continue
            if page.page_number not in matched_pages:
                matched_pages.append(page.page_number)
            window = _extract_snippet(page.text, idx, idx + len(kw), radius=140)
            depth = 1
            if _DEPLOY_HINT_RE.search(window):
                depth = 2
            if _QUANT_HINT_RE.search(window) and (depth >= 2 or len(matched_pages) >= 1):
                depth = 3
            if depth > best_depth:
                best_depth = depth
                best_quote = window

    if best_depth == 0:
        return EvidenceItem(depth=0, summary=f"No explicit mention of {label} in filtered pages.")
    return EvidenceItem(
        depth=best_depth,
        summary=f"Detected {label} disclosures across {len(matched_pages)} filtered page(s) (heuristic depth {best_depth}/3).",
        page_numbers=matched_pages[:5],
        quote=best_quote,
    )


def extract_with_heuristic(
    source_name: str,
    total_pages: int,
    scanned_pages: int,
    filtered: FilteredPagesResult,
) -> ExtractedBankReport:
    """Offline rule-based fallback extractor when Gemini API is unavailable."""
    pages = filtered.selected_pages

    channels = ChannelsAndAdoptionExtraction(
        mobile_and_ekyc=_assess_evidence(
            pages, ["ekyc", "mobile app", "mobile banking", "digital onboarding", "app"], "Mobile Banking & eKYC"
        ),
        digital_payments=_assess_evidence(
            pages, ["qr", "contactless", "cashless", "digital payment", "napas", "ewallet", "e-wallet"], "Digital Payments"
        ),
        digital_transaction_ratio_pct=_extract_metric_by_patterns(
            pages,
            [
                r"(?:digital|online|electronic)\s+(?:channel\s+)?transactions?[^\n.%]{0,45}?(\d{2}(?:[.,]\d+)?)\s*%",
                r"(\d{2}(?:[.,]\d+)?)\s*%\s+(?:of\s+)?(?:total\s+|retail\s+)?transactions?\s+(?:via|through|on)\s+digital",
            ],
            unit="%",
            min_val=1.0,
            max_val=100.0,
        ),
        digital_customer_penetration_pct=_extract_metric_by_patterns(
            pages,
            [
                r"digital(?:ly)?\s+active\s+customers?[^\n.%]{0,40}?(\d{1,3}(?:[.,]\d+)?)\s*%",
            ],
            unit="%",
            min_val=1.0,
            max_val=100.0,
        ),
        digital_users_millions=_extract_metric_by_patterns(
            pages,
            [
                r"(\d+(?:[.,]\d+)?)\s*million\s+(?:active\s+)?(?:digital|mobile|app)\s+(?:users|customers)",
                r"(?:digital|mobile)\s+(?:users|customers)[^\n]{0,35}?(\d+(?:[.,]\d+)?)\s*million",
            ],
            unit="million_users",
            min_val=0.1,
            max_val=100.0,
        ),
    )

    core_tech = CoreTechExtraction(
        ai_ml_data=_assess_evidence(
            pages, ["artificial intelligence", "generative ai", "genai", "machine learning", "big data", "data lake", "ai"], "AI & Data Analytics"
        ),
        cloud_core_modernization=_assess_evidence(
            pages, ["cloud", "core banking", "microservices", "aws", "azure", "hybrid cloud"], "Cloud & Core Modernization"
        ),
        open_banking_apis=_assess_evidence(
            pages, ["open api", "open banking", "baas", "banking-as-a-service", "embedded finance", "api"], "Open Banking & APIs"
        ),
        cybersecurity_trust=_assess_evidence(
            pages, ["cybersecurity", "information security", "iso 27001", "pci-dss", "zero trust", "biometric"], "Cybersecurity & Trust"
        ),
        fintech_ecosystem_rd=_assess_evidence(
            pages, ["fintech", "innovation lab", "blockchain", "ecosystem", "partnership"], "Fintech Ecosystem & R&D"
        ),
    )

    financials = FinancialMetricsExtraction(
        cir_pct=_extract_metric_by_patterns(
            pages,
            [
                r"(?:cost[- ]to[- ]income(?:\s+ratio)?|\bCIR\b)[^\n%]{0,45}?(\d{2}(?:[.,]\d+)?)\s*%",
            ],
            unit="%",
            min_val=10.0,
            max_val=95.0,
        ),
        casa_pct=_extract_metric_by_patterns(
            pages,
            [
                r"(?:\bCASA\b(?:\s+ratio)?|current\s+and\s+savings\s+account)[^\n%]{0,45}?(\d{1,2}(?:[.,]\d+)?)\s*%",
            ],
            unit="%",
            min_val=1.0,
            max_val=90.0,
        ),
        non_interest_income_pct=_extract_metric_by_patterns(
            pages,
            [
                r"(?:non[- ]interest\s+income(?:\s+share|\s+ratio)?|net\s+fee\s+and\s+commission[^\n%]{0,25}ratio)[^\n%]{0,45}?(\d{1,2}(?:[.,]\d+)?)\s*%",
            ],
            unit="%",
            min_val=1.0,
            max_val=90.0,
        ),
    )

    strategic = StrategicInvestmentExtraction(
        tech_investment_disclosure=_assess_evidence(
            pages, ["technology investment", "it investment", "it expenditure", "computer software", "digital investment", "tech talent"], "IT & Tech Investment"
        ),
        it_spend_or_software_value=QuantitativeMetric(disclosed=False),
        tech_staff_share_pct=QuantitativeMetric(disclosed=False, unit="%"),
    )

    metadata = ExtractionMetadata(
        source_file=source_name,
        total_pages=total_pages,
        scanned_pages=scanned_pages,
        selected_tech_pages=filtered.tech_page_numbers,
        selected_financial_pages=filtered.financial_page_numbers,
        pages_sent_to_extractor=[p.page_number for p in pages],
        extractor_mode="heuristic",
        model_name="local-regex-heuristic",
        from_cache=False,
    )

    notes = "Extracted locally via offline heuristic rules (no Gemini API key used)."
    if not pages and scanned_pages >= max(1, total_pages // 2):
        notes = (
            f"PDF appears to be image-scanned ({scanned_pages}/{total_pages} pages lack text). "
            "Switch to Hybrid AI (Gemini) mode to inspect scanned pages visually."
        )

    return ExtractedBankReport(
        bank_name=_infer_bank_name(source_name, pages),
        report_year=_infer_report_year(source_name, pages),
        currency="VND",
        channels_and_adoption=channels,
        core_tech_and_innovation=core_tech,
        financial_metrics=financials,
        strategic_investment=strategic,
        extraction_notes=notes,
        metadata=metadata,
    )
