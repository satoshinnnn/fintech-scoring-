"""Unit and integration tests for page filtering, scoring, and heuristic PDF pipeline."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from src.config_loader import load_config
from src.models import (
    ChannelsAndAdoptionExtraction,
    CoreTechExtraction,
    EvidenceItem,
    ExtractedBankReport,
    ExtractionMetadata,
    FinancialMetricsExtraction,
    QuantitativeMetric,
    StrategicInvestmentExtraction,
)
from src.page_filter import PageContent, filter_relevant_pages
from src.pdf_reader import render_pages_as_jpeg
from src.pipeline import (
    _build_preview_page_numbers,
    _pick_priority_vision_pages,
    analyze_annual_report,
)
from src.scorer import score_bank_report


def test_page_filter_prioritizes_real_content_over_toc_and_scanned():
    cfg = load_config()["filtering"]
    pages = [
        PageContent(
            page_number=1,
            text="Annual Report 2024",
            char_count=18,
            is_scanned_suspect=True,
        ),
        PageContent(
            page_number=2,
            text=(
                "Table of Contents ..... 4\n"
                "Digital Transformation ..... 12\n"
                "Financial Highlights ..... 25\n"
                "Cloud and Artificial Intelligence ..... 30\n"
                "CIR and CASA ..... 40\n"
            ),
            char_count=180,
            is_scanned_suspect=False,
        ),
        PageContent(
            page_number=12,
            text=(
                "Digital Transformation Strategy: In 2024 we deployed eKYC digital onboarding on our "
                "Mobile App, migrated core workloads to Cloud microservices, integrated Open API and "
                "Banking-as-a-Service (BaaS), and launched Generative AI chatbots with ISO 27001 "
                "cybersecurity certification. 96.5% of retail transactions ran through digital channels."
            ),
            char_count=350,
            is_scanned_suspect=False,
        ),
        PageContent(
            page_number=25,
            text=(
                "Financial Highlights & Key Performance Indicators: "
                "Total Operating Income rose 18.2%. Cost-to-Income Ratio (CIR) improved to 29.5%. "
                "Current and Savings Account (CASA) ratio reached 39.8% driven by mobile ecosystem. "
                "Non-interest income ratio stood at 28.4%. Net fee and commission income grew 22%."
            ),
            char_count=320,
            is_scanned_suspect=False,
        ),
    ]

    result = filter_relevant_pages(pages, cfg)
    selected_nums = [p.page_number for p in result.selected_pages]

    assert 1 not in selected_nums
    assert 12 in result.tech_page_numbers
    assert 25 in result.financial_page_numbers
    assert selected_nums.index(12) < len(selected_nums)
    assert result.page_scores[12]["tech_score"] > result.page_scores[2]["tech_score"]


def _make_dummy_report(
    bank_name: str,
    depth: int,
    cir: float | None,
    casa: float | None,
    non_int: float | None,
    digital_tx: float | None,
    users_m: float | None,
) -> ExtractedBankReport:
    ev = lambda quote: EvidenceItem(
        depth=depth,
        summary=f"Depth {depth} evidence",
        page_numbers=[10] if depth > 0 else [],
        quote=quote if depth > 0 else None,
    )
    qm = lambda val, unit="%": QuantitativeMetric(
        value=val,
        unit=unit,
        disclosed=val is not None,
        page_number=20 if val is not None else None,
        quote=f"{val}{unit}" if val is not None else None,
    )
    return ExtractedBankReport(
        bank_name=bank_name,
        report_year=2024,
        channels_and_adoption=ChannelsAndAdoptionExtraction(
            mobile_and_ekyc=ev("Launched eKYC mobile app"),
            digital_payments=ev("QR and NAPAS instant payment"),
            digital_transaction_ratio_pct=qm(digital_tx),
            digital_users_millions=qm(users_m, unit="million_users"),
        ),
        core_tech_and_innovation=CoreTechExtraction(
            ai_ml_data=ev("AI credit scoring engine"),
            cloud_core_modernization=ev("Hybrid cloud migration"),
            open_banking_apis=ev("Open API portal"),
            cybersecurity_trust=ev("ISO 27001 certified SOC"),
            fintech_ecosystem_rd=ev("Fintech innovation lab"),
        ),
        financial_metrics=FinancialMetricsExtraction(
            cir_pct=qm(cir),
            casa_pct=qm(casa),
            non_interest_income_pct=qm(non_int),
        ),
        strategic_investment=StrategicInvestmentExtraction(
            tech_investment_disclosure=ev("Invested VND 2,000bn in IT"),
            it_spend_or_software_value=qm(2000.0 if depth == 3 else None, unit="VND_billion"),
        ),
        metadata=ExtractionMetadata(
            source_file=f"{bank_name}.pdf",
            total_pages=150,
            scanned_pages=0,
            pages_sent_to_extractor=[10, 20],
            extractor_mode="gemini",
        ),
    )


def test_scorer_separates_fintech_leader_from_buzzword_bank():
    cfg = load_config()
    leader = _make_dummy_report(
        "MB Bank", depth=3, cir=28.5, casa=39.5, non_int=31.0, digital_tx=98.6, users_m=30.2
    )
    buzzword = _make_dummy_report(
        "Traditional Bank", depth=1, cir=49.0, casa=12.0, non_int=11.0, digital_tx=None, users_m=None
    )

    leader_score = score_bank_report(leader, cfg)
    buzzword_score = score_bank_report(buzzword, cfg)

    assert leader_score.total_score >= 90.0
    assert buzzword_score.total_score < 35.0
    assert leader_score.substantive_ratio_pct == 100.0
    assert buzzword_score.substantive_ratio_pct == 0.0
    assert leader_score.data_completeness_pct > buzzword_score.data_completeness_pct


def test_scorer_handles_missing_metrics_gracefully():
    cfg = load_config()
    sparse = _make_dummy_report(
        "Sparse Bank", depth=0, cir=None, casa=None, non_int=None, digital_tx=None, users_m=None
    )
    res = score_bank_report(sparse, cfg)
    assert res.total_score == 0.0
    assert res.data_completeness_pct == 0.0


def test_end_to_end_pdf_pipeline_heuristic_and_cache(tmp_path: Path):
    cfg = load_config()
    cfg["project"]["cache_dir"] = str(tmp_path / "cache")

    pdf_path = tmp_path / "TCB_2024_Annual_Report.pdf"
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text((72, 72), "Techcombank Annual Report 2024\nCover Page")

    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Digital Transformation & Technology Highlights:\n"
        "We deployed eKYC digital onboarding on our Mobile Banking app and scaled\n"
        "Cloud microservices with Open API integration and AI credit scoring.\n"
        "Digital channel transactions reached 91.2% of retail volume with 15.4 million digital users.\n"
        "Our ISO 27001 cybersecurity center protects contactless QR payments.\n"
        "We invested heavily in technology investment and fintech partnerships.",
    )

    p3 = doc.new_page()
    p3.insert_text(
        (72, 72),
        "Financial Highlights 2024:\n"
        "Cost-to-income ratio (CIR) stood at 32.7%.\n"
        "Current and savings account (CASA) ratio reached 40.9%.\n"
        "Non-interest income ratio was 26.5%.",
    )

    doc.save(pdf_path)
    doc.close()

    extracted_1, score_1 = analyze_annual_report(
        pdf_path, mode="heuristic", cfg=cfg
    )
    assert extracted_1.metadata.from_cache is False
    assert extracted_1.bank_name == "Techcombank (TCB)"
    assert extracted_1.report_year == 2024
    assert extracted_1.financial_metrics.cir_pct.value == 32.7
    assert extracted_1.financial_metrics.casa_pct.value == 40.9
    assert extracted_1.channels_and_adoption.digital_transaction_ratio_pct.value == 91.2
    assert score_1.total_score > 60.0

    # Second run should load cleanly from cache
    extracted_2, score_2 = analyze_annual_report(
        pdf_path, mode="heuristic", cfg=cfg
    )
    assert extracted_2.metadata.from_cache is True
    assert score_2.total_score == score_1.total_score


def test_vision_helpers_and_scanned_pdf_fallback(tmp_path: Path):
    cfg = load_config()
    cfg["project"]["cache_dir"] = str(tmp_path / "cache")

    # Empty image-only / scanned PDF simulation
    scanned_pdf = tmp_path / "SBG_2025.pdf"
    doc = pymupdf.open()
    for _ in range(5):
        doc.new_page()
    doc.save(scanned_pdf)
    doc.close()

    rendered = render_pages_as_jpeg(scanned_pdf, [1, 3, 5], dpi=95)
    assert sorted(rendered.keys()) == [1, 3, 5]
    assert all(len(img) > 100 for img in rendered.values())

    previews = _build_preview_page_numbers(total_pages=77, max_previews=16)
    assert len(previews) <= 16
    assert previews[0] == 1 and previews[-1] == 77

    priority = _pick_priority_vision_pages([40, 39], [9, 16, 40], [9, 16, 39, 40, 54], limit=4)
    assert priority == [9, 16, 39, 40]

    extracted, score_res = analyze_annual_report(scanned_pdf, mode="heuristic", cfg=cfg)
    assert extracted.metadata.scanned_pages == 5
    assert "image-scanned" in (extracted.extraction_notes or "")
    assert score_res.total_score == 0.0
