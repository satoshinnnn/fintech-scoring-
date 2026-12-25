"""Deterministic Fintech scoring engine driven by config.yaml."""

from __future__ import annotations

from typing import Any, Optional

from src.models import (
    BankScoreResult,
    EvidenceItem,
    ExtractedBankReport,
    PillarScore,
    QuantitativeMetric,
    SubCriterionScore,
)


def _normalize_weights(weights: dict[str, float], target_sum: float) -> dict[str, float]:
    total = sum(float(v) for v in weights.values())
    if total <= 0:
        equal = target_sum / max(len(weights), 1)
        return {k: equal for k in weights}
    return {k: (float(v) / total) * target_sum for k, v in weights.items()}


def _score_threshold(value: float, threshold_cfg: dict[str, Any]) -> float:
    """Return a ratio in [0, 1] for a numeric metric against configured tiers."""
    direction = threshold_cfg.get("direction", "higher_better")
    tiers = threshold_cfg.get("tiers", [])

    if direction == "lower_better":
        sorted_tiers = sorted(tiers, key=lambda t: float(t["max"]))
        for tier in sorted_tiers:
            if value <= float(tier["max"]):
                return float(tier["ratio"])
        return float(sorted_tiers[-1]["ratio"]) if sorted_tiers else 0.0

    sorted_tiers = sorted(tiers, key=lambda t: float(t["min"]), reverse=True)
    for tier in sorted_tiers:
        if value >= float(tier["min"]):
            return float(tier["ratio"])
    return float(sorted_tiers[-1]["ratio"]) if sorted_tiers else 0.0


def _score_evidence_item(
    key: str,
    label: str,
    item: EvidenceItem,
    max_score: float,
) -> SubCriterionScore:
    ratio = max(0, min(item.depth, 3)) / 3.0
    score = round(ratio * max_score, 2)
    return SubCriterionScore(
        key=key,
        label=label,
        score=score,
        max_score=round(max_score, 2),
        disclosed=item.depth > 0,
        detail=f"Depth {item.depth}/3 — {item.summary}" if item.summary else f"Depth {item.depth}/3",
        pages=item.page_numbers,
        quote=item.quote,
    )


def _score_quant_metric(
    key: str,
    label: str,
    metric: QuantitativeMetric,
    max_score: float,
    threshold_cfg: dict[str, Any],
) -> SubCriterionScore:
    if not metric.disclosed or metric.value is None:
        return SubCriterionScore(
            key=key,
            label=label,
            score=0.0,
            max_score=round(max_score, 2),
            disclosed=False,
            detail="Not disclosed in filtered pages",
            pages=[],
            quote=None,
        )

    ratio = _score_threshold(metric.value, threshold_cfg)
    score = round(ratio * max_score, 2)
    unit_suffix = "%" if metric.unit == "%" else f" {metric.unit or ''}".rstrip()
    return SubCriterionScore(
        key=key,
        label=label,
        score=score,
        max_score=round(max_score, 2),
        disclosed=True,
        detail=f"Reported: {metric.value}{unit_suffix} (tier ratio {ratio:.2f})",
        pages=[metric.page_number] if metric.page_number else [],
        quote=metric.quote,
    )


def _compute_grade(total_score: float) -> str:
    if total_score >= 85:
        return "A+ (Fintech Leader)"
    if total_score >= 75:
        return "A (Advanced Digital)"
    if total_score >= 65:
        return "B+ (Strong Progress)"
    if total_score >= 50:
        return "B (Developing)"
    if total_score >= 35:
        return "C (Early Stage)"
    return "D (Traditional / Minimal)"


def score_bank_report(
    report: ExtractedBankReport,
    cfg: dict[str, Any],
) -> BankScoreResult:
    """Compute transparent 100-point Fintech score from an ExtractedBankReport."""
    scoring_cfg = cfg["scoring"]
    pillar_weights = _normalize_weights(scoring_cfg["pillar_weights"], 100.0)
    sub_cfg = scoring_cfg["sub_weights"]
    thresholds = scoring_cfg["thresholds"]

    # --- Pillar 1: Digital Channels & Adoption ---
    p1_max = pillar_weights["digital_channels_adoption"]
    p1_subs = _normalize_weights(sub_cfg["digital_channels_adoption"], p1_max)
    ch = report.channels_and_adoption

    s_mobile = _score_evidence_item(
        "mobile_and_ekyc", "Mobile Banking & eKYC", ch.mobile_and_ekyc, p1_subs["mobile_and_ekyc"]
    )

    # Blend qualitative payments evidence (40%) + quantitative digital tx share (60%)
    pay_max = p1_subs["digital_payments"]
    pay_qual_ratio = max(0, min(ch.digital_payments.depth, 3)) / 3.0
    tx_metric = ch.digital_transaction_ratio_pct
    if tx_metric.disclosed and tx_metric.value is not None:
        tx_ratio = _score_threshold(tx_metric.value, thresholds["digital_transaction_ratio_pct"])
        pay_ratio = 0.4 * pay_qual_ratio + 0.6 * tx_ratio
        pay_detail = (
            f"Payments depth {ch.digital_payments.depth}/3; "
            f"Digital tx ratio {tx_metric.value}%"
        )
        pay_pages = sorted(
            set(ch.digital_payments.page_numbers + ([tx_metric.page_number] if tx_metric.page_number else []))
        )
        pay_quote = tx_metric.quote or ch.digital_payments.quote
        pay_disclosed = True
    else:
        # Cap qualitative-only fallback at 65% of max when exact % digital tx is undisclosed
        pay_ratio = pay_qual_ratio * 0.65
        pay_detail = (
            f"Payments depth {ch.digital_payments.depth}/3 "
            "(% digital transactions not disclosed)"
        )
        pay_pages = ch.digital_payments.page_numbers
        pay_quote = ch.digital_payments.quote
        pay_disclosed = ch.digital_payments.depth > 0

    s_payments = SubCriterionScore(
        key="digital_payments",
        label="Digital Payments & Transaction Shift",
        score=round(pay_ratio * pay_max, 2),
        max_score=round(pay_max, 2),
        disclosed=pay_disclosed,
        detail=pay_detail,
        pages=pay_pages,
        quote=pay_quote,
    )

    # Customer penetration: prefer % active customers; fallback to million digital users
    pen_max = p1_subs["digital_customer_penetration"]
    if ch.digital_customer_penetration_pct.disclosed and ch.digital_customer_penetration_pct.value is not None:
        s_pen = _score_quant_metric(
            "digital_customer_penetration",
            "Digital Customer Penetration",
            ch.digital_customer_penetration_pct,
            pen_max,
            thresholds["digital_customer_penetration_pct"],
        )
    elif ch.digital_users_millions.disclosed and ch.digital_users_millions.value is not None:
        s_pen = _score_quant_metric(
            "digital_customer_penetration",
            "Digital Customer Base (M users)",
            ch.digital_users_millions,
            pen_max,
            thresholds["digital_users_millions"],
        )
    else:
        s_pen = SubCriterionScore(
            key="digital_customer_penetration",
            label="Digital Customer Penetration",
            score=0.0,
            max_score=round(pen_max, 2),
            disclosed=False,
            detail="Neither % active customers nor user count disclosed",
        )

    p1_list = [s_mobile, s_payments, s_pen]
    pillar_1 = PillarScore(
        key="digital_channels_adoption",
        label="1. Digital Channels & Adoption",
        score=round(sum(s.score for s in p1_list), 2),
        max_score=round(p1_max, 2),
        sub_scores=p1_list,
    )

    # --- Pillar 2: Core Technology & Innovation ---
    p2_max = pillar_weights["core_tech_innovation"]
    p2_subs = _normalize_weights(sub_cfg["core_tech_innovation"], p2_max)
    ct = report.core_tech_and_innovation
    p2_list = [
        _score_evidence_item("ai_ml_data", "AI, ML & Data Analytics", ct.ai_ml_data, p2_subs["ai_ml_data"]),
        _score_evidence_item("cloud_core_modernization", "Cloud & Core Modernization", ct.cloud_core_modernization, p2_subs["cloud_core_modernization"]),
        _score_evidence_item("open_banking_apis", "Open Banking & APIs", ct.open_banking_apis, p2_subs["open_banking_apis"]),
        _score_evidence_item("cybersecurity_trust", "Cybersecurity & Digital Trust", ct.cybersecurity_trust, p2_subs["cybersecurity_trust"]),
        _score_evidence_item("fintech_ecosystem_rd", "Fintech Ecosystem & R&D", ct.fintech_ecosystem_rd, p2_subs["fintech_ecosystem_rd"]),
    ]
    pillar_2 = PillarScore(
        key="core_tech_innovation",
        label="2. Core Technology & Innovation",
        score=round(sum(s.score for s in p2_list), 2),
        max_score=round(p2_max, 2),
        sub_scores=p2_list,
    )

    # --- Pillar 3: Digital-Linked Financials ---
    p3_max = pillar_weights["digital_linked_financials"]
    p3_subs = _normalize_weights(sub_cfg["digital_linked_financials"], p3_max)
    fm = report.financial_metrics
    p3_list = [
        _score_quant_metric("cir_pct", "Cost-to-Income Ratio (CIR)", fm.cir_pct, p3_subs["cir_pct"], thresholds["cir_pct"]),
        _score_quant_metric("casa_pct", "CASA Ratio", fm.casa_pct, p3_subs["casa_pct"], thresholds["casa_pct"]),
        _score_quant_metric("non_interest_income_pct", "Non-Interest / Fee Income Share", fm.non_interest_income_pct, p3_subs["non_interest_income_pct"], thresholds["non_interest_income_pct"]),
    ]
    pillar_3 = PillarScore(
        key="digital_linked_financials",
        label="3. Digital-Linked Financials",
        score=round(sum(s.score for s in p3_list), 2),
        max_score=round(p3_max, 2),
        sub_scores=p3_list,
    )

    # --- Pillar 4: Tech Investment & Substantiveness (Anti-Buzzword) ---
    p4_max = pillar_weights["tech_investment_substantiveness"]
    p4_subs = _normalize_weights(sub_cfg["tech_investment_substantiveness"], p4_max)
    si = report.strategic_investment

    inv_max = p4_subs["tech_investment_disclosure"]
    inv_ratio = max(0, min(si.tech_investment_disclosure.depth, 3)) / 3.0
    extra_notes: list[str] = []
    if si.it_spend_or_software_value.disclosed and si.it_spend_or_software_value.value is not None:
        inv_ratio = min(1.0, max(inv_ratio, 0.85) + 0.15)
        extra_notes.append(
            f"IT/Software spend: {si.it_spend_or_software_value.value} {si.it_spend_or_software_value.unit or ''}".strip()
        )
    if si.tech_staff_share_pct.disclosed and si.tech_staff_share_pct.value is not None:
        inv_ratio = min(1.0, max(inv_ratio, 0.85) + 0.15)
        extra_notes.append(f"Tech staff share: {si.tech_staff_share_pct.value}%")

    inv_detail = f"Depth {si.tech_investment_disclosure.depth}/3"
    if extra_notes:
        inv_detail += " | " + "; ".join(extra_notes)
    elif si.tech_investment_disclosure.summary:
        inv_detail += f" — {si.tech_investment_disclosure.summary}"

    s_inv = SubCriterionScore(
        key="tech_investment_disclosure",
        label="IT Spend & Tech Talent Disclosure",
        score=round(inv_ratio * inv_max, 2),
        max_score=round(inv_max, 2),
        disclosed=si.tech_investment_disclosure.depth > 0 or bool(extra_notes),
        detail=inv_detail,
        pages=si.tech_investment_disclosure.page_numbers,
        quote=si.tech_investment_disclosure.quote or si.it_spend_or_software_value.quote,
    )

    # Substantiveness across all 8 qualitative disclosures
    qual_items = [
        ch.mobile_and_ekyc,
        ch.digital_payments,
        ct.ai_ml_data,
        ct.cloud_core_modernization,
        ct.open_banking_apis,
        ct.cybersecurity_trust,
        ct.fintech_ecosystem_rd,
        si.tech_investment_disclosure,
    ]
    mentioned = [item for item in qual_items if item.depth >= 1]
    if mentioned:
        # Depth 1 (buzzword) = 0.0, Depth 2 (concrete product) = 0.75, Depth 3 (quantified KPI) = 1.0
        item_credits = [1.0 if item.depth >= 3 else (0.75 if item.depth == 2 else 0.0) for item in mentioned]
        substantive_ratio = sum(item_credits) / len(mentioned)
    else:
        substantive_ratio = 0.0

    sub_ratio_max = p4_subs["substantive_disclosure_ratio"]
    s_sub_ratio = SubCriterionScore(
        key="substantive_disclosure_ratio",
        label="Substantive vs. Buzzword Ratio",
        score=round(substantive_ratio * sub_ratio_max, 2),
        max_score=round(sub_ratio_max, 2),
        disclosed=bool(mentioned),
        detail=(
            f"{sum(1 for i in mentioned if i.depth >= 2)}/{len(mentioned)} mentioned themes "
            f"backed by concrete products/KPIs ({substantive_ratio * 100:.0f}%)"
            if mentioned
            else "No qualitative Fintech disclosures detected"
        ),
    )

    p4_list = [s_inv, s_sub_ratio]
    pillar_4 = PillarScore(
        key="tech_investment_substantiveness",
        label="4. Tech Investment & Substantiveness",
        score=round(sum(s.score for s in p4_list), 2),
        max_score=round(p4_max, 2),
        sub_scores=p4_list,
    )

    pillars = [pillar_1, pillar_2, pillar_3, pillar_4]
    total_score = round(sum(p.score for p in pillars), 2)

    all_subs = [sub for p in pillars for sub in p.sub_scores]
    disclosed_count = sum(1 for sub in all_subs if sub.disclosed)
    completeness = round((disclosed_count / max(len(all_subs), 1)) * 100.0, 1)

    return BankScoreResult(
        bank_name=report.bank_name,
        report_year=report.report_year,
        total_score=total_score,
        max_total_score=100.0,
        grade=_compute_grade(total_score),
        data_completeness_pct=completeness,
        substantive_ratio_pct=round(substantive_ratio * 100.0, 1),
        pillars=pillars,
        metadata=report.metadata,
    )
