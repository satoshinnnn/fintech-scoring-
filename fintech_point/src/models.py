"""Pydantic schemas for extracted annual report evidence and scoring output."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    """Qualitative + evidence-depth assessment for a single Fintech capability."""

    depth: int = Field(
        default=0,
        ge=0,
        le=3,
        description=(
            "0=Not mentioned, 1=Generic/symbolic mention, "
            "2=Concrete product/system deployed, 3=Quantified impact/KPI reported."
        ),
    )
    summary: str = Field(
        default="",
        description="Concise factual summary of what was disclosed in the report.",
    )
    page_numbers: list[int] = Field(
        default_factory=list,
        description="1-based PDF page numbers supporting this assessment.",
    )
    quote: Optional[str] = Field(
        default=None,
        description="Short verbatim English quote from the annual report.",
    )


class QuantitativeMetric(BaseModel):
    """Structured numeric KPI extracted from financial or digital highlights."""

    value: Optional[float] = Field(
        default=None,
        description="Numeric value (e.g. 40.4 for 40.4%), or null if not disclosed.",
    )
    unit: Optional[str] = Field(
        default=None,
        description="Unit string such as '%', 'million_users', or 'VND_billion'.",
    )
    disclosed: bool = Field(
        default=False,
        description="True if explicitly reported or directly stated in the report.",
    )
    page_number: Optional[int] = Field(
        default=None,
        description="1-based PDF page number where this metric was found.",
    )
    quote: Optional[str] = Field(
        default=None,
        description="Short verbatim snippet or table line containing the figure.",
    )


class ChannelsAndAdoptionExtraction(BaseModel):
    mobile_and_ekyc: EvidenceItem = Field(default_factory=EvidenceItem)
    digital_payments: EvidenceItem = Field(default_factory=EvidenceItem)
    digital_transaction_ratio_pct: QuantitativeMetric = Field(
        default_factory=QuantitativeMetric
    )
    digital_customer_penetration_pct: QuantitativeMetric = Field(
        default_factory=QuantitativeMetric
    )
    digital_users_millions: QuantitativeMetric = Field(
        default_factory=QuantitativeMetric
    )


class CoreTechExtraction(BaseModel):
    ai_ml_data: EvidenceItem = Field(default_factory=EvidenceItem)
    cloud_core_modernization: EvidenceItem = Field(default_factory=EvidenceItem)
    open_banking_apis: EvidenceItem = Field(default_factory=EvidenceItem)
    cybersecurity_trust: EvidenceItem = Field(default_factory=EvidenceItem)
    fintech_ecosystem_rd: EvidenceItem = Field(default_factory=EvidenceItem)


class FinancialMetricsExtraction(BaseModel):
    cir_pct: QuantitativeMetric = Field(default_factory=QuantitativeMetric)
    casa_pct: QuantitativeMetric = Field(default_factory=QuantitativeMetric)
    non_interest_income_pct: QuantitativeMetric = Field(
        default_factory=QuantitativeMetric
    )


class StrategicInvestmentExtraction(BaseModel):
    tech_investment_disclosure: EvidenceItem = Field(default_factory=EvidenceItem)
    it_spend_or_software_value: QuantitativeMetric = Field(
        default_factory=QuantitativeMetric
    )
    tech_staff_share_pct: QuantitativeMetric = Field(
        default_factory=QuantitativeMetric
    )


class GeminiBankPayload(BaseModel):
    """Exact structured schema sent to Gemini API."""

    bank_name: str = Field(description="Official bank name or ticker detected.")
    report_year: Optional[int] = Field(
        default=None, description="Fiscal year covered by the annual report."
    )
    currency: Optional[str] = Field(
        default="VND", description="Primary reporting currency (e.g., VND, USD)."
    )
    channels_and_adoption: ChannelsAndAdoptionExtraction = Field(
        default_factory=ChannelsAndAdoptionExtraction
    )
    core_tech_and_innovation: CoreTechExtraction = Field(
        default_factory=CoreTechExtraction
    )
    financial_metrics: FinancialMetricsExtraction = Field(
        default_factory=FinancialMetricsExtraction
    )
    strategic_investment: StrategicInvestmentExtraction = Field(
        default_factory=StrategicInvestmentExtraction
    )
    extraction_notes: Optional[str] = Field(
        default=None,
        description="Notes on missing disclosures, ambiguities, or non-standard terms.",
    )


class ExtractionMetadata(BaseModel):
    source_file: str
    total_pages: int
    scanned_pages: int
    selected_tech_pages: list[int] = Field(default_factory=list)
    selected_financial_pages: list[int] = Field(default_factory=list)
    pages_sent_to_extractor: list[int] = Field(default_factory=list)
    extractor_mode: Literal["gemini", "heuristic"]
    model_name: Optional[str] = None
    from_cache: bool = False


class ExtractedBankReport(GeminiBankPayload):
    """Full extraction bundle persisted to cache and consumed by the scorer."""

    metadata: ExtractionMetadata


class SubCriterionScore(BaseModel):
    key: str
    label: str
    score: float
    max_score: float
    disclosed: bool
    detail: str
    pages: list[int] = Field(default_factory=list)
    quote: Optional[str] = None


class PillarScore(BaseModel):
    key: str
    label: str
    score: float
    max_score: float
    sub_scores: list[SubCriterionScore] = Field(default_factory=list)


class BankScoreResult(BaseModel):
    bank_name: str
    report_year: Optional[int]
    total_score: float
    max_total_score: float = 100.0
    grade: str
    data_completeness_pct: float
    substantive_ratio_pct: float
    pillars: list[PillarScore]
    metadata: ExtractionMetadata
