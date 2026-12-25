"""CLI runner to score one or multiple bank annual report PDFs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from src.config_loader import load_config, resolve_project_path
from src.models import BankScoreResult, ExtractedBankReport
from src.pipeline import analyze_annual_report


def _build_summary_row(
    extracted: ExtractedBankReport, result: BankScoreResult
) -> dict[str, object]:
    pillar_map = {p.key: p.score for p in result.pillars}
    fm = extracted.financial_metrics
    ch = extracted.channels_and_adoption
    return {
        "Bank": result.bank_name,
        "Year": result.report_year or "-",
        "Total Score": result.total_score,
        "Grade": result.grade,
        "P1 Channels (30)": pillar_map.get("digital_channels_adoption", 0.0),
        "P2 Core Tech (30)": pillar_map.get("core_tech_innovation", 0.0),
        "P3 Financials (25)": pillar_map.get("digital_linked_financials", 0.0),
        "P4 Substantiveness (15)": pillar_map.get("tech_investment_substantiveness", 0.0),
        "CIR (%)": fm.cir_pct.value if fm.cir_pct.disclosed else None,
        "CASA (%)": fm.casa_pct.value if fm.casa_pct.disclosed else None,
        "Digital Tx (%)": (
            ch.digital_transaction_ratio_pct.value
            if ch.digital_transaction_ratio_pct.disclosed
            else None
        ),
        "Completeness (%)": result.data_completeness_pct,
        "Pages Filtered": (
            f"{len(result.metadata.pages_sent_to_extractor)}/{result.metadata.total_pages}"
        ),
        "Mode": result.metadata.extractor_mode,
        "Cached": result.metadata.from_cache,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score Vietnamese commercial bank English annual reports for Fintech readiness."
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Path to a single PDF file. Omit to process all PDFs in data/raw_pdfs/.",
    )
    parser.add_argument(
        "--mode",
        choices=["gemini", "heuristic"],
        default="gemini",
        help="Extraction mode: 'gemini' (Hybrid AI, default) or 'heuristic' (offline).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore cached JSON extractions and re-run extraction.",
    )
    parser.add_argument(
        "--export-csv",
        type=str,
        default="data/fintech_ranking.csv",
        help="Output CSV path for comparison table.",
    )
    args = parser.parse_args()

    cfg = load_config()
    if args.pdf:
        pdf_files = [Path(args.pdf)]
    else:
        raw_dir = resolve_project_path(
            cfg.get("project", {}).get("raw_pdf_dir", "data/raw_pdfs")
        )
        pdf_files = sorted(raw_dir.glob("*.pdf"))

    if not pdf_files:
        print(
            "No PDF files found. Put bank annual reports into data/raw_pdfs/ "
            "or pass --pdf <path_to_report.pdf>."
        )
        return 1

    rows: list[dict[str, object]] = []
    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name} [{args.mode}]...")
        try:
            extracted, result = analyze_annual_report(
                pdf_path,
                mode=args.mode,
                force_refresh=args.refresh,
                cfg=cfg,
            )
            rows.append(_build_summary_row(extracted, result))
        except Exception as exc:
            print(f"  ERROR processing {pdf_path.name}: {exc}", file=sys.stderr)

    if not rows:
        return 1

    df = pd.DataFrame(rows).sort_values(by="Total Score", ascending=False)
    print("\n=== FINTECH SCORING RANKING ===")
    print(df.to_string(index=False))

    out_csv = resolve_project_path(args.export_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nSaved ranking table to: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
