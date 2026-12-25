"""Streamlit dashboard for Vietnam Bank Fintech Scoring."""

from __future__ import annotations

import copy
import os
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import streamlit as st

from src.config_loader import load_config, resolve_project_path
from src.models import BankScoreResult, ExtractedBankReport
from src.pipeline import analyze_annual_report
from src.scorer import score_bank_report

load_dotenv()

st.set_page_config(
    page_title="Vietnam Bank Fintech Scoring",
    page_icon="🏦",
    layout="wide",
)


def _get_effective_config(base_cfg: dict, weights: dict[str, float]) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["scoring"]["pillar_weights"] = weights
    return cfg


def _build_ranking_df(
    items: list[tuple[ExtractedBankReport, BankScoreResult]]
) -> pd.DataFrame:
    rows = []
    for extracted, res in items:
        pmap = {p.key: p.score for p in res.pillars}
        fm = extracted.financial_metrics
        ch = extracted.channels_and_adoption
        rows.append(
            {
                "Ngân hàng": res.bank_name,
                "Năm": res.report_year or "-",
                "Tổng điểm (/100)": res.total_score,
                "Xếp hạng": res.grade,
                "P1: Kênh số": pmap.get("digital_channels_adoption", 0.0),
                "P2: Công nghệ lõi": pmap.get("core_tech_innovation", 0.0),
                "P3: Tài chính số": pmap.get("digital_linked_financials", 0.0),
                "P4: Đầu tư & Làm thật": pmap.get("tech_investment_substantiveness", 0.0),
                "CIR (%)": fm.cir_pct.value if fm.cir_pct.disclosed else None,
                "CASA (%)": fm.casa_pct.value if fm.casa_pct.disclosed else None,
                "GD Số (%)": (
                    ch.digital_transaction_ratio_pct.value
                    if ch.digital_transaction_ratio_pct.disclosed
                    else None
                ),
                "Độ phủ dữ liệu (%)": res.data_completeness_pct,
                "Trang đã lọc": f"{len(res.metadata.pages_sent_to_extractor)}/{res.metadata.total_pages}",
            }
        )
    return pd.DataFrame(rows).sort_values(by="Tổng điểm (/100)", ascending=False)


def main() -> None:
    load_dotenv(override=True)
    base_cfg = load_config()
    default_weights = base_cfg["scoring"]["pillar_weights"]

    if "extractions" not in st.session_state:
        st.session_state["extractions"] = {}

    st.title("🏦 Vietnam Bank Fintech Scoring Model")
    st.caption(
        "Hybrid Pipeline: PyMuPDF + BM25 Smart Page Filter + Gemini Structured Extraction + Deterministic Scoring"
    )

    with st.sidebar:
        st.header("⚙️ Cấu hình chạy")
        mode = st.radio(
            "Chế độ trích xuất",
            options=["gemini", "heuristic"],
            format_func=lambda x: (
                "Hybrid AI (Gemini Flash)" if x == "gemini" else "Offline Heuristic (Không cần API)"
            ),
            index=0,
        )

        env_key_present = bool(os.getenv("GEMINI_API_KEY"))
        api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Đã nạp từ .env" if env_key_present else "Nhập API key (AQ... hoặc đặt trong .env)",
            disabled=(mode != "gemini"),
        )
        gemini_model_input = st.text_input(
            "Model Gemini",
            value=str(base_cfg.get("gemini", {}).get("model", "gemini-3.8-flash")),
            disabled=(mode != "gemini"),
            help="Có thể đổi tên model nếu Google cập nhật phiên bản mới.",
        )
        force_refresh = st.checkbox("Quét lại từ đầu (bỏ qua cache)", value=False)

        st.divider()
        st.subheader("🎚️ Tinh chỉnh trọng số 4 Trụ cột")
        st.caption("Kéo slider để mô phỏng thay đổi trọng số theo thời gian thực (tự động chuẩn hóa về 100%).")

        w1 = st.slider(
            "1. Digital Channels & Adoption",
            5.0,
            60.0,
            float(default_weights["digital_channels_adoption"]),
            1.0,
        )
        w2 = st.slider(
            "2. Core Tech & Innovation",
            5.0,
            60.0,
            float(default_weights["core_tech_innovation"]),
            1.0,
        )
        w3 = st.slider(
            "3. Digital-Linked Financials",
            5.0,
            60.0,
            float(default_weights["digital_linked_financials"]),
            1.0,
        )
        w4 = st.slider(
            "4. Investment & Substantiveness",
            5.0,
            60.0,
            float(default_weights["tech_investment_substantiveness"]),
            1.0,
        )
        total_raw = w1 + w2 + w3 + w4
        st.info(
            f"Tổng thô: {total_raw:.0f} → tự động chuẩn hóa về **100 điểm** "
            f"({w1/total_raw*100:.1f}% / {w2/total_raw*100:.1f}% / "
            f"{w3/total_raw*100:.1f}% / {w4/total_raw*100:.1f}%)"
        )

    effective_cfg = _get_effective_config(
        base_cfg,
        {
            "digital_channels_adoption": w1,
            "core_tech_innovation": w2,
            "digital_linked_financials": w3,
            "tech_investment_substantiveness": w4,
        },
    )
    if gemini_model_input.strip():
        effective_cfg.setdefault("gemini", {})["model"] = gemini_model_input.strip()

    tab_upload, tab_rank, tab_audit = st.tabs(
        ["📄 Quét báo cáo PDF", "📊 Bảng xếp hạng & So sánh", "🔍 Bằng chứng & Trích dẫn"]
    )

    with tab_upload:
        col_left, col_right = st.columns([2, 1])
        with col_left:
            uploaded_files = st.file_uploader(
                "Upload Annual Report tiếng Anh (PDF)",
                type=["pdf"],
                accept_multiple_files=True,
            )
        with col_right:
            raw_dir = resolve_project_path(
                base_cfg.get("project", {}).get("raw_pdf_dir", "data/raw_pdfs")
            )
            local_pdfs = sorted(raw_dir.glob("*.pdf"))
            selected_local = st.multiselect(
                "Hoặc chọn PDF có sẵn trong data/raw_pdfs/",
                options=[p.name for p in local_pdfs],
            )

        run_btn = st.button("🚀 Chấm điểm Fintech", type="primary", use_container_width=True)
        if run_btn:
            tasks: list[tuple[str, str | Path | bytes]] = []
            for up in uploaded_files or []:
                tasks.append((up.name, up.getvalue()))
            for fname in selected_local:
                tasks.append((fname, raw_dir / fname))

            if not tasks:
                st.warning("Bạn chưa chọn hoặc upload file PDF nào.")
            else:
                progress = st.progress(0)
                for idx, (fname, payload) in enumerate(tasks, start=1):
                    with st.spinner(f"Đang lọc & trích xuất {fname} ({idx}/{len(tasks)})..."):
                        try:
                            extracted, _ = analyze_annual_report(
                                payload,
                                filename=fname,
                                mode=mode,
                                api_key=api_key_input or None,
                                force_refresh=force_refresh,
                                cfg=effective_cfg,
                            )
                            st.session_state["extractions"][fname] = extracted
                            cache_note = " (từ cache)" if extracted.metadata.from_cache else ""
                            vision_note = (
                                " — đã bật đọc trực quan cho PDF scan"
                                if extracted.metadata.scanned_pages >= max(1, int(extracted.metadata.total_pages * 0.6))
                                else ""
                            )
                            st.success(
                                f"✅ {extracted.bank_name}: đã lọc "
                                f"{len(extracted.metadata.pages_sent_to_extractor)}/{extracted.metadata.total_pages} "
                                f"trang{vision_note}{cache_note}."
                            )
                            if extracted.extraction_notes and any(
                                k in extracted.extraction_notes.lower()
                                for k in ("not present", "missing", "esg", "sustainability", "scanned", "summary")
                            ):
                                st.warning(f"ℹ️ Ghi chú tài liệu ({fname}): {extracted.extraction_notes}")
                        except Exception as exc:
                            err_msg = str(exc)
                            st.error(f"❌ Lỗi khi xử lý {fname}: {err_msg}")
                            if any(code in err_msg for code in ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED")):
                                st.info(
                                    "💡 Server Gemini đang quá tải tạm thời. Bạn hãy thử bấm **Chấm điểm Fintech** lại sau vài chục giây, "
                                    "hoặc chọn **Offline Heuristic (Không cần API)** ở cột bên trái để test ngay."
                                )
                    progress.progress(idx / len(tasks))

    # Re-score all stored extractions live using current slider weights
    scored_items: list[tuple[ExtractedBankReport, BankScoreResult]] = [
        (ext, score_bank_report(ext, effective_cfg))
        for ext in st.session_state["extractions"].values()
    ]

    with tab_rank:
        if not scored_items:
            st.info("Chưa có ngân hàng nào được quét. Hãy upload PDF ở tab đầu tiên.")
        else:
            df = _build_ranking_df(scored_items)
            st.dataframe(df, use_container_width=True, hide_index=True)

            chart_df = df.set_index("Ngân hàng")[
                ["P1: Kênh số", "P2: Công nghệ lõi", "P3: Tài chính số", "P4: Đầu tư & Làm thật"]
            ]
            st.subheader("So sánh điểm theo 4 Trụ cột")
            st.bar_chart(chart_df)

            csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                "⬇️ Tải bảng xếp hạng (CSV)",
                data=csv_bytes,
                file_name="fintech_bank_ranking.csv",
                mime="text/csv",
            )

    with tab_audit:
        if not scored_items:
            st.info("Chưa có dữ liệu kiểm chứng.")
        else:
            options = {
                f"{res.bank_name} ({ext.metadata.source_file})": (ext, res)
                for ext, res in scored_items
            }
            choice = st.selectbox("Chọn ngân hàng để kiểm tra bằng chứng", list(options.keys()))
            ext, res = options[choice]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tổng điểm", f"{res.total_score:.1f} / 100")
            m2.metric("Xếp hạng", res.grade.split(" ")[0])
            m3.metric("Độ phủ dữ liệu", f"{res.data_completeness_pct:.0f}%")
            m4.metric("Làm thật (Substantive)", f"{res.substantive_ratio_pct:.0f}%")

            st.caption(
                f"Chế độ: `{ext.metadata.extractor_mode}` | Model: `{ext.metadata.model_name}` | "
                f"Trang đã gửi phân tích: `{ext.metadata.pages_sent_to_extractor}` "
                f"(trên tổng {ext.metadata.total_pages} trang; nghi ngờ scan: {ext.metadata.scanned_pages} trang)"
            )
            if ext.extraction_notes:
                st.info(f"📝 Ghi chú trích xuất: {ext.extraction_notes}")

            for pillar in res.pillars:
                with st.expander(
                    f"{pillar.label} — {pillar.score:.2f} / {pillar.max_score:.2f} điểm",
                    expanded=True,
                ):
                    for sub in pillar.sub_scores:
                        badge = "🟢" if sub.disclosed else "⚪"
                        pages_str = (
                            f"Trang {', '.join(map(str, sub.pages))}"
                            if sub.pages
                            else "Không có số trang"
                        )
                        st.markdown(
                            f"**{badge} {sub.label}:** `{sub.score:.2f} / {sub.max_score:.2f}` "
                            f"— {sub.detail} *({pages_str})*"
                        )
                        if sub.quote:
                            st.caption(f"“{sub.quote}”")

            with st.expander("Xem JSON trích xuất thô"):
                st.json(ext.model_dump())


if __name__ == "__main__":
    main()
