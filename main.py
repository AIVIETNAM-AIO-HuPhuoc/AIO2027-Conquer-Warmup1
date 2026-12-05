"""
Main Aggregator & Streamlit Dashboard Entry Point (`main.py`)
- Aggregates Part 1 (`setup_data.py`) and Part 2 (`rfm_scoring.py`, `rfm_segmentation.py`, `visualization.py`).
- Can run as a CLI pipeline (`python3 main.py`) OR as an interactive Streamlit web application (`streamlit run main.py`).
"""

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from matplotlib.figure import Figure

from config import (
    AUDIT_DUPLICATES_CSV,
    AUDIT_MISSING_CSV,
    CHARTS_DIR,
    CHARTS_DIRECTION_A_DIR,
    CHARTS_DIRECTION_B_DIR,
    CHARTS_OVERVIEW_DIR,
    CHARTS_STAGE4_INTENT_DIR,
    CLEANING_FUNNEL_CSV,
    MONTHLY_SUMMARY_CSV,
    NONBUYER_BOT_SUMMARY_CSV,
    NONBUYER_INTENT_SUMMARY_CSV,
    OUTPUT_DIR,
    PREPROCESSED_SENTINEL_CSV,
    PURCHASE_DUP_LOG_CSV,
    RFM_11_PROFILES_CSV,
    RFM_11_SUMMARY_CSV,
    RFM_5_PROFILES_CSV,
    RFM_5_SUMMARY_CSV,
    RFM_CROSSWALK_CSV,
    RFM_SCORED_BASE_CSV,
    USER_BEHAVIOR_CSV,
    Purchases_CHUNKS_DIR,
    ensure_dirs,
)
from nonbuyer_intent import run_nonbuyer_intent_segmentation
from rfm_scoring import compute_rfm_scores
from rfm_segmentation import build_tier_segment_crosswalk, run_11_segments, run_5_tiers
from setup_data import ensure_preprocessed_data, is_preprocessed_ready
from visualization import (
    plot_brand_mix_by_segment11,
    plot_brand_mix_by_tier,
    plot_intent_cart_share_and_bots,
    plot_intent_distribution,
    plot_intent_engagement,
    plot_monthly_revenue_orders,
    plot_rfm_distributions_report,
    plot_rfm_heatmap,
    plot_segment11_behavior,
    plot_segment11_share,
    plot_segment11_spend,
    plot_tier_behavior,
    plot_tier_share,
    plot_tier_spend,
    plot_top10_brands_revenue,
)


def load_purchases() -> pd.DataFrame:
    """Load the clean purchase rows (only the columns the report charts need) from the monthly chunks."""
    chunk_files = sorted(Purchases_CHUNKS_DIR.glob("purchases_*.csv"))
    cols = ["user_id", "user_session", "brand", "price", "month"]
    return pd.concat((pd.read_csv(f, usecols=cols) for f in chunk_files), ignore_index=True)


def build_overview_figures(
    rfm_base: pd.DataFrame,
    purchases: Optional[pd.DataFrame] = None,
) -> Dict[Path, Figure]:
    """Section 1 (`RFM` tab Phần A): Descriptive Overview charts (Charts 1–3 + Diagnostic RFM Heatmap)."""
    figs: Dict[Path, Figure] = {}
    if purchases is not None:
        figs[CHARTS_OVERVIEW_DIR / "chart1_monthly_revenue_orders.png"] = plot_monthly_revenue_orders(purchases)
    figs[CHARTS_OVERVIEW_DIR / "chart2_rfm_distribution.png"] = plot_rfm_distributions_report(rfm_base)
    if purchases is not None:
        figs[CHARTS_OVERVIEW_DIR / "chart3_top10_brands_revenue.png"] = plot_top10_brands_revenue(purchases)
    figs[CHARTS_OVERVIEW_DIR / "chart4_rfm_score_heatmap.png"] = plot_rfm_heatmap(rfm_base)
    return figs


def build_direction_a_figures(
    rfm_11: pd.DataFrame,
    summary_11: pd.DataFrame,
    purchases: Optional[pd.DataFrame] = None,
) -> Dict[Path, Figure]:
    """Section 2 (`Thẻ 7` — Hướng A): 11 RFM Segments report charts (Hình 1–4)."""
    figs: Dict[Path, Figure] = {
        CHARTS_DIRECTION_A_DIR / "hinh1_seg11_customer_vs_revenue_share.png": plot_segment11_share(summary_11),
        CHARTS_DIRECTION_A_DIR / "hinh2_seg11_avg_monetary_aov.png": plot_segment11_spend(summary_11),
        CHARTS_DIRECTION_A_DIR / "hinh3_seg11_conversion_abandon.png": plot_segment11_behavior(summary_11),
    }
    if purchases is not None:
        figs[CHARTS_DIRECTION_A_DIR / "hinh4_seg11_brand_mix.png"] = plot_brand_mix_by_segment11(purchases, rfm_11)
    return figs


def build_direction_b_figures(
    rfm_5: pd.DataFrame,
    summary_5: pd.DataFrame,
    purchases: Optional[pd.DataFrame] = None,
) -> Dict[Path, Figure]:
    """Section 3 (`Thẻ 7` — Hướng B): 5 Customer Tiers report charts (Hình 5–8)."""
    figs: Dict[Path, Figure] = {
        CHARTS_DIRECTION_B_DIR / "hinh5_tier_customer_vs_revenue_share.png": plot_tier_share(summary_5),
        CHARTS_DIRECTION_B_DIR / "hinh6_tier_avg_monetary_aov.png": plot_tier_spend(summary_5),
        CHARTS_DIRECTION_B_DIR / "hinh7_tier_conversion_abandon.png": plot_tier_behavior(summary_5),
    }
    if purchases is not None:
        figs[CHARTS_DIRECTION_B_DIR / "hinh8_tier_brand_mix.png"] = plot_brand_mix_by_tier(purchases, rfm_5)
    return figs


def build_stage4_intent_figures(
    intent_summary: pd.DataFrame,
    bot_summary: pd.DataFrame,
) -> Dict[Path, Figure]:
    """Section 4 (`Thẻ 7` — Giai đoạn 4): 5 Non-Buyer User Intent Tiers report charts."""
    return {
        CHARTS_STAGE4_INTENT_DIR / "intent1_nonbuyer_funnel_share.png": plot_intent_distribution(
            intent_summary, bot_summary
        ),
        CHARTS_STAGE4_INTENT_DIR / "intent2_nonbuyer_engagement_depth.png": plot_intent_engagement(intent_summary),
        CHARTS_STAGE4_INTENT_DIR / "intent3_nonbuyer_cart_share_and_bots.png": plot_intent_cart_share_and_bots(
            intent_summary, bot_summary
        ),
    }


def run_full_pipeline(
    force_preprocess: bool = False,
    save_plots: bool = True,
    show_plots: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Execute the complete end-to-end pipeline:
    1. Setup & pre-process raw Kaggle data into small CSVs (if `pre-processed.csv` is not present).
    2. Compute RFM metrics & Iterative Quantile Peeling F_score (`rfm_scoring.py`).
    3. Run Direction A (11 Detailed RFM Segments), Direction B (5 Customer Tiers), and Bảng 1 Crosswalk.
    4. Run Stage 4 (5 Non-Buyer User Intent Tiers) on `all_user_behavior_5m.csv`.
    5. Export all report charts into doc-aligned folders under `outputs/charts/` at dpi=300.
    """
    import matplotlib.pyplot as plt

    ensure_dirs()
    ensure_preprocessed_data(force=force_preprocess)

    rfm_base = compute_rfm_scores(save_output=True)
    rfm_11, summary_11 = run_11_segments(rfm_base, save_output=True)
    rfm_5, summary_5 = run_5_tiers(rfm_base, save_output=True)
    crosswalk = build_tier_segment_crosswalk(rfm_11, rfm_5, save_output=True)

    intent_summary: Optional[pd.DataFrame] = None
    bot_summary: Optional[pd.DataFrame] = None
    if USER_BEHAVIOR_CSV.exists():
        intent_summary, bot_summary = run_nonbuyer_intent_segmentation(save_output=True)

    if save_plots or show_plots:
        purchases = load_purchases() if any(Purchases_CHUNKS_DIR.glob("purchases_*.csv")) else None
        all_figs: Dict[Path, Figure] = {}
        all_figs.update(build_overview_figures(rfm_base, purchases))
        all_figs.update(build_direction_a_figures(rfm_11, summary_11, purchases))
        all_figs.update(build_direction_b_figures(rfm_5, summary_5, purchases))
        if intent_summary is not None and bot_summary is not None:
            all_figs.update(build_stage4_intent_figures(intent_summary, bot_summary))

        if save_plots:
            for out_path, fig in all_figs.items():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(out_path, dpi=300, bbox_inches="tight")
            print(f"\n[Pipeline] Saved {len(all_figs)} doc-organized charts (dpi=300) into: {CHARTS_DIR}")

        if show_plots:
            print("[Pipeline] Displaying charts from core RFM logic...")
            plt.show()
        else:
            plt.close("all")

    results: Dict[str, pd.DataFrame] = {
        "rfm_base": rfm_base,
        "rfm_11": rfm_11,
        "summary_11": summary_11,
        "rfm_5": rfm_5,
        "summary_5": summary_5,
        "crosswalk": crosswalk,
    }
    if intent_summary is not None and bot_summary is not None:
        results["intent_summary"] = intent_summary
        results["bot_summary"] = bot_summary
    return results


def _is_running_in_streamlit() -> bool:
    """Detect whether main.py is being executed by `streamlit run`."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def render_streamlit_app() -> None:
    """Render the interactive Streamlit dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="AIO2027 — RFM Customer Segmentation",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 eCommerce Cosmetics Shop — RFM Customer Segmentation")
    st.caption(
        "**AIO2027 Warm-up Conquer Project 01** | Group: Road-to-Papers | "
        "Dataset: eCommerce Events History in Cosmetics Shop (10/2019 – 02/2020)"
    )

    with st.sidebar:
        st.header("⚙️ Data & Pipeline Controls")
        data_ready = is_preprocessed_ready()
        if data_ready:
            st.success("Pre-processed CSVs detected (`pre-processed.csv`).")
        else:
            st.warning("Pre-processed CSVs not found.")

        if st.button("🔄 Run / Refresh Full RFM Pipeline", use_container_width=True):
            with st.spinner("Running RFM segmentation & generating report charts..."):
                run_full_pipeline(force_preprocess=False, save_plots=True)
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.subheader("📂 Upload Pre-processed CSV (Optional)")
        st.caption("For lightweight cloud deployment without downloading 20M raw rows:")
        uploaded_file = st.file_uploader("Upload `pre-processed.csv` or `rfm_scored_base.csv`", type=["csv"])

    @st.cache_data(show_spinner="Loading & scoring RFM data...")
    def load_or_compute_data(
        uploaded_bytes: Optional[bytes] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if uploaded_bytes is not None:
            import io

            df_in = pd.read_csv(io.BytesIO(uploaded_bytes))
            rfm_base_df = compute_rfm_scores(preprocessed_df=df_in, save_output=False)
            rfm_11_df, sum_11 = run_11_segments(rfm_base_df, save_output=False)
            rfm_5_df, sum_5 = run_5_tiers(rfm_base_df, save_output=False)
            xwalk = build_tier_segment_crosswalk(rfm_11_df, rfm_5_df, save_output=False)
            return rfm_base_df, rfm_11_df, sum_11, rfm_5_df, sum_5, xwalk

        if (
            RFM_SCORED_BASE_CSV.exists()
            and RFM_11_PROFILES_CSV.exists()
            and RFM_11_SUMMARY_CSV.exists()
            and RFM_5_PROFILES_CSV.exists()
            and RFM_5_SUMMARY_CSV.exists()
            and RFM_CROSSWALK_CSV.exists()
        ):
            return (
                pd.read_csv(RFM_SCORED_BASE_CSV),
                pd.read_csv(RFM_11_PROFILES_CSV),
                pd.read_csv(RFM_11_SUMMARY_CSV),
                pd.read_csv(RFM_5_PROFILES_CSV),
                pd.read_csv(RFM_5_SUMMARY_CSV),
                pd.read_csv(RFM_CROSSWALK_CSV),
            )

        if PREPROCESSED_SENTINEL_CSV.exists():
            rfm_base_df = compute_rfm_scores(save_output=True)
            rfm_11_df, sum_11 = run_11_segments(rfm_base_df, save_output=True)
            rfm_5_df, sum_5 = run_5_tiers(rfm_base_df, save_output=True)
            xwalk = build_tier_segment_crosswalk(rfm_11_df, rfm_5_df, save_output=True)
            return rfm_base_df, rfm_11_df, sum_11, rfm_5_df, sum_5, xwalk

        results = run_full_pipeline(force_preprocess=False, save_plots=False)
        return (
            results["rfm_base"],
            results["rfm_11"],
            results["summary_11"],
            results["rfm_5"],
            results["summary_5"],
            results["crosswalk"],
        )

    @st.cache_data(show_spinner="Loading purchase rows for report charts...")
    def load_purchases_cached() -> Optional[pd.DataFrame]:
        if not any(Purchases_CHUNKS_DIR.glob("purchases_*.csv")):
            return None
        return load_purchases()

    @st.cache_data(show_spinner="Segmenting 1.52M non-buyers into 5 Intent Tiers...")
    def load_nonbuyer_intent_cached() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        if NONBUYER_INTENT_SUMMARY_CSV.exists() and NONBUYER_BOT_SUMMARY_CSV.exists():
            return pd.read_csv(NONBUYER_INTENT_SUMMARY_CSV), pd.read_csv(NONBUYER_BOT_SUMMARY_CSV)
        if USER_BEHAVIOR_CSV.exists():
            return run_nonbuyer_intent_segmentation(save_output=True)
        return None, None

    try:
        uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
        rfm_base, rfm_11, summary_11, rfm_5, summary_5, crosswalk = load_or_compute_data(uploaded_bytes)
    except Exception as e:
        st.error(f"Data not yet initialized: {e}")
        st.info(
            "Run `python3 setup_data.py --from-kernel` or `python3 setup_data.py --from-raw` locally to generate "
            "`data/processed/pre-processed.csv`, or upload a pre-processed CSV file in the sidebar."
        )
        return

    purchases = load_purchases_cached()
    intent_summary, bot_summary = load_nonbuyer_intent_cached()

    # Top KPI Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unique Buyers", f"{len(rfm_base):,}")
    col2.metric("Total Clean Revenue", f"${rfm_base['monetary'].sum():,.2f}")
    col3.metric("Avg Order Value (AOV)", f"${rfm_base['aov'].mean():,.2f}")
    col4.metric("Median Recency", f"{rfm_base['recency'].median():.0f} days")

    tab_overview, tab_11, tab_5, tab_intent, tab_explorer = st.tabs(
        [
            "1️⃣ Làm sạch & Tổng quan (Charts 1–4)",
            "2️⃣ Hướng A: 11 Phân khúc RFM (Hình 1–4)",
            "3️⃣ Hướng B: 5 Nhóm Giá Trị (Bảng 1 & Hình 5–8)",
            "4️⃣ Giai đoạn 4: 5 Tầng Ý Định (Chưa mua)",
            "🔍 Tra cứu khách hàng (Explorer)",
        ]
    )

    with tab_overview:
        st.subheader("Phần 1. Làm sạch dữ liệu (5 bước) & Phân tích mô tả tổng quan")
        if CLEANING_FUNNEL_CSV.exists():
            st.markdown("#### Bảng phễu làm sạch dữ liệu 5 bước (`PUR_DUP_CAP = None`)")
            st.dataframe(pd.read_csv(CLEANING_FUNNEL_CSV), use_container_width=True)

        if purchases is None:
            st.info("Purchase chunks not found in `data/processed/purchases_by_month/` — skipping Overview Charts 1 & 3.")
        for fig in build_overview_figures(rfm_base, purchases).values():
            st.pyplot(fig)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Thống kê mô tả (`R, F, M, AOV`)")
            st.dataframe(
                rfm_base[["recency", "frequency", "monetary", "aov", "avg_basket_size"]].describe().round(2),
                use_container_width=True,
            )
        with c_right:
            if MONTHLY_SUMMARY_CSV.exists():
                st.markdown("#### Tổng hợp dữ liệu sạch theo 5 tháng")
                st.dataframe(pd.read_csv(MONTHLY_SUMMARY_CSV), use_container_width=True)

        if PURCHASE_DUP_LOG_CSV.exists() or AUDIT_MISSING_CSV.exists() or AUDIT_DUPLICATES_CSV.exists():
            with st.expander("📋 Kiểm toán chất lượng dữ liệu chi tiết (Step 4 Log & Cell 1 Audit)"):
                if PURCHASE_DUP_LOG_CSV.exists():
                    st.markdown("**Step 4 Log — Thống kê nhóm trùng lặp `purchase` theo tháng (`PUR_DUP_CAP = None`)**")
                    st.dataframe(pd.read_csv(PURCHASE_DUP_LOG_CSV), use_container_width=True)
                ac1, ac2 = st.columns(2)
                if AUDIT_MISSING_CSV.exists():
                    ac1.markdown("**Missing Values (5 Months)**")
                    ac1.dataframe(pd.read_csv(AUDIT_MISSING_CSV), use_container_width=True)
                if AUDIT_DUPLICATES_CSV.exists():
                    ac2.markdown("**Exact Duplicates (2019-Nov Sample)**")
                    ac2.dataframe(pd.read_csv(AUDIT_DUPLICATES_CSV), use_container_width=True)

    with tab_11:
        st.subheader("Hướng A: Mười một phân khúc RFM (Hình 1–4)")
        if purchases is None:
            st.info("Purchase chunks not found in `data/processed/purchases_by_month/` — skipping Hình 4 (Brand Mix).")
        for fig in build_direction_a_figures(rfm_11, summary_11, purchases).values():
            st.pyplot(fig)

        st.markdown("#### Bảng tổng hợp 11 phân khúc RFM")
        st.dataframe(summary_11, use_container_width=True)

    with tab_5:
        st.subheader("Hướng B: Năm nhóm giá trị người mua — Tier (Bảng 1 & Hình 5–8)")
        st.dataframe(crosswalk, use_container_width=True)

        if purchases is None:
            st.info("Purchase chunks not found in `data/processed/purchases_by_month/` — skipping Hình 8 (Brand Mix).")
        for fig in build_direction_b_figures(rfm_5, summary_5, purchases).values():
            st.pyplot(fig)

        st.markdown("#### Bảng tổng hợp 5 nhóm giá trị (Tier)")
        st.dataframe(summary_5, use_container_width=True)

    with tab_intent:
        st.subheader("Giai đoạn 4: Phân khúc 5 tầng ý định mua hàng (Tệp người dùng chưa mua)")
        if intent_summary is None or bot_summary is None:
            st.info(
                "`data/processed/all_user_behavior_5m.csv` not found — run `make setup-from-raw` or "
                "`make setup-from-kernel` to enable Stage 4 Non-Buyer Intent segmentation."
            )
        else:
            human_nb_total = int(intent_summary["user_count"].sum())
            cart_abandoners = int(intent_summary.iloc[:2]["user_count"].sum())
            deep_browsers = int(intent_summary.iloc[2]["user_count"])
            bot_cnt = int(
                bot_summary.loc[bot_summary["group"].str.contains("Bot", case=False, na=False), "user_count"].iloc[0]
            )

            ic1, ic2, ic3, ic4 = st.columns(4)
            ic1.metric("Human Non-Buyers", f"{human_nb_total:,}")
            ic2.metric("Cart Abandoners (Tiers 1–2)", f"{cart_abandoners:,}", f"{cart_abandoners / human_nb_total * 100:.2f}%")
            ic3.metric("Deep Browsers (Tier 3)", f"{deep_browsers:,}", f"{deep_browsers / human_nb_total * 100:.2f}%")
            ic4.metric("Suspected Bots Excluded", f"{bot_cnt:,}")

            for fig in build_stage4_intent_figures(intent_summary, bot_summary).values():
                st.pyplot(fig)

            st.markdown("#### Bảng tổng hợp 5 tầng ý định mua hàng (Người chưa mua hợp lệ)")
            st.dataframe(intent_summary, use_container_width=True)

            st.markdown("#### So sánh tác động của tài khoản nghi vấn Bot / Scraper")
            st.dataframe(bot_summary, use_container_width=True)

    with tab_explorer:
        st.subheader("Lookup & Filter Individual Customer RFM Profiles")
        explorer_df = rfm_base.merge(rfm_11[["user_id", "segment_11"]], on="user_id", how="left").merge(
            rfm_5[["user_id", "customer_tier"]], on="user_id", how="left"
        )
        fc1, fc2, fc3 = st.columns(3)
        selected_tiers = fc1.multiselect(
            "Filter by Customer Tier",
            options=sorted(explorer_df["customer_tier"].dropna().unique()),
        )
        selected_segs = fc2.multiselect(
            "Filter by 11 RFM Segment",
            options=sorted(explorer_df["segment_11"].dropna().unique()),
        )
        max_m = float(explorer_df["monetary"].max())
        spend_filter = fc3.slider("Minimum Total Spend ($)", min_value=0.0, max_value=min(1000.0, max_m), value=0.0)

        filtered = explorer_df[explorer_df["monetary"] >= spend_filter]
        if selected_tiers:
            filtered = filtered[filtered["customer_tier"].isin(selected_tiers)]
        if selected_segs:
            filtered = filtered[filtered["segment_11"].isin(selected_segs)]
        filtered = filtered.sort_values("monetary", ascending=False)

        st.write(f"Showing top {min(500, len(filtered)):,} of {len(filtered):,} matching customers:")
        st.dataframe(filtered.head(500), use_container_width=True)


if __name__ == "__main__":
    if _is_running_in_streamlit():
        render_streamlit_app()
    else:
        parser = argparse.ArgumentParser(description="Run the aggregated RFM Segmentation Pipeline.")
        parser.add_argument("--force-setup", action="store_true", help="Force re-run Kaggle fetch and pre-processing.")
        parser.add_argument("--no-plots", action="store_true", help="Skip saving static PNG charts.")
        parser.add_argument("--show-plots", action="store_true", help="Display interactive Matplotlib chart windows.")
        args = parser.parse_args()

        run_full_pipeline(
            force_preprocess=args.force_setup,
            save_plots=not args.no_plots,
            show_plots=args.show_plots,
        )
