"""
Main Aggregator & Low-RAM Streamlit Dashboard Entry Point (`main.py`)
- CLI Mode (`python3 main.py --regenerate` / `make generate-outputs`):
  Runs Part 1 (`setup_data.py`) if needed, computes RFM & Stage 4 Non-Buyer Intent outputs,
  and exports compact CSV summaries + 15 high-res PNG charts under `outputs/charts/`.
- Streamlit Mode (`python3 -m streamlit run main.py` / Streamlit Community Cloud):
  Loads pre-generated PNG charts (`st.image`) and lightweight summary CSVs directly from `outputs/`
  so memory stays well under Streamlit Community Cloud's 1 GB RAM limit (no 1.28M-row purchase loads
  or live Matplotlib rendering on page load).
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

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
    PREPROCESSED_SENTINEL_CSV,
    PURCHASE_DUP_LOG_CSV,
    RFM_11_SUMMARY_CSV,
    RFM_5_SUMMARY_CSV,
    RFM_CROSSWALK_CSV,
    RFM_CUSTOMER_PROFILES_CSV,
    RFM_DESCRIBE_STATS_CSV,
    RFM_OVERVIEW_KPIS_CSV,
    USER_BEHAVIOR_CSV,
    Purchases_CHUNKS_DIR,
    ensure_dirs,
)
from nonbuyer_intent import run_nonbuyer_intent_segmentation
from rfm_scoring import compute_rfm_scores
from rfm_segmentation import build_tier_segment_crosswalk, run_11_segments, run_5_tiers
from setup_data import ensure_preprocessed_data, is_preprocessed_ready

# Canonical pre-generated chart paths aligned with the Google Doc sections
OVERVIEW_CHART_PATHS: List[Path] = [
    CHARTS_OVERVIEW_DIR / "chart1_monthly_revenue_orders.png",
    CHARTS_OVERVIEW_DIR / "chart2_rfm_distribution.png",
    CHARTS_OVERVIEW_DIR / "chart3_top10_brands_revenue.png",
    CHARTS_OVERVIEW_DIR / "chart4_rfm_score_heatmap.png",
]
DIRECTION_A_CHART_PATHS: List[Path] = [
    CHARTS_DIRECTION_A_DIR / "hinh1_seg11_customer_vs_revenue_share.png",
    CHARTS_DIRECTION_A_DIR / "hinh2_seg11_avg_monetary_aov.png",
    CHARTS_DIRECTION_A_DIR / "hinh3_seg11_conversion_abandon.png",
    CHARTS_DIRECTION_A_DIR / "hinh4_seg11_brand_mix.png",
]
DIRECTION_B_CHART_PATHS: List[Path] = [
    CHARTS_DIRECTION_B_DIR / "hinh5_tier_customer_vs_revenue_share.png",
    CHARTS_DIRECTION_B_DIR / "hinh6_tier_avg_monetary_aov.png",
    CHARTS_DIRECTION_B_DIR / "hinh7_tier_conversion_abandon.png",
    CHARTS_DIRECTION_B_DIR / "hinh8_tier_brand_mix.png",
]
STAGE4_INTENT_CHART_PATHS: List[Path] = [
    CHARTS_STAGE4_INTENT_DIR / "intent1_nonbuyer_funnel_share.png",
    CHARTS_STAGE4_INTENT_DIR / "intent2_nonbuyer_engagement_depth.png",
    CHARTS_STAGE4_INTENT_DIR / "intent3_nonbuyer_cart_share_and_bots.png",
]


def is_pregenerated_outputs_ready() -> bool:
    """Check whether lightweight pre-generated summary CSVs and PNG charts exist for low-RAM Streamlit mode."""
    required_csvs = [
        RFM_OVERVIEW_KPIS_CSV,
        RFM_DESCRIBE_STATS_CSV,
        RFM_11_SUMMARY_CSV,
        RFM_5_SUMMARY_CSV,
        RFM_CROSSWALK_CSV,
    ]
    required_charts = OVERVIEW_CHART_PATHS + DIRECTION_A_CHART_PATHS + DIRECTION_B_CHART_PATHS
    return all(p.exists() and p.stat().st_size > 0 for p in required_csvs + required_charts)


def load_purchases() -> pd.DataFrame:
    """Load the clean purchase rows (only the columns the report charts need) from the monthly chunks."""
    chunk_files = sorted(Purchases_CHUNKS_DIR.glob("purchases_*.csv"))
    cols = ["user_id", "user_session", "brand", "price", "month"]
    return pd.concat((pd.read_csv(f, usecols=cols) for f in chunk_files), ignore_index=True)


def save_compact_streamlit_artifacts(
    rfm_base: pd.DataFrame,
    rfm_11: pd.DataFrame,
    rfm_5: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Save compact, Git-friendly artifacts for low-RAM Streamlit Community Cloud hosting:
    - `outputs/rfm_overview_kpis.csv` (< 300 B)
    - `outputs/rfm_describe_stats.csv` (< 500 B)
    - `outputs/rfm_customer_profiles.csv` (~7 MB, unified slim explorer table replacing 3x 14 MB duplicates)
    """
    kpis_df = pd.DataFrame(
        [
            {
                "unique_buyers": int(len(rfm_base)),
                "total_revenue": round(float(rfm_base["monetary"].sum()), 2),
                "avg_aov": round(float(rfm_base["aov"].mean()), 2),
                "median_recency": round(float(rfm_base["recency"].median()), 1),
            }
        ]
    )
    kpis_df.to_csv(RFM_OVERVIEW_KPIS_CSV, index=False)

    describe_df = (
        rfm_base[["recency", "frequency", "monetary", "aov", "avg_basket_size"]]
        .describe()
        .round(2)
        .reset_index()
        .rename(columns={"index": "stat"})
    )
    describe_df.to_csv(RFM_DESCRIBE_STATS_CSV, index=False)

    explorer_cols = [
        "user_id",
        "recency",
        "frequency",
        "monetary",
        "aov",
        "avg_basket_size",
        "R_score",
        "F_score",
        "M_score",
        "session_conversion_rate",
        "true_cart_abandonment_rate",
    ]
    profiles = (
        rfm_base[[c for c in explorer_cols if c in rfm_base.columns]]
        .merge(rfm_11[["user_id", "segment_11"]], on="user_id", how="left")
        .merge(rfm_5[["user_id", "customer_tier"]], on="user_id", how="left")
    )
    for col in ["monetary", "aov", "avg_basket_size"]:
        if col in profiles.columns:
            profiles[col] = profiles[col].round(2)
    for col in ["session_conversion_rate", "true_cart_abandonment_rate"]:
        if col in profiles.columns:
            profiles[col] = profiles[col].round(4)
    profiles.to_csv(RFM_CUSTOMER_PROFILES_CSV, index=False)

    return kpis_df, describe_df, profiles


def build_overview_figures(
    rfm_base: pd.DataFrame,
    purchases: Optional[pd.DataFrame] = None,
) -> Dict[Path, Any]:
    """Section 1 (`RFM` tab Phần A): Descriptive Overview charts (Charts 1–3 + Diagnostic RFM Heatmap)."""
    from visualization import (
        plot_monthly_revenue_orders,
        plot_rfm_distributions_report,
        plot_rfm_heatmap,
        plot_top10_brands_revenue,
    )

    figs: Dict[Path, Any] = {}
    if purchases is not None:
        figs[OVERVIEW_CHART_PATHS[0]] = plot_monthly_revenue_orders(purchases)
    figs[OVERVIEW_CHART_PATHS[1]] = plot_rfm_distributions_report(rfm_base)
    if purchases is not None:
        figs[OVERVIEW_CHART_PATHS[2]] = plot_top10_brands_revenue(purchases)
    figs[OVERVIEW_CHART_PATHS[3]] = plot_rfm_heatmap(rfm_base)
    return figs


def build_direction_a_figures(
    rfm_11: pd.DataFrame,
    summary_11: pd.DataFrame,
    purchases: Optional[pd.DataFrame] = None,
) -> Dict[Path, Any]:
    """Section 2 (`Thẻ 7` — Hướng A): 11 RFM Segments report charts (Hình 1–4)."""
    from visualization import (
        plot_brand_mix_by_segment11,
        plot_segment11_behavior,
        plot_segment11_share,
        plot_segment11_spend,
    )

    figs: Dict[Path, Any] = {
        DIRECTION_A_CHART_PATHS[0]: plot_segment11_share(summary_11),
        DIRECTION_A_CHART_PATHS[1]: plot_segment11_spend(summary_11),
        DIRECTION_A_CHART_PATHS[2]: plot_segment11_behavior(summary_11),
    }
    if purchases is not None:
        figs[DIRECTION_A_CHART_PATHS[3]] = plot_brand_mix_by_segment11(purchases, rfm_11)
    return figs


def build_direction_b_figures(
    rfm_5: pd.DataFrame,
    summary_5: pd.DataFrame,
    purchases: Optional[pd.DataFrame] = None,
) -> Dict[Path, Any]:
    """Section 3 (`Thẻ 7` — Hướng B): 5 Customer Tiers report charts (Hình 5–8)."""
    from visualization import (
        plot_brand_mix_by_tier,
        plot_tier_behavior,
        plot_tier_share,
        plot_tier_spend,
    )

    figs: Dict[Path, Any] = {
        DIRECTION_B_CHART_PATHS[0]: plot_tier_share(summary_5),
        DIRECTION_B_CHART_PATHS[1]: plot_tier_spend(summary_5),
        DIRECTION_B_CHART_PATHS[2]: plot_tier_behavior(summary_5),
    }
    if purchases is not None:
        figs[DIRECTION_B_CHART_PATHS[3]] = plot_brand_mix_by_tier(purchases, rfm_5)
    return figs


def build_stage4_intent_figures(
    intent_summary: pd.DataFrame,
    bot_summary: pd.DataFrame,
) -> Dict[Path, Any]:
    """Section 4 (`Thẻ 7` — Giai đoạn 4): 5 Non-Buyer User Intent Tiers report charts."""
    from visualization import (
        plot_intent_cart_share_and_bots,
        plot_intent_distribution,
        plot_intent_engagement,
    )

    return {
        STAGE4_INTENT_CHART_PATHS[0]: plot_intent_distribution(intent_summary, bot_summary),
        STAGE4_INTENT_CHART_PATHS[1]: plot_intent_engagement(intent_summary),
        STAGE4_INTENT_CHART_PATHS[2]: plot_intent_cart_share_and_bots(intent_summary, bot_summary),
    }


def run_full_pipeline(
    force_preprocess: bool = False,
    save_plots: bool = True,
    show_plots: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Execute the complete end-to-end pipeline via CLI to generate/regenerate all outputs:
    1. Setup & pre-process raw data into small CSVs (if `pre-processed.csv` is not present).
    2. Compute RFM metrics & Iterative Quantile Peeling F_score (`rfm_scoring.py`).
    3. Run Direction A (11 Segments), Direction B (5 Tiers), Bảng 1 Crosswalk, and compact Streamlit CSVs.
    4. Run Stage 4 (5 Non-Buyer User Intent Tiers) on `all_user_behavior_5m.csv`.
    5. Export all 15 report charts into doc-aligned folders under `outputs/charts/` at dpi=300.
    """
    import matplotlib.pyplot as plt

    ensure_dirs()
    ensure_preprocessed_data(force=force_preprocess)

    rfm_base = compute_rfm_scores(save_output=True)
    rfm_11, summary_11 = run_11_segments(rfm_base, save_output=True)
    rfm_5, summary_5 = run_5_tiers(rfm_base, save_output=True)
    crosswalk = build_tier_segment_crosswalk(rfm_11, rfm_5, save_output=True)
    kpis_df, describe_df, profiles = save_compact_streamlit_artifacts(rfm_base, rfm_11, rfm_5)

    intent_summary: Optional[pd.DataFrame] = None
    bot_summary: Optional[pd.DataFrame] = None
    if USER_BEHAVIOR_CSV.exists():
        intent_summary, bot_summary = run_nonbuyer_intent_segmentation(save_output=True)

    if save_plots or show_plots:
        purchases = load_purchases() if any(Purchases_CHUNKS_DIR.glob("purchases_*.csv")) else None
        all_figs: Dict[Path, Any] = {}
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
        "kpis": kpis_df,
        "describe": describe_df,
        "profiles": profiles,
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


def _render_matplotlib_and_close(st_module, fig: Any) -> None:
    """Render a Matplotlib figure in Streamlit and immediately close it to prevent RAM leaks."""
    import matplotlib.pyplot as plt

    st_module.pyplot(fig)
    plt.close(fig)


def render_streamlit_app() -> None:
    """
    Render the interactive Streamlit dashboard.
    Defaults to Low-RAM Pre-Generated Mode (`outputs/charts/*.png` + lightweight summary CSVs)
    so it runs safely within Streamlit Community Cloud's 1 GB RAM limit.
    """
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

    pregenerated_ready = is_pregenerated_outputs_ready()

    with st.sidebar:
        st.header("⚙️ Runtime Mode & Controls")
        if pregenerated_ready:
            st.success("Pre-generated outputs detected (Low-RAM mode).")
            st.caption(
                "Charts and summaries are served directly from `outputs/` to stay under "
                "Streamlit Community Cloud's 1 GB RAM limit."
            )
        elif is_preprocessed_ready():
            st.warning("Pre-generated outputs missing; computing lightweight views from `pre-processed.csv`.")
        else:
            st.error("Pre-generated outputs and `pre-processed.csv` not found.")

        st.markdown("**Regenerate outputs locally via CLI:**")
        st.code("make generate-outputs\n# or:\npython3 main.py --regenerate", language="bash")

        st.divider()
        st.subheader("📂 Upload Custom CSV (Optional)")
        st.caption("Compute RFM segments live on a custom `pre-processed.csv`:")
        uploaded_file = st.file_uploader("Upload `pre-processed.csv`", type=["csv"])

    @st.cache_data(show_spinner="Loading pre-generated summary tables...")
    def load_pregenerated_summaries() -> Dict[str, Optional[pd.DataFrame]]:
        return {
            "kpis": pd.read_csv(RFM_OVERVIEW_KPIS_CSV),
            "describe": pd.read_csv(RFM_DESCRIBE_STATS_CSV).set_index("stat"),
            "summary_11": pd.read_csv(RFM_11_SUMMARY_CSV),
            "summary_5": pd.read_csv(RFM_5_SUMMARY_CSV),
            "crosswalk": pd.read_csv(RFM_CROSSWALK_CSV),
            "intent_summary": pd.read_csv(NONBUYER_INTENT_SUMMARY_CSV) if NONBUYER_INTENT_SUMMARY_CSV.exists() else None,
            "bot_summary": pd.read_csv(NONBUYER_BOT_SUMMARY_CSV) if NONBUYER_BOT_SUMMARY_CSV.exists() else None,
        }

    @st.cache_data(show_spinner="Loading customer profiles...")
    def load_customer_profiles_compact() -> Optional[pd.DataFrame]:
        if not RFM_CUSTOMER_PROFILES_CSV.exists():
            return None
        dtypes = {
            "user_id": "int64",
            "recency": "int16",
            "frequency": "int16",
            "monetary": "float32",
            "aov": "float32",
            "avg_basket_size": "float32",
            "R_score": "int8",
            "F_score": "int8",
            "M_score": "int8",
            "session_conversion_rate": "float32",
            "true_cart_abandonment_rate": "float32",
            "segment_11": "category",
            "customer_tier": "category",
        }
        return pd.read_csv(RFM_CUSTOMER_PROFILES_CSV, dtype=dtypes)

    @st.cache_data(show_spinner="Computing RFM scores on uploaded CSV...")
    def compute_live_from_csv(uploaded_bytes: Optional[bytes]) -> Dict[str, pd.DataFrame]:
        if uploaded_bytes is not None:
            import io

            df_in = pd.read_csv(io.BytesIO(uploaded_bytes))
            rfm_base_df = compute_rfm_scores(preprocessed_df=df_in, save_output=False)
        else:
            rfm_base_df = compute_rfm_scores(save_output=False)

        rfm_11_df, sum_11 = run_11_segments(rfm_base_df, save_output=False)
        rfm_5_df, sum_5 = run_5_tiers(rfm_base_df, save_output=False)
        xwalk = build_tier_segment_crosswalk(rfm_11_df, rfm_5_df, save_output=False)
        kpis_df = pd.DataFrame(
            [
                {
                    "unique_buyers": int(len(rfm_base_df)),
                    "total_revenue": round(float(rfm_base_df["monetary"].sum()), 2),
                    "avg_aov": round(float(rfm_base_df["aov"].mean()), 2),
                    "median_recency": round(float(rfm_base_df["recency"].median()), 1),
                }
            ]
        )
        desc_df = rfm_base_df[["recency", "frequency", "monetary", "aov", "avg_basket_size"]].describe().round(2)
        profiles_df = rfm_base_df.merge(rfm_11_df[["user_id", "segment_11"]], on="user_id", how="left").merge(
            rfm_5_df[["user_id", "customer_tier"]], on="user_id", how="left"
        )
        return {
            "rfm_base": rfm_base_df,
            "kpis": kpis_df,
            "describe": desc_df,
            "summary_11": sum_11,
            "summary_5": sum_5,
            "crosswalk": xwalk,
            "profiles": profiles_df,
        }

    use_pregenerated = uploaded_file is None and pregenerated_ready

    if use_pregenerated:
        data = load_pregenerated_summaries()
        kpis_row = data["kpis"].iloc[0]
        describe_df = data["describe"]
        summary_11 = data["summary_11"]
        summary_5 = data["summary_5"]
        crosswalk = data["crosswalk"]
        intent_summary = data["intent_summary"]
        bot_summary = data["bot_summary"]
        live_rfm_base = None
        live_profiles = None
    else:
        if uploaded_file is None and not PREPROCESSED_SENTINEL_CSV.exists():
            st.error("Pre-generated outputs and `data/processed/pre-processed.csv` were not found.")
            st.info(
                "Run `make setup-from-raw && make generate-outputs` (or `make setup-from-kernel && make generate-outputs`) "
                "locally, commit `outputs/`, or upload a `pre-processed.csv` file in the sidebar."
            )
            return
        try:
            uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
            live = compute_live_from_csv(uploaded_bytes)
        except Exception as e:
            st.error(f"Failed to compute RFM data: {e}")
            return

        kpis_row = live["kpis"].iloc[0]
        describe_df = live["describe"]
        summary_11 = live["summary_11"]
        summary_5 = live["summary_5"]
        crosswalk = live["crosswalk"]
        intent_summary = pd.read_csv(NONBUYER_INTENT_SUMMARY_CSV) if NONBUYER_INTENT_SUMMARY_CSV.exists() else None
        bot_summary = pd.read_csv(NONBUYER_BOT_SUMMARY_CSV) if NONBUYER_BOT_SUMMARY_CSV.exists() else None
        live_rfm_base = live["rfm_base"]
        live_profiles = live["profiles"]

    # Top KPI Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unique Buyers", f"{int(kpis_row['unique_buyers']):,}")
    col2.metric("Total Clean Revenue", f"${float(kpis_row['total_revenue']):,.2f}")
    col3.metric("Avg Order Value (AOV)", f"${float(kpis_row['avg_aov']):,.2f}")
    col4.metric("Median Recency", f"{float(kpis_row['median_recency']):.0f} days")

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

        if use_pregenerated:
            for img_path in OVERVIEW_CHART_PATHS:
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
        else:
            st.info("Live custom CSV mode — showing buyer-level distributions & RFM heatmap.")
            for fig in build_overview_figures(live_rfm_base, purchases=None).values():
                _render_matplotlib_and_close(st, fig)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Thống kê mô tả (`R, F, M, AOV`)")
            st.dataframe(describe_df, use_container_width=True)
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
        if use_pregenerated:
            for img_path in DIRECTION_A_CHART_PATHS:
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
        else:
            for fig in build_direction_a_figures(live_profiles, summary_11, purchases=None).values():
                _render_matplotlib_and_close(st, fig)

        st.markdown("#### Bảng tổng hợp 11 phân khúc RFM")
        st.dataframe(summary_11, use_container_width=True)

    with tab_5:
        st.subheader("Hướng B: Năm nhóm giá trị người mua — Tier (Bảng 1 & Hình 5–8)")
        st.dataframe(crosswalk, use_container_width=True)

        if use_pregenerated:
            for img_path in DIRECTION_B_CHART_PATHS:
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
        else:
            for fig in build_direction_b_figures(live_profiles, summary_5, purchases=None).values():
                _render_matplotlib_and_close(st, fig)

        st.markdown("#### Bảng tổng hợp 5 nhóm giá trị (Tier)")
        st.dataframe(summary_5, use_container_width=True)

    with tab_intent:
        st.subheader("Giai đoạn 4: Phân khúc 5 tầng ý định mua hàng (Tệp người dùng chưa mua)")
        if intent_summary is None or bot_summary is None:
            st.info(
                "Pre-generated Stage 4 summaries not found. Run `make generate-outputs` locally to generate "
                "`outputs/nonbuyer_5_intent_summary.csv` and the Stage 4 charts."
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

            if all(p.exists() for p in STAGE4_INTENT_CHART_PATHS):
                for img_path in STAGE4_INTENT_CHART_PATHS:
                    st.image(str(img_path), use_container_width=True)
            else:
                for fig in build_stage4_intent_figures(intent_summary, bot_summary).values():
                    _render_matplotlib_and_close(st, fig)

            st.markdown("#### Bảng tổng hợp 5 tầng ý định mua hàng (Người chưa mua hợp lệ)")
            st.dataframe(intent_summary, use_container_width=True)

            st.markdown("#### So sánh tác động của tài khoản nghi vấn Bot / Scraper")
            st.dataframe(bot_summary, use_container_width=True)

    with tab_explorer:
        st.subheader("Tra cứu & Lọc hồ sơ RFM từng khách hàng")
        explorer_df = load_customer_profiles_compact() if use_pregenerated else live_profiles
        if explorer_df is None:
            st.info("Run `make generate-outputs` locally to export `outputs/rfm_customer_profiles.csv`.")
        else:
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
        parser = argparse.ArgumentParser(
            description="Generate/regenerate all RFM & Stage 4 Non-Buyer Intent outputs and report charts."
        )
        parser.add_argument(
            "--regenerate",
            action="store_true",
            help="Regenerate all outputs (summary CSVs + 15 PNG charts in outputs/charts/) from data/processed/.",
        )
        parser.add_argument(
            "--force-setup",
            action="store_true",
            help="Force re-running setup_data.py before regenerating outputs.",
        )
        parser.add_argument("--no-plots", action="store_true", help="Skip saving static PNG charts.")
        parser.add_argument("--show-plots", action="store_true", help="Display interactive Matplotlib chart windows.")
        args = parser.parse_args()

        run_full_pipeline(
            force_preprocess=args.force_setup,
            save_plots=not args.no_plots,
            show_plots=args.show_plots,
        )
