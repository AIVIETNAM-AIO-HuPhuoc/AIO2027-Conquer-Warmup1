"""
Visualization Module (Cell 6 Logic — Unified Report Suite)
Provides Matplotlib/Seaborn figure builders aligned with the Google Doc tabs (`RFM` & `Thẻ 7`):

1. Descriptive Overview Charts (`RFM` tab Charts 1–3 + Diagnostic RFM Heatmap):
   - `plot_monthly_revenue_orders`   : Combo chart of monthly revenue & orders
   - `plot_rfm_distributions_report` : 3-panel Recency, Frequency (10+ grouped), Monetary (<= P99)
   - `plot_top10_brands_revenue`     : Horizontal bar chart of Top-10 brands by overall shop revenue
   - `plot_rfm_heatmap`              : Diagnostic R_score x F_score avg monetary heatmap

2. Direction A — 11 RFM Segments (`Thẻ 7` Hình 1–4):
   - `plot_segment11_share`          : Hình 1 — Customer share (%) vs. revenue share (%)
   - `plot_segment11_spend`          : Hình 2 — Avg monetary & AOV (2-panel horizontal bar)
   - `plot_segment11_behavior`       : Hình 3 — Weighted session conversion vs. true cart abandonment
   - `plot_brand_mix_by_segment11`   : Hình 4 — Top-10 brand revenue mix heatmap vs. shop baseline

3. Direction B — 5 Customer Tiers (`Thẻ 7` Hình 5–8):
   - `plot_tier_share`               : Hình 5 — Customer share (%) vs. revenue share (%)
   - `plot_tier_spend`               : Hình 6 — Avg monetary & AOV (2-panel horizontal bar)
   - `plot_tier_behavior`            : Hình 7 — Weighted session conversion vs. true cart abandonment
   - `plot_brand_mix_by_tier`        : Hình 8 — Top-10 brand revenue mix heatmap vs. shop baseline

4. Stage 4 — 5 Non-Buyer User Intent Tiers (`nonbuyer_intent.py`):
   - `plot_intent_distribution`      : Intent 1 — User count & share (%) across 5 non-buyer intent tiers
   - `plot_intent_engagement`        : Intent 2 — Avg sessions, views, and cart adds per intent tier
   - `plot_intent_cart_share_and_bots`: Intent 3 — User share vs. cart share + Bot traffic impact
"""

from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# ==============================================================================
# Shared Palette & Fixed Segment / Tier Orders (aligned with Bảng 1 & Slides)
# ==============================================================================

# Fixed 5-tier order: highest -> lowest customer value
TIER_ORDER: List[str] = [
    "1. Top Tier",
    "2. High Tier",
    "3. Mid-High Tier",
    "4. Mid Tier",
    "5. Low Tier",
]

# Fixed 11-segment order grouped along the Bảng 1 value hierarchy (Top Tier -> Low Tier)
SEGMENT_11_ORDER: List[str] = [
    "Champions",
    "Loyal Customers",
    "Cannot Lose Them",
    "Potential Loyalist",
    "At Risk",
    "Need Attention",
    "New Customers",
    "Promising",
    "About To Sleep",
    "Hibernating",
    "Lost",
]

# Fixed 5-tier order for Stage 4 Non-Buyer User Intent (highest -> lowest purchase intent)
INTENT_TIER_ORDER: List[str] = [
    "1. Very High Intent (Repeat Cart)",
    "2. High Intent (Single Cart)",
    "3. Medium Intent (Deep Browsers)",
    "4. Low Intent (Casual Browsers)",
    "5. Minimal Intent (Bounce / 1-View)",
]

# Shared dark -> light green palette + gold accent across all report figures
C_MAIN, C_ACCENT = "#2E5E1E", "#E0A526"
TIER_COLORS: Dict[str, tuple] = dict(
    zip(TIER_ORDER, sns.light_palette(C_MAIN, n_colors=7, reverse=True)[:5])
)
SEGMENT_11_COLORS: Dict[str, tuple] = dict(
    zip(SEGMENT_11_ORDER, sns.light_palette(C_MAIN, n_colors=13, reverse=True)[:11])
)
INTENT_TIER_COLORS: Dict[str, tuple] = dict(
    zip(INTENT_TIER_ORDER, sns.light_palette(C_MAIN, n_colors=7, reverse=True)[:5])
)


# ==============================================================================
# Shared Internal Helpers
# ==============================================================================

def _ordered_view(summary_df: pd.DataFrame, index_col: str, order: Sequence[str]) -> pd.DataFrame:
    """Reindex a segment/tier summary dataframe in a fixed display order (dropping absent labels)."""
    present = [label for label in order if label in set(summary_df[index_col])]
    return summary_df.set_index(index_col).reindex(present)


def _grouped_barh(
    ax: plt.Axes,
    df: pd.DataFrame,
    cols: Sequence[str],
    labels: Sequence[str],
    colors: Sequence[str],
    fmt,
    bar_height: float = 0.4,
    label_fontsize: float = 9.0,
) -> None:
    """Draw two horizontal bars side by side per group, with direct data labels."""
    y = np.arange(len(df))
    for i, (col, label, color) in enumerate(zip(cols, labels, colors)):
        bars = ax.barh(y + (i - 0.5) * bar_height, df[col], height=bar_height, color=color, label=label)
        ax.bar_label(bars, labels=[fmt(v) for v in df[col]], padding=3, fontsize=label_fontsize)
    ax.set_yticks(y)
    ax.set_yticklabels(df.index)
    ax.invert_yaxis()
    ax.set_xlim(0, df[list(cols)].max().max() * 1.18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)


def _plot_spend_panels(
    ordered_df: pd.DataFrame,
    palette: Dict[str, tuple],
    suptitle: str,
    figsize: tuple,
) -> plt.Figure:
    """Two-panel horizontal bar chart comparing Avg Monetary ($) and AOV ($)."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    colors = [palette[idx] for idx in ordered_df.index]

    for ax, col, subtitle in zip(
        axes,
        ["avg_monetary", "avg_aov"],
        ["(a) Chi tiêu trung bình / khách ($)", "(b) Giá trị đơn hàng trung bình — AOV ($)"],
    ):
        bars = ax.barh(ordered_df.index, ordered_df[col], color=colors)
        ax.bar_label(bars, labels=[f"${v:,.2f}" for v in ordered_df[col]], padding=3, fontsize=9.5)
        ax.set_xlim(0, ordered_df[col].max() * 1.22)
        ax.set_title(subtitle)
    axes[0].invert_yaxis()

    fig.suptitle(suptitle, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def _plot_brand_mix_heatmap(
    purchases: pd.DataFrame,
    rfm_labeled: pd.DataFrame,
    group_col: str,
    group_order: Sequence[str],
    title: str,
    figsize: tuple,
    rotate_xticks: int = 0,
) -> plt.Figure:
    """
    Two-block heatmap showing share (%) of each segment/tier's revenue coming from the top-10 brands
    (each column sums to 100%) compared against the "Toàn shop" baseline.
    """
    no_brand, other = "(Không rõ brand)", "(Brand khác)"

    pur_grp = purchases[["user_id", "brand", "price"]].merge(
        rfm_labeled[["user_id", group_col]], on="user_id", how="inner"
    )
    pur_grp["brand"] = pur_grp["brand"].fillna(no_brand)

    top10 = (
        pur_grp.loc[pur_grp["brand"] != no_brand]
        .groupby("brand")["price"]
        .sum()
        .nlargest(10)
        .index.tolist()
    )
    pur_grp["brand_group"] = np.where(pur_grp["brand"].isin(top10 + [no_brand]), pur_grp["brand"], other)

    rev = pur_grp.pivot_table(
        index="brand_group", columns=group_col, values="price", aggfunc="sum", fill_value=0
    )
    rev.insert(0, "Toàn shop", rev.sum(axis=1))

    present_groups = [g for g in group_order if g in rev.columns]
    brand_share = (rev / rev.sum() * 100).reindex(
        index=top10 + [other, no_brand], columns=["Toàn shop"] + present_groups
    )

    n_cust = rfm_labeled[group_col].value_counts()
    col_labels = [f"Toàn shop\n(n={len(rfm_labeled):,})"] + [
        f"{g}\n(n={n_cust.get(g, 0):,})" for g in present_groups
    ]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=figsize, gridspec_kw={"height_ratios": [10, 2], "hspace": 0.04}
    )
    sns.heatmap(
        brand_share.loc[top10],
        ax=ax_top,
        cmap="Greens",
        annot=True,
        fmt=".1f",
        cbar=False,
        linewidths=0.5,
        linecolor="white",
        xticklabels=False,
    )
    sns.heatmap(
        brand_share.loc[[other, no_brand]],
        ax=ax_bot,
        cmap="Greys",
        vmin=0,
        vmax=100,
        annot=True,
        fmt=".1f",
        cbar=False,
        linewidths=0.5,
        linecolor="white",
        xticklabels=col_labels,
    )
    for ax in (ax_top, ax_bot):
        ax.axvline(1, color="black", lw=2)  # separates the "Toàn shop" baseline
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="y", rotation=0)

    ax_bot.tick_params(axis="x", rotation=rotate_xticks)
    if rotate_xticks:
        for lbl in ax_bot.get_xticklabels():
            lbl.set_ha("right")

    ax_top.set_title(
        f"{title}\n(Ô = % doanh thu của cột đó; mỗi cột cộng lại = 100%)",
        fontweight="bold",
    )
    return fig


# ==============================================================================
# 1. Descriptive Overview Charts (`RFM` tab Charts 1–3 + RFM Heatmap)
# ==============================================================================

def plot_monthly_revenue_orders(purchases: pd.DataFrame) -> plt.Figure:
    """Overview Chart 1: Monthly revenue (bars) and unique purchase sessions/orders (line)."""
    monthly = (
        purchases.groupby("month", observed=True)
        .agg(
            revenue=("price", "sum"),
            orders=("user_session", "nunique"),
        )
        .sort_index()
    )
    months = monthly.index.astype(str)

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    bars = ax1.bar(months, monthly["revenue"] / 1e6, color=C_MAIN, width=0.6, label="Doanh thu")
    ax1.bar_label(bars, labels=[f"${v / 1e6:.2f}M" for v in monthly["revenue"]], padding=3, fontsize=9)
    ax1.set_ylabel("Doanh thu (triệu $)")
    ax1.set_ylim(0, monthly["revenue"].max() / 1e6 * 1.65)

    ax2 = ax1.twinx()
    ax2.plot(months, monthly["orders"] / 1e3, color=C_ACCENT, marker="o", lw=2.5, label="Số đơn hàng")
    for x, v in zip(months, monthly["orders"]):
        ax2.annotate(
            f"{v / 1e3:,.1f}K",
            (x, v / 1e3),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            color=C_ACCENT,
            fontweight="bold",
        )
    ax2.set_ylim(-monthly["orders"].max() / 1e3 * 1.6, monthly["orders"].max() / 1e3 * 1.25)
    ax2.set_yticks([])
    ax2.grid(False)

    h1, _ = ax1.get_legend_handles_labels()
    h2, _ = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        ["Doanh thu (triệu $)", "Số đơn hàng (nghìn phiên mua)"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
    )
    ax1.set_title("Biểu đồ tổng quan 1. Doanh thu & số đơn hàng theo tháng (10/2019 – 02/2020)", fontweight="bold", pad=30)
    fig.tight_layout()
    return fig


def plot_rfm_distributions_report(rfm_df: pd.DataFrame) -> plt.Figure:
    """Overview Chart 2: Recency histogram, Frequency bars (10+ grouped), Monetary histogram clipped at P99."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # (a) Recency
    r = rfm_df["recency"]
    axes[0].hist(r, bins=range(0, int(r.max()) + 6, 5), color=C_MAIN, edgecolor="white")
    axes[0].axvline(r.median(), color=C_ACCENT, ls="--", lw=2, label=f"Trung vị = {r.median():.0f} ngày")
    axes[0].set_title("(a) Recency (ngày)")
    axes[0].set_xlabel("Số ngày từ lần mua cuối đến mốc chốt")
    axes[0].set_ylabel("Số khách hàng")
    axes[0].legend()

    # (b) Frequency: group >= 10 orders into one bar
    f_counts = rfm_df["frequency"].clip(upper=10).value_counts().sort_index()
    f_pct = f_counts / f_counts.sum() * 100
    f_labels = ["10+" if i == 10 else str(i) for i in f_counts.index]
    bars = axes[1].bar(f_labels, f_counts.values, color=C_MAIN)
    axes[1].bar_label(bars, labels=[f"{p:.1f}%" for p in f_pct], padding=2, fontsize=8)
    axes[1].set_title(f"(b) Frequency — {f_pct.iloc[0]:.2f}% khách chỉ mua 1 đơn")
    axes[1].set_xlabel("Số đơn hàng (phiên mua)")
    axes[1].set_ylim(0, f_counts.max() * 1.12)

    # (c) Monetary: clipped at P99 for readability
    m = rfm_df["monetary"]
    p99 = m.quantile(0.99)
    axes[2].hist(m[m <= p99], bins=50, color=C_MAIN, edgecolor="white")
    axes[2].axvline(m.median(), color=C_ACCENT, ls="--", lw=2, label=f"Trung vị = ${m.median():.2f}")
    axes[2].set_title(f"(c) Monetary (\\$) — hiển thị ≤ P99 (\\${p99:,.0f})")
    axes[2].set_xlabel(f"Tổng chi tiêu 5 tháng ({(m > p99).sum():,} khách > P99 bị ẩn)")
    axes[2].legend()

    fig.suptitle(
        f"Biểu đồ tổng quan 2. Phân phối của Recency, Frequency, Monetary ({len(rfm_df):,} khách hàng)",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def plot_top10_brands_revenue(purchases: pd.DataFrame) -> plt.Figure:
    """Overview Chart 3 (`RFM` tab Chart 3): Horizontal bar chart of Top 10 Brands by total shop revenue."""
    total_rev = float(purchases["price"].sum())
    named = purchases.dropna(subset=["brand"])
    top10 = named.groupby("brand")["price"].sum().nlargest(10).reset_index()
    top10["share_pct"] = top10["price"] / max(total_rev, 1e-9) * 100

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = sns.light_palette(C_MAIN, n_colors=12, reverse=True)[: len(top10)]
    bars = ax.barh(top10["brand"], top10["price"] / 1e3, color=colors)
    ax.bar_label(
        bars,
        labels=[f"${rev:,.0f} ({pct:.2f}%)" for rev, pct in zip(top10["price"], top10["share_pct"])],
        padding=4,
        fontsize=9,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Doanh thu (nghìn $)")
    ax.set_xlim(0, (top10["price"].max() / 1e3) * 1.32)

    missing_pct = purchases["brand"].isna().sum() / max(len(purchases), 1) * 100
    top10_share = top10["share_pct"].sum()
    ax.set_title(
        "Biểu đồ tổng quan 3. Top 10 thương hiệu dẫn đầu doanh thu toàn shop (10/2019 – 02/2020)\n"
        f"(Top 10 chiếm {top10_share:.1f}% tổng doanh thu sạch; {missing_pct:.1f}% lượt mua không ghi nhận brand)",
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    return fig


def plot_rfm_heatmap(rfm_df: pd.DataFrame) -> plt.Figure:
    """Diagnostic Heatmap of Average Monetary Value ($) across R_score and F_score grid."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    pivot_m = rfm_df.pivot_table(
        index="F_score",
        columns="R_score",
        values="monetary",
        aggfunc="mean",
    ).sort_index(ascending=False)

    sns.heatmap(
        pivot_m,
        annot=True,
        fmt=".1f",
        cmap="YlGn",
        cbar_kws={"label": "Avg Monetary ($)"},
        ax=ax,
    )
    ax.set_title("RFM Heatmap: Chi tiêu trung bình ($) theo R_score & F_score", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recency Score (R_score)")
    ax.set_ylabel("Frequency Score (F_score)")
    fig.tight_layout()
    return fig


# ==============================================================================
# 2. Direction A — 11 RFM Segments (`Thẻ 7`: Hình 1–4)
# ==============================================================================

def plot_segment11_share(summary_11: pd.DataFrame) -> plt.Figure:
    """Hình 1 (`Thẻ 7`): Customer share (%) vs. revenue share (%) of the 11 RFM segments."""
    segs = _ordered_view(summary_11, "segment_11", SEGMENT_11_ORDER)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    _grouped_barh(
        ax,
        segs,
        ["customer_share_pct", "revenue_share_pct"],
        ["Tỷ trọng khách hàng (%)", "Tỷ trọng doanh thu (%)"],
        [C_ACCENT, C_MAIN],
        lambda v: f"{v:.2f}%",
        bar_height=0.42,
        label_fontsize=8.5,
    )
    ax.set_xlabel(f"% trên tổng {int(summary_11['customer_count'].sum()):,} khách hàng / tổng doanh thu sạch")
    ax.set_title(
        "Hình 1. Tỷ trọng khách hàng và tỷ trọng doanh thu của mười một phân khúc RFM",
        fontweight="bold",
        pad=30,
    )
    fig.tight_layout()
    return fig


def plot_segment11_spend(summary_11: pd.DataFrame) -> plt.Figure:
    """Hình 2 (`Thẻ 7`): Avg monetary per customer & AOV across the 11 RFM segments."""
    segs = _ordered_view(summary_11, "segment_11", SEGMENT_11_ORDER)
    return _plot_spend_panels(
        segs,
        SEGMENT_11_COLORS,
        suptitle="Hình 2. Chi tiêu trung bình mỗi khách và giá trị đơn trung bình (AOV) của mười một phân khúc RFM",
        figsize=(15, 7.2),
    )


def plot_segment11_behavior(summary_11: pd.DataFrame) -> plt.Figure:
    """Hình 3 (`Thẻ 7`): Weighted session conversion rate vs. true cart abandonment rate of the 11 RFM segments."""
    behavior = _ordered_view(summary_11, "segment_11", SEGMENT_11_ORDER)[
        ["weighted_conv_rate", "avg_cart_abandon"]
    ] * 100
    fig, ax = plt.subplots(figsize=(11, 7.5))
    _grouped_barh(
        ax,
        behavior,
        ["weighted_conv_rate", "avg_cart_abandon"],
        ["Tỷ lệ chuyển đổi phiên có trọng số (%)", "Tỷ lệ bỏ giỏ hàng thực (%)"],
        [C_MAIN, C_ACCENT],
        lambda v: f"{v:.1f}%",
        bar_height=0.42,
        label_fontsize=8.5,
    )
    ax.set_xlabel("%")
    ax.set_title(
        "Hình 3. Tỷ lệ chuyển đổi phiên có trọng số và tỷ lệ bỏ giỏ hàng thực của mười một phân khúc RFM",
        fontweight="bold",
        pad=30,
    )
    fig.tight_layout()
    return fig


def plot_brand_mix_by_segment11(purchases: pd.DataFrame, rfm_11: pd.DataFrame) -> plt.Figure:
    """Hình 4 (`Thẻ 7`): Top-10 brand revenue mix (%) per RFM segment vs. shop-wide baseline."""
    return _plot_brand_mix_heatmap(
        purchases=purchases,
        rfm_labeled=rfm_11,
        group_col="segment_11",
        group_order=SEGMENT_11_ORDER,
        title="Hình 4. Cơ cấu doanh thu theo mười thương hiệu lớn nhất trong từng phân khúc RFM so với toàn shop",
        figsize=(15.5, 9.0),
        rotate_xticks=30,
    )


# ==============================================================================
# 3. Direction B — 5 Customer Tiers (`Thẻ 7`: Hình 5–8)
# ==============================================================================

def plot_tier_share(summary_5: pd.DataFrame) -> plt.Figure:
    """Hình 5 (`Thẻ 7`): Customer share (%) vs. revenue share (%) of the 5 customer tiers."""
    tiers = _ordered_view(summary_5, "customer_tier", TIER_ORDER)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    _grouped_barh(
        ax,
        tiers,
        ["customer_share_pct", "revenue_share_pct"],
        ["Tỷ trọng khách hàng (%)", "Tỷ trọng doanh thu (%)"],
        [C_ACCENT, C_MAIN],
        lambda v: f"{v:.2f}%",
    )
    ax.set_xlabel(f"% trên tổng {int(summary_5['customer_count'].sum()):,} khách hàng / tổng doanh thu sạch")
    ax.set_title(
        "Hình 5. Tỷ trọng khách hàng và tỷ trọng doanh thu của năm nhóm giá trị (Tier)",
        fontweight="bold",
        pad=30,
    )
    fig.tight_layout()
    return fig


def plot_tier_spend(summary_5: pd.DataFrame) -> plt.Figure:
    """Hình 6 (`Thẻ 7`): Avg monetary per customer & AOV across the 5 customer tiers."""
    tiers = _ordered_view(summary_5, "customer_tier", TIER_ORDER)
    return _plot_spend_panels(
        tiers,
        TIER_COLORS,
        suptitle="Hình 6. Chi tiêu trung bình mỗi khách và giá trị đơn trung bình (AOV) của năm nhóm giá trị (Tier)",
        figsize=(14, 5.2),
    )


def plot_tier_behavior(summary_5: pd.DataFrame) -> plt.Figure:
    """Hình 7 (`Thẻ 7`): Weighted session conversion rate vs. true cart abandonment rate of the 5 customer tiers."""
    behavior = _ordered_view(summary_5, "customer_tier", TIER_ORDER)[
        ["weighted_conv_rate", "avg_cart_abandon"]
    ] * 100
    fig, ax = plt.subplots(figsize=(10, 5.5))
    _grouped_barh(
        ax,
        behavior,
        ["weighted_conv_rate", "avg_cart_abandon"],
        ["Tỷ lệ chuyển đổi phiên có trọng số (%)", "Tỷ lệ bỏ giỏ hàng thực (%)"],
        [C_MAIN, C_ACCENT],
        lambda v: f"{v:.1f}%",
    )
    ax.set_xlabel("%")
    ax.set_title(
        "Hình 7. Tỷ lệ chuyển đổi phiên có trọng số và tỷ lệ bỏ giỏ hàng thực của năm nhóm giá trị (Tier)",
        fontweight="bold",
        pad=30,
    )
    fig.tight_layout()
    return fig


def plot_brand_mix_by_tier(purchases: pd.DataFrame, rfm_5: pd.DataFrame) -> plt.Figure:
    """Hình 8 (`Thẻ 7`): Top-10 brand revenue mix (%) per customer tier vs. shop-wide baseline."""
    return _plot_brand_mix_heatmap(
        purchases=purchases,
        rfm_labeled=rfm_5,
        group_col="customer_tier",
        group_order=TIER_ORDER,
        title="Hình 8. Cơ cấu doanh thu theo mười thương hiệu lớn nhất trong từng nhóm giá trị (Tier) so với toàn shop",
        figsize=(12, 8.5),
        rotate_xticks=0,
    )


# ==============================================================================
# 4. Stage 4 — 5 Non-Buyer User Intent Tiers
# ==============================================================================

def plot_intent_distribution(intent_summary: pd.DataFrame, bot_summary: pd.DataFrame) -> plt.Figure:
    """Stage 4 Chart 1: User count & share (%) across the 5 Non-Buyer Intent Tiers."""
    df = _ordered_view(intent_summary, "intent_tier", INTENT_TIER_ORDER)
    colors = [INTENT_TIER_COLORS[t] for t in df.index]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.barh(df.index, df["user_share_pct"], color=colors)
    ax.bar_label(
        bars,
        labels=[f"{int(cnt):,} ({pct:.2f}%)" for cnt, pct in zip(df["user_count"], df["user_share_pct"])],
        padding=4,
        fontsize=9.5,
    )
    ax.invert_yaxis()
    ax.set_xlabel(f"% trên tổng {int(df['user_count'].sum()):,} người dùng chưa mua hợp lệ")
    ax.set_xlim(0, df["user_share_pct"].max() * 1.32)

    bot_row = bot_summary[bot_summary["group"].str.contains("Bot", case=False, na=False)]
    bot_cnt = int(bot_row["user_count"].iloc[0]) if len(bot_row) else 0
    cart_abandon_pct = df.loc[
        [t for t in INTENT_TIER_ORDER[:2] if t in df.index], "user_share_pct"
    ].sum()
    ax.set_title(
        "Giai đoạn 4 — Biểu đồ 1. Quy mô 5 tầng ý định mua hàng của tệp người dùng chưa mua\n"
        f"(Nhóm đã thêm giỏ chiếm {cart_abandon_pct:.2f}%; đã tách riêng {bot_cnt:,} tài khoản nghi vấn Bot/Scraper)",
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    return fig


def plot_intent_engagement(intent_summary: pd.DataFrame) -> plt.Figure:
    """Stage 4 Chart 2: Two-panel engagement depth (Avg Sessions vs. Avg Views & Avg Carts) per Intent Tier."""
    df = _ordered_view(intent_summary, "intent_tier", INTENT_TIER_ORDER)
    colors = [INTENT_TIER_COLORS[t] for t in df.index]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)

    # Panel (a): Avg Sessions per user
    bars_s = axes[0].barh(df.index, df["avg_sessions"], color=colors)
    axes[0].bar_label(bars_s, labels=[f"{v:.2f}" for v in df["avg_sessions"]], padding=3, fontsize=9.5)
    axes[0].set_xlim(0, df["avg_sessions"].max() * 1.22)
    axes[0].set_title("(a) Số phiên truy cập trung bình / người")
    axes[0].set_xlabel("Số phiên trung bình")
    axes[0].invert_yaxis()

    # Panel (b): Avg Views vs Avg Carts (grouped)
    y = np.arange(len(df))
    h = 0.38
    b_views = axes[1].barh(y - h / 2, df["avg_views"], height=h, color=C_MAIN, label="Lượt xem TB (Avg Views)")
    b_carts = axes[1].barh(y + h / 2, df["avg_carts"], height=h, color=C_ACCENT, label="Lượt thêm giỏ TB (Avg Carts)")
    axes[1].bar_label(b_views, labels=[f"{v:.1f}" for v in df["avg_views"]], padding=3, fontsize=9)
    axes[1].bar_label(b_carts, labels=[f"{v:.1f}" for v in df["avg_carts"]], padding=3, fontsize=9)
    axes[1].set_xlim(0, max(df["avg_views"].max(), df["avg_carts"].max()) * 1.22)
    axes[1].set_title("(b) Lượt xem & lượt thêm giỏ trung bình / người")
    axes[1].set_xlabel("Số sự kiện trung bình")
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle(
        "Giai đoạn 4 — Biểu đồ 2. Độ sâu tương tác theo 5 tầng ý định của tệp người dùng chưa mua",
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return fig


def plot_intent_cart_share_and_bots(intent_summary: pd.DataFrame, bot_summary: pd.DataFrame) -> plt.Figure:
    """
    Stage 4 Chart 3:
    - Panel (a): User share (%) vs. View share (%) vs. Cart share (%) across the 5 Intent Tiers.
    - Panel (b): Suspected Bot/Scraper impact (% of non-buyer users vs. % of views & carts).
    """
    df = _ordered_view(intent_summary, "intent_tier", INTENT_TIER_ORDER)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): User Share vs. Cart Share across 5 Intent Tiers
    _grouped_barh(
        axes[0],
        df,
        ["user_share_pct", "cart_share_pct"],
        ["Tỷ trọng người dùng (%)", "Tỷ trọng lượt thêm giỏ (%)"],
        [C_ACCENT, C_MAIN],
        lambda v: f"{v:.1f}%",
        bar_height=0.4,
        label_fontsize=8.8,
    )
    axes[0].set_xlabel("% trên tổng người dùng chưa mua hợp lệ")
    axes[0].set_title("(a) Tỷ trọng người dùng vs. lượt thêm giỏ (5 tầng ý định)", pad=26)

    # Panel (b): Bot vs. Human Traffic Share on Users / Views / Carts
    bot_row = bot_summary[bot_summary["group"].str.contains("Bot", case=False, na=False)]
    if len(bot_row):
        metrics = ["Người dùng\n(Users)", "Lượt xem\n(Views)", "Lượt thêm giỏ\n(Carts)", "Lượt xóa giỏ\n(Removes)"]
        bot_vals = [
            float(bot_row["user_share_pct"].iloc[0]),
            float(bot_row["view_share_pct"].iloc[0]),
            float(bot_row["cart_share_pct"].iloc[0]),
            float(bot_row["remove_share_pct"].iloc[0]),
        ]
        bars = axes[1].bar(metrics, bot_vals, color="#B84A39", width=0.55)
        axes[1].bar_label(bars, labels=[f"{v:.2f}%" for v in bot_vals], padding=3, fontsize=9.5, fontweight="bold")
        axes[1].set_ylim(0, max(bot_vals) * 1.28)
        axes[1].set_ylabel("% trong tổng tệp chưa mua")
        axes[1].set_title(
            f"(b) Tác động của {int(bot_row['user_count'].iloc[0]):,} tài khoản nghi vấn Bot\n"
            "(Chỉ 0.42% user nhưng tạo tỷ trọng lớn lượt thêm/xóa giỏ)",
            pad=10,
        )

    fig.suptitle(
        "Giai đoạn 4 — Biểu đồ 3. Tập trung hành vi thêm giỏ hàng & tác động lọc nhiễu Bot/Scraper",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig
