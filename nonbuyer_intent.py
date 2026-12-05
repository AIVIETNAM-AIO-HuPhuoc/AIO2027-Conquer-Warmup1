"""
Stage 4 — Non-Buyer User Intent Segmentation Module (`nonbuyer_intent.py`)
Segments the ~1.52M non-buying human visitors (`purchase_sessions == 0` & `is_suspected_bot == 0`)
into 5 Behavioral Purchase-Intent Tiers (highest -> lowest intent), while separately summarizing
the 6,449 suspected bot/scraper accounts flagged in Step 5 of data cleaning.

5 Non-Buyer Intent Tiers:
- 1. Very High Intent (Repeat Cart)   : cart_sessions >= 2
- 2. High Intent (Single Cart)        : cart_sessions == 1
- 3. Medium Intent (Deep Browsers)    : cart_sessions == 0 & total_views >= 6
- 4. Low Intent (Casual Browsers)     : cart_sessions == 0 & 2 <= total_views <= 5
- 5. Minimal Intent (Bounce / 1-View) : cart_sessions == 0 & total_views <= 1
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    NONBUYER_BOT_SUMMARY_CSV,
    NONBUYER_INTENT_SUMMARY_CSV,
    USER_BEHAVIOR_CSV,
    ensure_dirs,
)

INTENT_TIER_ORDER: List[str] = [
    "1. Very High Intent (Repeat Cart)",
    "2. High Intent (Single Cart)",
    "3. Medium Intent (Deep Browsers)",
    "4. Low Intent (Casual Browsers)",
    "5. Minimal Intent (Bounce / 1-View)",
]


def assign_5_intent_tiers(nonbuyers_df: pd.DataFrame) -> pd.Series:
    """Vectorized assignment of 5 purchase-intent tiers for human non-buyers."""
    conditions = [
        nonbuyers_df["cart_sessions"] >= 2,
        nonbuyers_df["cart_sessions"] == 1,
        (nonbuyers_df["cart_sessions"] == 0) & (nonbuyers_df["total_views"] >= 6),
        (nonbuyers_df["cart_sessions"] == 0) & (nonbuyers_df["total_views"].between(2, 5)),
    ]
    return pd.Series(
        np.select(conditions, INTENT_TIER_ORDER[:4], default=INTENT_TIER_ORDER[4]),
        index=nonbuyers_df.index,
        name="intent_tier",
    )


def run_nonbuyer_intent_segmentation(
    user_behavior: Optional[pd.DataFrame] = None,
    save_output: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Segment non-buying users (`purchase_sessions == 0`) into 5 Intent Tiers (excluding suspected bots)
    and produce:
    - `intent_summary`: KPI summary for each of the 5 human non-buyer intent tiers
    - `bot_summary`: Comparison table of Human Non-Buyers vs. Suspected Bots/Scrapers
    """
    ensure_dirs()
    beh_df = user_behavior.copy() if user_behavior is not None else pd.read_csv(USER_BEHAVIOR_CSV)

    nonbuyers = beh_df[beh_df["purchase_sessions"] == 0].copy()
    if "is_suspected_bot" not in nonbuyers.columns:
        nonbuyers["is_suspected_bot"] = (
            (nonbuyers["total_carts"] > 50) | (nonbuyers["total_views"] > 200)
        ).astype("int8")

    # 1. Human vs. Suspected Bot impact summary (explains Step 5 bot flagging)
    total_nb_users = max(len(nonbuyers), 1)
    total_nb_views = max(float(nonbuyers["total_views"].sum()), 1.0)
    total_nb_carts = max(float(nonbuyers["total_carts"].sum()), 1.0)
    total_nb_removes = max(float(nonbuyers["total_removes"].sum()), 1.0)

    bot_rows = []
    for flag_val, label in [(0, "Khách chưa mua hợp lệ (Human)"), (1, "Tài khoản nghi vấn Bot / Scraper")]:
        sub = nonbuyers[nonbuyers["is_suspected_bot"] == flag_val]
        u_cnt = int(len(sub))
        v_sum = int(sub["total_views"].sum())
        c_sum = int(sub["total_carts"].sum())
        r_sum = int(sub["total_removes"].sum())
        bot_rows.append(
            {
                "group": label,
                "user_count": u_cnt,
                "user_share_pct": round(u_cnt / total_nb_users * 100, 2),
                "total_views": v_sum,
                "view_share_pct": round(v_sum / total_nb_views * 100, 2),
                "total_carts": c_sum,
                "cart_share_pct": round(c_sum / total_nb_carts * 100, 2),
                "total_removes": r_sum,
                "remove_share_pct": round(r_sum / total_nb_removes * 100, 2),
                "avg_views": round(v_sum / max(u_cnt, 1), 2),
                "avg_carts": round(c_sum / max(u_cnt, 1), 2),
            }
        )
    bot_summary = pd.DataFrame(bot_rows)

    # 2. 5 Intent Tiers on human non-buyers (`is_suspected_bot == 0`)
    human_nb = nonbuyers[nonbuyers["is_suspected_bot"] == 0].copy()
    human_nb["intent_tier"] = assign_5_intent_tiers(human_nb)

    total_human = max(len(human_nb), 1)
    total_human_views = max(float(human_nb["total_views"].sum()), 1.0)
    total_human_carts = max(float(human_nb["total_carts"].sum()), 1.0)

    intent_summary = human_nb.groupby("intent_tier", as_index=False).agg(
        user_count=("user_id", "count"),
        total_sessions=("total_sessions", "sum"),
        avg_sessions=("total_sessions", "mean"),
        total_views=("total_views", "sum"),
        avg_views=("total_views", "mean"),
        total_carts=("total_carts", "sum"),
        avg_carts=("total_carts", "mean"),
        total_removes=("total_removes", "sum"),
        avg_removes=("total_removes", "mean"),
        avg_abandoned_cart_sessions=("abandoned_cart_sessions", "mean"),
    )

    intent_summary["user_share_pct"] = (intent_summary["user_count"] / total_human * 100).round(2)
    intent_summary["view_share_pct"] = (intent_summary["total_views"] / total_human_views * 100).round(2)
    intent_summary["cart_share_pct"] = (intent_summary["total_carts"] / total_human_carts * 100).round(2)
    intent_summary["remove_to_cart_pct"] = np.where(
        intent_summary["total_carts"] > 0,
        (intent_summary["total_removes"] / intent_summary["total_carts"] * 100).round(1),
        0.0,
    )

    # Enforce canonical Tier 1 -> Tier 5 ordering
    intent_summary["intent_tier"] = pd.Categorical(
        intent_summary["intent_tier"], categories=INTENT_TIER_ORDER, ordered=True
    )
    intent_summary = intent_summary.sort_values("intent_tier").reset_index(drop=True)
    intent_summary["intent_tier"] = intent_summary["intent_tier"].astype(str)

    # Round float averages for clean reporting
    for col in ["avg_sessions", "avg_views", "avg_carts", "avg_removes", "avg_abandoned_cart_sessions"]:
        intent_summary[col] = intent_summary[col].round(2)

    if save_output:
        intent_summary.to_csv(NONBUYER_INTENT_SUMMARY_CSV, index=False)
        bot_summary.to_csv(NONBUYER_BOT_SUMMARY_CSV, index=False)

    print("\n=== [STAGE 4] 5 NON-BUYER USER INTENT TIERS SUMMARY (HUMAN ONLY) ===")
    cols = [
        "intent_tier",
        "user_count",
        "user_share_pct",
        "avg_sessions",
        "avg_views",
        "avg_carts",
        "cart_share_pct",
        "remove_to_cart_pct",
    ]
    print(intent_summary[cols].to_string(index=False))
    print("\n=== [STAGE 4] HUMAN NON-BUYERS vs. SUSPECTED BOTS ===")
    print(bot_summary[["group", "user_count", "user_share_pct", "view_share_pct", "cart_share_pct"]].to_string(index=False))

    return intent_summary, bot_summary
