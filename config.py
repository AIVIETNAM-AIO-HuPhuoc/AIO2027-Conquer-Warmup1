import os
from pathlib import Path
from typing import Optional

# Base paths
BASE_DIR = Path(__file__).resolve().parent


def load_env_files() -> None:
    """Automatically load environment variables (including `export KEY="VAL"`) from `.env` and `.env.local`."""
    for env_name in (".env", ".env.local"):
        env_path = BASE_DIR / env_name
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" in line:
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val and val not in ("your_kaggle_username", "your_kaggle_api_key"):
                    os.environ[key] = val


load_env_files()
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
Purchases_CHUNKS_DIR = PROCESSED_DATA_DIR / "purchases_by_month"
OUTPUT_DIR = BASE_DIR / "outputs"

# Doc-aligned chart output folders (matching Google Doc report structure)
CHARTS_DIR = OUTPUT_DIR / "charts"
CHARTS_OVERVIEW_DIR = CHARTS_DIR / "01_data_cleaning_and_overview"
CHARTS_DIRECTION_A_DIR = CHARTS_DIR / "02_rfm_direction_a_11_segments"
CHARTS_DIRECTION_B_DIR = CHARTS_DIR / "03_rfm_direction_b_5_tiers"
CHARTS_STAGE4_INTENT_DIR = CHARTS_DIR / "04_stage4_nonbuyer_5_intent_tiers"

# Kaggle dataset & kernel identifiers
# Reference notebook: https://www.kaggle.com/code/juncuong/warnup
# Input dataset (2.43 GB, 5 monthly CSVs): https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop
KAGGLE_DATASET = "mkechinov/ecommerce-events-history-in-cosmetics-shop"
KAGGLE_KERNEL = "juncuong/warnup"
EXPECTED_RAW_CSVS = [
    "2019-Oct.csv",
    "2019-Nov.csv",
    "2019-Dec.csv",
    "2020-Jan.csv",
    "2020-Feb.csv",
]

# Month mapping from raw CSV filenames
MONTH_MAP = {
    "2019-Oct": "2019-10",
    "2019-Nov": "2019-11",
    "2019-Dec": "2019-12",
    "2020-Jan": "2020-01",
    "2020-Feb": "2020-02",
}

ALL_COLS = [
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
]

USE_COLS = [
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "brand",
    "price",
    "user_id",
    "user_session",
]

DTYPES = {
    "event_type": "category",
    "product_id": "int32",
    "category_id": "int64",
    "brand": "object",
    "price": "float64",  # float64 to prevent rounding error across >20M rows
    "user_id": "int64",
    "user_session": "object",
}

# Cleaning policy (aligned with report tab `Dữ liệu và thiết kế thí nghiệm`)
# PUR_DUP_CAP = None: keep all duplicate purchase rows and log duplicate-group counts by month
PUR_DUP_CAP: Optional[int] = None

# Pre-processed artifact paths (CSV & small chunks)
PREPROCESSED_SENTINEL_CSV = PROCESSED_DATA_DIR / "pre-processed.csv"
USER_BEHAVIOR_CSV = PROCESSED_DATA_DIR / "all_user_behavior_5m.csv"
ANOMALIES_CSV = PROCESSED_DATA_DIR / "anomalies_price_le0.csv"
AUDIT_MISSING_CSV = PROCESSED_DATA_DIR / "audit_missing_summary.csv"
AUDIT_DUPLICATES_CSV = PROCESSED_DATA_DIR / "audit_duplicates_nov.csv"
MONTHLY_SUMMARY_CSV = PROCESSED_DATA_DIR / "monthly_cleaning_summary.csv"
CLEANING_FUNNEL_CSV = PROCESSED_DATA_DIR / "cleaning_funnel_summary.csv"
PURCHASE_DUP_LOG_CSV = PROCESSED_DATA_DIR / "purchase_duplicate_groups_log.csv"

# RFM & Stage 4 Non-Buyer Intent output artifact paths
RFM_SCORED_BASE_CSV = OUTPUT_DIR / "rfm_scored_base.csv"
RFM_11_PROFILES_CSV = OUTPUT_DIR / "rfm_11_segments_profiles.csv"
RFM_11_SUMMARY_CSV = OUTPUT_DIR / "rfm_11_segments_summary.csv"
RFM_5_PROFILES_CSV = OUTPUT_DIR / "rfm_5_tiers_profiles.csv"
RFM_5_SUMMARY_CSV = OUTPUT_DIR / "rfm_5_tiers_summary.csv"
RFM_CROSSWALK_CSV = OUTPUT_DIR / "rfm_tier_segment_crosswalk.csv"
RFM_OVERVIEW_KPIS_CSV = OUTPUT_DIR / "rfm_overview_kpis.csv"
RFM_DESCRIBE_STATS_CSV = OUTPUT_DIR / "rfm_describe_stats.csv"
RFM_CUSTOMER_PROFILES_CSV = OUTPUT_DIR / "rfm_customer_profiles.csv"
NONBUYER_INTENT_SUMMARY_CSV = OUTPUT_DIR / "nonbuyer_5_intent_summary.csv"
NONBUYER_BOT_SUMMARY_CSV = OUTPUT_DIR / "nonbuyer_bot_summary.csv"


def ensure_dirs() -> None:
    """Ensure all data, output, and doc-aligned chart directories exist."""
    for d in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        Purchases_CHUNKS_DIR,
        OUTPUT_DIR,
        CHARTS_OVERVIEW_DIR,
        CHARTS_DIRECTION_A_DIR,
        CHARTS_DIRECTION_B_DIR,
        CHARTS_STAGE4_INTENT_DIR,
    ]:
        os.makedirs(d, exist_ok=True)
