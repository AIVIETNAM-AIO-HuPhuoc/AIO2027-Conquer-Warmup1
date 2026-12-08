.PHONY: install setup-from-kernel setup-from-raw track-data generate-outputs track-outputs run-charts streamlit

PYTHON ?= python3
FORCE_FLAG := $(if $(filter 1 true,$(FORCE)),--force,)

# 1. Install project dependencies
install:
	$(PYTHON) -m pip install -r requirements.txt

# 2A. Run setup_data.py from Kaggle kernel (juncuong/warnup) and split into small CSVs (pass FORCE=1 to overwrite)
setup-from-kernel:
	$(PYTHON) setup_data.py --from-kernel $(FORCE_FLAG)

# 2B. Run setup_data.py from local raw CSV files placed in data/raw/ (pass FORCE=1 to overwrite)
setup-from-raw:
	$(PYTHON) setup_data.py --from-raw $(FORCE_FLAG)

# 3. Track the generated pre-processed CSV files in Git (skips if already tracked unless FORCE=1 is set)
track-data:
	@if [ "$(FORCE)" != "1" ] && [ -f data/processed/pre-processed.csv ] && git ls-files --error-unmatch data/processed/pre-processed.csv >/dev/null 2>&1; then \
		echo "[Git Track] Pre-processed CSV files in data/processed/ already exist and are tracked. Skipping (run 'make track-data FORCE=1' or use --force to re-stage)."; \
	elif [ ! -f data/processed/pre-processed.csv ]; then \
		echo "[Git Track Error] No pre-processed CSV files found in data/processed/. Run 'make setup-from-kernel' or 'make setup-from-raw' first."; \
		exit 1; \
	else \
		git add data/processed/*.csv data/processed/purchases_by_month/*.csv; \
		git status; \
	fi

# 4. Generate / regenerate all outputs (compact summary CSVs + 15 report PNGs in outputs/charts/) for low-RAM Streamlit hosting
generate-outputs:
	$(PYTHON) main.py --regenerate

# 5. Stage lightweight pre-generated outputs & charts in Git for Streamlit Community Cloud (1 GB RAM safe)
track-outputs:
	git add outputs/charts/ \
		outputs/rfm_overview_kpis.csv \
		outputs/rfm_describe_stats.csv \
		outputs/rfm_11_segments_summary.csv \
		outputs/rfm_5_tiers_summary.csv \
		outputs/rfm_tier_segment_crosswalk.csv \
		outputs/rfm_customer_profiles.csv \
		outputs/nonbuyer_5_intent_summary.csv \
		outputs/nonbuyer_bot_summary.csv
	git status

# 6. Run main.py core RFM logic, export summary CSVs/PNGs, and display interactive Matplotlib chart windows
run-charts:
	$(PYTHON) main.py --show-plots

# 7. Launch interactive Streamlit dashboard (uses pre-generated outputs/ in low-RAM mode)
streamlit:
	$(PYTHON) -m streamlit run main.py
