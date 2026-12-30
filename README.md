# FraudLens: Transaction Fraud Detection System

[![CI](https://github.com/MahdiHbb1/fraud-app-project/actions/workflows/ci.yml/badge.svg)](https://github.com/MahdiHbb1/fraud-app-project/actions/workflows/ci.yml)

AI-based transaction fraud detection dashboard built with Streamlit and scikit-learn for **BMT Insan Mandiri** financial cooperative. Designed to support both single-transaction screening and batch CSV/Excel audit workflows while preserving original human-readable transaction records.

Live deployment target: [fraudlens.streamlit.app](https://fraudlens.streamlit.app)

## Architecture

```mermaid
flowchart LR
    A["Input: CSV, Excel, or Form"] --> B["Smart Column Mapping (clean_and_prepare_data)"]
    B --> C["Display View (df_display, original text)"]
    B --> D["Model View (df_model, numeric pipeline)"]
    D --> E["Feature Engineering (errorBalanceOrig, errorBalanceDest)"]
    E --> F["Alphabetical Label Encoding (CASH_IN=0 to TRANSFER=4)"]
    F --> G["Git LFS Artifacts (Random Forest, Decision Tree, Scaler)"]
    G --> H["Risk Tiering (MINIMAL to CRITICAL)"]
    C --> I["Audit Table and CSV Export"]
    H --> I
```

## Core Modules

The Streamlit application (`app.py.py`) provides four modules via sidebar navigation:

1. **Dashboard & Model Performance**: Compares Decision Tree and Random Forest models using precomputed comparison artifacts (`model_comparison.pkl`, `model_info.pkl`, `random_forest_model_info.pkl`) and Plotly visualizations.
2. **Real-Time Transaction Analysis**: Screens individual transactions across `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, and `TRANSFER` with selectable model inference (Random Forest or Decision Tree) and Rupiah (`Rp`) currency formatting.
3. **Batch Processing & Reports**: Accepts CSV or Excel uploads, runs smart column mapping and numeric cleaning, scores transactions in bulk, displays summary metrics, and exports flagged fraud cases as CSV.
4. **Analytics & Insights**: Explores processed transaction distributions and risk breakdowns.

### Risk Scoring Thresholds

Implemented in `calculate_risk_score()` inside `app.py.py`:

| Probability Range | Tier | Recommended Action |
|---|---|---|
| `>= 0.90` | `CRITICAL` | Block transaction and investigate immediately |
| `0.70 - 0.89` | `HIGH` | Manual review required before processing |
| `0.50 - 0.69` | `MEDIUM` | Enhanced monitoring recommended |
| `0.30 - 0.49` | `LOW` | Standard processing with routine checks |
| `< 0.30` | `MINIMAL` | Proceed with standard workflow |

## Key Engineering Decisions

- **Display View vs. Model View isolation**: Uploaded files are kept intact in `st.session_state['df_display']` for audit readability and CSV exports, while `clean_and_prepare_data()` generates a separate numerical `st.session_state['df_model']` strictly for inference.
- **Train/inference encoding parity**: Earlier iterations used a custom transaction-type mapping that conflicted with scikit-learn's alphabetical `LabelEncoder`. The refactored pipeline enforces alphabetical parity (`CASH_IN=0`, `CASH_OUT=1`, `DEBIT=2`, `PAYMENT=3`, `TRANSFER=4`) with fallback handling.
- **Balance discrepancy feature engineering**: Computes `errorBalanceOrig` (`newbalanceOrig + amount - oldbalanceOrg`) and `errorBalanceDest` (`oldbalanceDest + amount - newbalanceDest`) before aligning inputs to the fixed feature order: `step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `newbalanceDest`, `oldbalanceDest`, `errorBalanceOrig`, `errorBalanceDest`.
- **Git LFS model storage**: All 9 serialized `.pkl` artifacts (Random Forest and Decision Tree models, scaler, encoders, feature column list, and model metadata) are tracked via Git LFS (`.gitattributes`: `*.pkl filter=lfs diff=lfs merge=lfs -text`).

## Tech Stack

| Layer | Tools |
|---|---|
| Interface & Visualization | `Streamlit`, `Plotly` |
| ML & Preprocessing | `scikit-learn==1.6.1`, `imbalanced-learn`, `joblib` |
| Data Handling | `pandas`, `NumPy`, `openpyxl` |
| Artifact Storage | `Git LFS` |

## Quick Start

```bash
# 1. Clone the repository and pull LFS model artifacts
git clone https://github.com/MahdiHbb1/fraud-app-project.git
cd fraud-app-project
git lfs pull

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit application
streamlit run app.py.py

# 4. Run preprocessing and risk-tier unit tests
pytest -v test_smart_mapping.py
```

> **Note on entrypoint**: `app.py.py` is kept as the active entrypoint referenced by Streamlit Community Cloud and `.devcontainer/devcontainer.json`, while legacy duplicate scripts and stale notes have been removed. `test_smart_mapping.py` loads `clean_and_prepare_data` and `calculate_risk_score` directly via Python's `ast` module so tests run cleanly without triggering Streamlit page setup.

## Repository Structure

```text
app.py.py                        # Active Streamlit application (4 modules)
requirements.txt                 # Python dependencies (pinned scikit-learn==1.6.1)
.gitattributes                   # Git LFS tracking rule for *.pkl artifacts
.github/workflows/ci.yml         # Syntax check, lint, and pytest workflow
test_smart_mapping.py            # Portable pytest suite for preprocessing & risk tiers
PRODUCTION_REFACTOR_SUMMARY.md   # Engineering notes on Display/Model View refactor
*.pkl (9 files, Git LFS)         # Trained models, scaler, encoders, and metadata
```
