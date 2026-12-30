"""Portable pytest suite for FraudLens preprocessing and risk scoring.

Loads only ``clean_and_prepare_data`` and ``calculate_risk_score`` from
``app.py.py`` via Python's ``ast`` module so top-level Streamlit page setup
is not triggered during unit tests.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Tuple

import pandas as pd
import pytest

APP_PATH = Path(__file__).resolve().parent / "app.py.py"
TARGET_FUNCTIONS = {"clean_and_prepare_data", "calculate_risk_score"}


def _load_target_functions() -> dict[str, object]:
    source = APP_PATH.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(APP_PATH))
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in TARGET_FUNCTIONS
    ]
    found = {node.name for node in selected}
    missing = TARGET_FUNCTIONS - found
    if missing:
        raise RuntimeError(f"Missing expected functions in {APP_PATH}: {sorted(missing)}")

    module = ast.Module(body=selected, type_ignores=[])
    namespace: dict[str, object] = {"pd": pd, "Tuple": Tuple}
    exec(compile(module, str(APP_PATH), "exec"), namespace)
    return namespace


_FUNCS = _load_target_functions()
clean_and_prepare_data = _FUNCS["clean_and_prepare_data"]
calculate_risk_score = _FUNCS["calculate_risk_score"]


def test_standard_headers_and_display_view_isolation() -> None:
    df_display = pd.DataFrame(
        {
            "step": [1, 2, 3],
            "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
            "amount": [9839.64, 181.00, 181.00],
            "nameOrig": ["C123", "C456", "C789"],
            "oldbalanceOrg": [170136.00, 181.00, 181.00],
            "newbalanceOrig": [160296.36, 0.00, 0.00],
            "nameDest": ["M111", "C222", "C333"],
            "oldbalanceDest": [0.00, 0.00, 0.00],
            "newbalanceDest": [0.00, 181.00, 0.00],
            "isFraud": [0, 1, 1],
        }
    )
    original_types = df_display["type"].tolist()

    df_model = clean_and_prepare_data(df_display)

    assert df_display["type"].tolist() == original_types
    assert df_model["type"].tolist() == [3, 4, 1]
    assert "errorBalanceOrig" in df_model.columns
    assert "errorBalanceDest" in df_model.columns


def test_custom_excel_and_indonesian_headers() -> None:
    df_custom = pd.DataFrame(
        {
            "Step": [1, 2],
            "Transaction Type": ["CASH_IN", "DEBIT"],
            "Nominal": [500.0, 250.0],
            "Pengirim": ["C1", "C2"],
            "SaldoAwal": [1000.0, 600.0],
            "SaldoAkhir": [500.0, 350.0],
            "Penerima": ["M1", "M2"],
            "OldBal Dest": [100.0, 200.0],
            "NewBal Dest": [600.0, 450.0],
            "fraud": [0, 0],
        }
    )

    df_model = clean_and_prepare_data(df_custom)

    expected = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "newbalanceOrig",
        "nameDest",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
    ]
    for col in expected:
        assert col in df_model.columns
    assert df_model["type"].tolist() == [0, 2]
    assert df_model["amount"].tolist() == [500.0, 250.0]


def test_dirty_numeric_strings_coerced_to_zero() -> None:
    df_dirty = pd.DataFrame(
        {
            "step": ["1", "invalid"],
            "type": ["PAYMENT", "TRANSFER"],
            "amount": ["1000.5", "N/A"],
            "oldbalanceOrg": ["2000", "corrupt"],
            "newbalanceOrig": ["999.5", None],
            "oldbalanceDest": ["0", "bad"],
            "newbalanceDest": ["1000.5", ""],
        }
    )

    df_model = clean_and_prepare_data(df_dirty)

    assert df_model["step"].tolist() == [1.0, 0.0]
    assert df_model["amount"].tolist() == [1000.5, 0.0]
    assert df_model["oldbalanceOrg"].tolist() == [2000.0, 0.0]
    assert df_model["newbalanceOrig"].tolist() == [999.5, 0.0]
    assert df_model["oldbalanceDest"].tolist() == [0.0, 0.0]
    assert df_model["newbalanceDest"].tolist() == [1000.5, 0.0]


def test_alphabetical_label_encoding_and_unknown_fallback() -> None:
    df = pd.DataFrame(
        {
            "type": ["  cash_in ", "Cash_Out", "debit", "PAYMENT", "transfer", "UNKNOWN_OP"]
        }
    )

    df_model = clean_and_prepare_data(df)

    assert df_model["type"].tolist() == [0, 1, 2, 3, 4, 3]


def test_error_balance_calculation_and_missing_column_fallback() -> None:
    df = pd.DataFrame(
        {
            "amount": [100.0, 200.0],
            "oldbalanceOrg": [500.0, 200.0],
            "newbalanceOrig": [400.0, 50.0],
            "oldbalanceDest": [10.0, 100.0],
            "newbalanceDest": [110.0, 250.0],
        }
    )

    df_model = clean_and_prepare_data(df)
    assert df_model["errorBalanceOrig"].tolist() == pytest.approx([0.0, 50.0])
    assert df_model["errorBalanceDest"].tolist() == pytest.approx([0.0, 50.0])

    df_minimal = pd.DataFrame({"type": ["PAYMENT"], "amount": [10.0]})
    df_minimal_model = clean_and_prepare_data(df_minimal)
    assert df_minimal_model["errorBalanceOrig"].tolist() == [0]
    assert df_minimal_model["errorBalanceDest"].tolist() == [0]


@pytest.mark.parametrize(
    ("probability", "expected_tier"),
    [
        (0.95, "CRITICAL"),
        (0.90, "CRITICAL"),
        (0.75, "HIGH"),
        (0.70, "HIGH"),
        (0.55, "MEDIUM"),
        (0.50, "MEDIUM"),
        (0.35, "LOW"),
        (0.30, "LOW"),
        (0.10, "MINIMAL"),
    ],
)
def test_calculate_risk_score_boundaries(probability: float, expected_tier: str) -> None:
    tier, color, recommendation = calculate_risk_score(probability)
    assert tier == expected_tier
    assert color.startswith("#")
    assert len(recommendation) > 0
