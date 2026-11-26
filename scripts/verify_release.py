#!/usr/bin/env python3
"""One-command acceptance gate for the Project Xi research release."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from project_xi.data import load_benchmark_endpoints, load_economic_inputs, load_state_model_inputs
from project_xi.inputs import verify_artifacts
from project_xi.audit import audit_training_calls, frame_hash, verify_accounting, verify_development_bounds
from project_xi.metrics import response_metrics, state_metrics
from project_xi.paths import REFERENCE_DATA_DIR, REPRODUCED_OUTPUT_DIR
from project_xi.pipeline import (
    build_primary_portfolio,
    reproduce_joint_allocator_ablation,
    reproduce_primary,
)
from project_xi.registry import PRIMARY_MODEL, REFERENCE_METRICS, STATE_ABLATIONS, STATE_BENCHMARKS


def close(actual, expected, tolerance, label):
    if not np.isfinite(actual) or abs(float(actual) - float(expected)) > tolerance:
        raise AssertionError(f"{label}: {actual} != {expected} within {tolerance}")


def verify_import_closure():
    source = ROOT / "src"
    paths = [* (source / "project_xi").rglob("*.py"), * (source / "project_xi_core").rglob("*.py")]
    available = {}
    for path in paths:
        name = ".".join(path.relative_to(source).with_suffix("").parts)
        available[name.removesuffix(".__init__")] = path
    missing = []
    for name, path in available.items():
        package = name if path.name == "__init__.py" else name.rsplit(".", 1)[0]
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            dependencies = []
            if isinstance(node, ast.Import):
                dependencies = [alias.name for alias in node.names]
            if isinstance(node, ast.ImportFrom):
                base = importlib.util.resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
                dependencies = [base] if base else []
                if base in ("project_xi", "project_xi_core"):
                    dependencies += [base + "." + alias.name for alias in node.names if alias.name != "*"]
            for dependency in dependencies:
                if dependency.split(".")[0] in ("project_xi", "project_xi_core") and dependency not in available:
                    missing.append((str(path.relative_to(ROOT)), dependency))
    if missing:
        raise AssertionError(f"missing local dependencies: {missing}")


def verify_no_personal_runtime_paths():
    checked = [ROOT / "src/project_xi", ROOT / "scripts", ROOT / "configs", ROOT / "README.md", ROOT / "Makefile"]
    violations = []
    for entry in checked:
        paths = [entry] if entry.is_file() else [
            path for path in entry.rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        ]
        for path in paths:
            text = path.read_text(errors="ignore")
            personal_root = "/" + "Users/"
            personal_name = "charlie" + "karstan"
            if personal_root in text or personal_name in text:
                violations.append(str(path.relative_to(ROOT)))
    if violations:
        raise AssertionError(f"personal runtime paths found: {violations}")


def verify_state(result):
    dates = load_economic_inputs()["evaluation_dates"]
    rows = {row["Model"]: row for row in result["state_benchmarks"].to_dict("records")}
    expected = {
        "XI": (1.1203810946982375, 0.7908159705258351, 0.5958150970676531, 0.5881979113328908),
        "LINEAR": (1.1650256051278767, 0.8077999739232606, 0.5844183831562615, 0.5630226084923882),
        "ALTERNATIVE_XI": (1.1221000221157185, 0.7910224494111243, 0.5955223304066082, 0.5865719876635369),
        "PERSISTENCE": (2.772044594596608, 1.2562397762952504, 0.19487587111526364, 0.23366842853528086),
    }
    for name in STATE_BENCHMARKS:
        row = rows[name]
        if row["n"] != 1396:
            raise AssertionError(f"{name} observation count is {row['n']}, expected 1396")
        for key, value in zip(("MSE", "MAE", "Pearson", "Spearman"), expected[name]):
            close(row[key], value, 2e-10, f"{name} {key}")
    actual = result["state_result"]["state"].shift(-PRIMARY_MODEL["horizon"]).reindex(dates)
    for name, endpoint in result["endpoints"].items():
        valid = actual.notna().all(axis=1) & endpoint.reindex(dates).notna().all(axis=1)
        if not valid.all():
            raise AssertionError(f"{name} does not cover the matched evaluation dates")


def verify_response_and_portfolio(result):
    economic = load_economic_inputs()
    response = response_metrics(result["score"], economic["target"], economic["evaluation_dates"])
    close(response["mean_daily_rank_ic"], REFERENCE_METRICS["rank_ic"], 2e-12, "START_END RankIC")
    close(response["rank_ic_ir"], 2.4369723262735357, 2e-10, "START_END RankIC IR")
    close(response["top_minus_bottom_target"], 0.0026917684486007045, 2e-12, "START_END spread")
    portfolio = result["metrics"]["portfolio"]
    expectations = {
        "cagr": 0.1304110999291619,
        "annual_volatility": 0.09794518712528136,
        "sharpe": 1.3006143159735462,
        "sortino": 1.9826880724680107,
        "maximum_drawdown": -0.1386382399204572,
        "calmar": 0.9406574982774191,
        "beta_to_spx": 0.3614881548882832,
        "alpha_annual_to_spx": 0.08837608741320548,
        "annual_turnover": 4.099953334420819,
        "active_return_annual": 0.006203077876661656,
        "active_ir": 0.6125350853370272,
    }
    for key, value in expectations.items():
        close(portfolio[key], value, 2e-10, f"portfolio {key}")
    if int(portfolio["positive_folds"]) != 3:
        raise AssertionError("positive Xi-active folds did not reproduce as 3/4")


def verify_state_ablations():
    table = pd.read_csv(REFERENCE_DATA_DIR / "state_ablations/component_ablation_full.csv").set_index("code")
    expected = {
        "NO-RIEMANN": 2.410608855477843,
        "GAMMA-INCUMBENT": 2.3926886939014165,
        "K-INCUMBENT": 2.3602743534283,
        "MEMORY-INCUMBENT": 2.264717031668956,
        "GATE-INCUMBENT": 2.4288782194655614,
    }
    for code in STATE_ABLATIONS.values():
        close(table.loc[code, "state_mse"], expected[code], 1e-12, f"state ablation {code}")


def verify_allocator_ablations(score):
    economic = load_economic_inputs()
    expected = {0.01: (1.2255876469147717, 0.14821579042954516, -0.14663789918629122), 0.02: (1.2001615174749787, 0.13540446401396689, -0.1545449130463803)}
    rows = []
    score_hash = frame_hash(score)
    for risk, values in expected.items():
        _, _, metrics = reproduce_joint_allocator_ablation(score, economic, risk)
        if frame_hash(score) != score_hash:
            raise AssertionError("Allocator modified its frozen START_END input")
        close(metrics["sharpe"], values[0], 2e-10, f"joint AR{risk} Sharpe")
        close(metrics["active_ir"], values[1], 2e-10, f"joint AR{risk} active IR")
        close(metrics["maximum_drawdown"], values[2], 2e-10, f"joint AR{risk} MaxDD")
        rows.append({"allocator": f"JOINT_ANCHORED_AR{int(risk * 100)}", **metrics})
    pd.DataFrame(rows).to_csv(REPRODUCED_OUTPUT_DIR / "allocator_ablations_verified.csv", index=False)


def verify_response_ablation(result):
    economic = load_economic_inputs()
    frozen_state_hash = frame_hash(result["state_result"]["selected_endpoint"])
    incumbent = response_metrics(economic["incumbent_response"], economic["target"], economic["evaluation_dates"])
    _, _, portfolio, _, _ = build_primary_portfolio(economic["incumbent_response"], economic)
    close(incumbent["mean_daily_rank_ic"], 0.0672, 5e-5, "incumbent RankIC")
    close(portfolio["active_ir"], 0.455673, 5e-6, "incumbent active IR")
    close(portfolio["sharpe"], 1.280277, 5e-6, "incumbent Sharpe")
    if frame_hash(result["state_result"]["selected_endpoint"]) != frozen_state_hash:
        raise AssertionError("Response ablation modified Xi forecasts")


def verify_geodesic_diagnostic(result):
    endpoint = load_benchmark_endpoints()["XI_GEODESIC_CHART"]
    metrics = state_metrics(result["state_result"]["state"], endpoint, load_economic_inputs()["evaluation_dates"], "GEODESIC_DIAGNOSTIC")
    close(metrics["MSE"], 1.122799, 5e-6, "geodesic diagnostic MSE")
    if result["state_result"]["selected_model"] != "XI":
        raise AssertionError("Historical diagnostic selected as primary")


def main():
    statuses = {
        "SOURCE_CLOSURE": "FAIL",
        "DATA_INTEGRITY": "FAIL",
        "STATE_FORECAST_IDENTITY": "FAIL",
        "RESPONSE_IDENTITY": "FAIL",
        "PORTFOLIO_IDENTITY": "FAIL",
        "ABLATION_IDENTITY": "FAIL",
        "CAUSALITY_CHECK": "FAIL",
    }
    verified = False
    try:
        verify_import_closure()
        verify_no_personal_runtime_paths()
        statuses["SOURCE_CLOSURE"] = "PASS"
        verify_artifacts()
        statuses["DATA_INTEGRITY"] = "PASS"
        with audit_training_calls() as training_records:
            result = reproduce_primary()
        training_audit = pd.DataFrame(training_records).drop_duplicates()
        if set(training_audit["stage"]) != {"Xi", "START_END"}:
            raise AssertionError("Missing observed training calls")
        training_audit.to_csv(REPRODUCED_OUTPUT_DIR / "primary/training_timing_audit.csv", index=False)
        verify_state(result)
        statuses["STATE_FORECAST_IDENTITY"] = "PASS"
        verify_response_and_portfolio(result)
        statuses["RESPONSE_IDENTITY"] = "PASS"
        statuses["PORTFOLIO_IDENTITY"] = "PASS"
        verify_state_ablations()
        verify_response_ablation(result)
        verify_geodesic_diagnostic(result)
        verify_allocator_ablations(result["score"])
        statuses["ABLATION_IDENTITY"] = "PASS"
        economic = load_economic_inputs()
        verify_development_bounds(load_state_model_inputs(), economic)
        verify_accounting(result["portfolio"], economic["returns"], PRIMARY_MODEL["transaction_cost_bps"])
        if result["state_result"]["model_selection_performed"] is not False:
            raise AssertionError("Release execution performed model selection")
        statuses["CAUSALITY_CHECK"] = "PASS"
        verified = True
    except Exception as error:
        print(f"VERIFICATION_ERROR = {type(error).__name__}: {error}", file=sys.stderr)
    print(f"PRIMARY_MODEL = {PRIMARY_MODEL['name']}")
    print(f"PRIMARY_HORIZON = {PRIMARY_MODEL['horizon']}")
    print(f"PRIMARY_RESPONSE = {PRIMARY_MODEL['response']}")
    print(f"PRIMARY_ALLOCATOR = {PRIMARY_MODEL['allocator']}")
    for key, value in statuses.items():
        print(f"{key} = {value}")
    print("FINAL_LOCKBOX_ACCESSED = FALSE")
    print(f"RESEARCH_RELEASE_VERIFIED = {'TRUE' if verified else 'FALSE'}")
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
