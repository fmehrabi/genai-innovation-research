#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 3F — Fresh External Vensim Validation
Code version: 3F.2.0-REBUILD

This script validates the four fresh Vensim exports against the frozen
Phase-3E design and the pre-simulation Linear/Tree predictions.

NO model retraining, retuning, rule editing, or sample replacement occurs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
)

CODE_VERSION = "3F.2.0-REBUILD"

PARAMETERS = [
    "Substitution Erosion Rate",
    "Capability Recovery Time",
    "Knowledge Lifetime",
    "Shortcut Evaluation Effort",
    "Innovation Maintenance Load",
    "Knowledge Capacity Gain",
]

STOCKS = [
    "Unresolved Candidate Pool",
    "Human Cognitive Evaluation Capability",
    "Validated Organizational Knowledge Base",
    "Active Innovation Portfolio",
]

RAW_FILES = {
    "Base": "FreshValidation_Base.tab",
    "Adaptive": "FreshValidation_Adaptive.tab",
    "Protected": "FreshValidation_Protected.tab",
    "Additional": "FreshValidation_Additional.tab",
}

POLICY_MAP = {
    "Adaptive": "Policy_Adaptive_Admission_Control",
    "Protected": "Policy_Protected_Evaluation",
    "Additional": "Policy_Additional_Training_Time",
}

TARGETS = [
    "Target | UCP Time Average Improvement",
    "Target | HCEC Month 60 Improvement",
    "Target | VOKB Month 60 Improvement",
    "Target | AIP Month 60 Improvement",
]

TARGET_TO_BASE_METRIC = {
    "Target | UCP Time Average Improvement": "UCP Time Average",
    "Target | HCEC Month 60 Improvement": "HCEC Month 60",
    "Target | VOKB Month 60 Improvement": "VOKB Month 60",
    "Target | AIP Month 60 Improvement": "AIP Month 60",
}

INITIALS = {
    "Unresolved Candidate Pool": 2.5,
    "Human Cognitive Evaluation Capability": 87.26,
    "Validated Organizational Knowledge Base": 3.535,
    "Active Innovation Portfolio": 59.75,
}

EXPECTED_ROWS = 512
EXPECTED_TIME_POINTS = 1921
EXPECTED_COLUMNS = 1 + 6 + 4 * EXPECTED_TIME_POINTS  # 7691
START_MONTH = 0.0
END_MONTH = 60.0
TIME = np.linspace(START_MONTH, END_MONTH, EXPECTED_TIME_POINTS)

PARAM_ATOL = 1e-6
PARAM_RTOL = 1e-9
STATE_ATOL = 1e-6
BOUND_ATOL = 1e-8
EFFECT_ATOL = 1e-6
EFFECT_RTOL = 1e-9

EXPECTED_FROZEN_HASHES = {
    "Fresh_Validation_Samples.tab":
        "b3a569a6f9df91ef262bffd4ed6586bbc02efdaf9f97f8f7fd75d33eee686802",
    "Fresh_Validation_Predictions_Before_Simulation.csv":
        "9dfd6cca0b07a480c62480d2c32412c5a37f0d60bc200031f7ed61960cf9b9ba",
    "Validation_Freeze_Manifest.json":
        "1fb6c1e2030cf9e017a73ff64cc261d87a89ec35457e2d5a8bee7673f79651ef",
    "Tree_Conditional_Rules.csv":
        "83de0826b7036cc5d28bfaa9b5bae596b77c69aa7600685a154d91a506730a29",
    "Model_Performance_Comparison.csv":
        "5ac82e6b04e75ba18a7a8a67bc9fb34052c1fcf6779270e58c282f867f770aa6",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dump_json(obj, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def expected_stock_columns(stock: str) -> list[str]:
    return [f"T{i} {stock}" for i in range(1, EXPECTED_TIME_POINTS + 1)]


def classify(improvement: np.ndarray, base_metric: np.ndarray) -> np.ndarray:
    tol = EFFECT_ATOL + EFFECT_RTOL * np.abs(base_metric)
    return np.where(
        improvement > tol,
        "Improved",
        np.where(improvement < -tol, "Declined", "Negligible"),
    )


def main() -> None:
    here = Path(__file__).resolve().parent
    root = here.parent

    stage3e = root / "06_External_Validation_Design" / "Stage_3E_Results"
    stage3d = root / "05_Interpretation" / "Stage_3D_Results"
    out = here / "Stage_3F_Results"
    out.mkdir(parents=True, exist_ok=True)

    frozen_paths = {
        "Fresh_Validation_Samples.tab":
            stage3e / "Fresh_Validation_Samples.tab",
        "Fresh_Validation_Predictions_Before_Simulation.csv":
            stage3e / "Fresh_Validation_Predictions_Before_Simulation.csv",
        "Validation_Freeze_Manifest.json":
            stage3e / "Validation_Freeze_Manifest.json",
        "Tree_Conditional_Rules.csv":
            stage3d / "Tree_Conditional_Rules.csv",
        "Model_Performance_Comparison.csv":
            stage3d / "Model_Performance_Comparison.csv",
    }

    raw_paths = {k: here / v for k, v in RAW_FILES.items()}

    qc = {
        "phase": "Phase 3F — Fresh external Vensim validation",
        "code_version": CODE_VERSION,
        "overall_status": "IN_PROGRESS",
        "fatal_error": None,
        "method": {
            "new_vensim_parameter_vectors": 512,
            "new_vensim_statuses": 4,
            "total_new_vensim_runs": 2048,
            "target_convention": {
                "UCP Time Average Improvement": "Base - Policy",
                "HCEC Month 60 Improvement": "Policy - Base",
                "VOKB Month 60 Improvement": "Policy - Base",
                "AIP Month 60 Improvement": "Policy - Base",
            },
            "ucp_time_average_method":
                "np.trapezoid(path, x=0..60 months) / 60, identical to frozen Phase-2 method",
            "models_retrained_or_retuned": False,
            "rules_modified": False,
            "validation_sample_replaced": False,
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "frozen_inputs": {},
        "raw_exports": {},
        "checks": {},
    }

    try:
        # ------------------------------------------------------------
        # 1) Verify frozen artifacts
        # ------------------------------------------------------------
        for name, path in frozen_paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing frozen artifact: {path}")
            h = sha256_file(path)
            expected = EXPECTED_FROZEN_HASHES[name]
            qc["frozen_inputs"][name] = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": h,
                "expected_sha256": expected,
                "hash_match": h == expected,
            }
            if h != expected:
                raise RuntimeError(f"Frozen artifact hash mismatch: {name}")

        freeze_manifest = json.loads(
            frozen_paths["Validation_Freeze_Manifest.json"].read_text(encoding="utf-8")
        )
        if freeze_manifest.get("fresh_validation_seed") != 20261001:
            raise RuntimeError("Unexpected fresh validation seed in freeze manifest.")
        if freeze_manifest.get("validation_parameter_vectors") != 512:
            raise RuntimeError("Freeze manifest validation-vector count is not 512.")
        if freeze_manifest.get("planned_total_new_vensim_runs") != 2048:
            raise RuntimeError("Freeze manifest planned run count is not 2048.")

        sample = pd.read_csv(
            frozen_paths["Fresh_Validation_Samples.tab"], sep="\t"
        )
        if sample.shape != (512, 6):
            raise RuntimeError(f"Frozen sample shape mismatch: {sample.shape}")
        if list(sample.columns) != PARAMETERS:
            raise RuntimeError("Frozen sample parameter order mismatch.")

        predictions = pd.read_csv(
            frozen_paths["Fresh_Validation_Predictions_Before_Simulation.csv"]
        )
        if predictions.shape[0] != 6144:
            raise RuntimeError(
                f"Frozen prediction row count != 6144: {len(predictions)}"
            )
        if predictions.duplicated(
            ["Validation Run", "Policy", "Target"]
        ).any():
            raise RuntimeError("Duplicate keys in frozen predictions.")

        rules = pd.read_csv(frozen_paths["Tree_Conditional_Rules.csv"])
        if len(rules) != 90 or rules["Rule ID"].duplicated().any():
            raise RuntimeError("Frozen rule table is not exactly 90 unique rules.")

        internal_perf = pd.read_csv(
            frozen_paths["Model_Performance_Comparison.csv"]
        )
        if len(internal_perf) != 12:
            raise RuntimeError("Internal model comparison table is not 12 problems.")

        # Verify predictions carry the exact full-precision 3E parameters.
        pred_param_check = predictions[
            ["Validation Run", *PARAMETERS]
        ].drop_duplicates().sort_values("Validation Run")
        if len(pred_param_check) != 512:
            raise RuntimeError("Prediction file does not contain 512 unique validation runs.")
        max_pred_sample_diff = 0.0
        for p in PARAMETERS:
            d = np.max(
                np.abs(
                    pred_param_check[p].to_numpy(float)
                    - sample[p].to_numpy(float)
                )
            )
            max_pred_sample_diff = max(max_pred_sample_diff, float(d))
        if max_pred_sample_diff > 1e-15:
            raise RuntimeError("Prediction parameters differ from frozen sample.")

        qc["checks"]["freeze_integrity"] = {
            "all_frozen_hashes_match": True,
            "prediction_parameter_max_abs_difference_vs_sample":
                max_pred_sample_diff,
            "frozen_prediction_rows": 6144,
            "frozen_rule_rows": 90,
            "passed": True,
        }

        # ------------------------------------------------------------
        # 2) Read and QC four raw Vensim exports
        # ------------------------------------------------------------
        header_ref = None
        raw_params = {}
        status_metrics = {}

        for status, path in raw_paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing Vensim export: {path}")

            df = pd.read_csv(path, sep="\t")
            if df.shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
                raise RuntimeError(
                    f"{status}: expected {(EXPECTED_ROWS, EXPECTED_COLUMNS)}, "
                    f"found {df.shape}"
                )

            cols = list(df.columns)
            if header_ref is None:
                header_ref = cols
            elif cols != header_ref:
                raise RuntimeError(f"{status}: header differs from Base export.")

            if df["Simulation"].astype(int).tolist() != list(range(1, 513)):
                raise RuntimeError(f"{status}: Simulation sequence is not exact 1..512.")

            for stock in STOCKS:
                expected_cols = expected_stock_columns(stock)
                missing = [c for c in expected_cols if c not in df.columns]
                if missing:
                    raise RuntimeError(
                        f"{status}: missing {len(missing)} time columns for {stock}."
                    )

            parameter_qc = {}
            for p in PARAMETERS:
                raw = df[p].to_numpy(float)
                frozen = sample[p].to_numpy(float)
                diff = np.abs(raw - frozen)
                bad = ~np.isclose(
                    raw, frozen, atol=PARAM_ATOL, rtol=PARAM_RTOL, equal_nan=False
                )
                parameter_qc[p] = {
                    "max_abs_difference_vs_frozen_sample": float(np.max(diff)),
                    "count_bad": int(np.sum(bad)),
                }
                if np.any(bad):
                    raise RuntimeError(f"{status}: parameter mismatch for {p}.")

            raw_params[status] = df[PARAMETERS].copy()

            arrays = {}
            stock_qc = {}
            for stock in STOCKS:
                arr = df[expected_stock_columns(stock)].to_numpy(float)
                arrays[stock] = arr

                if np.isnan(arr).any() or np.isinf(arr).any():
                    raise RuntimeError(f"{status}: NaN/Inf in {stock}.")
                if np.any(arr < -BOUND_ATOL):
                    raise RuntimeError(f"{status}: negative value in {stock}.")
                if stock == "Human Cognitive Evaluation Capability":
                    if np.any(arr > 100 + BOUND_ATOL):
                        raise RuntimeError(
                            f"{status}: Human Cognitive Evaluation Capability > 100."
                        )

                init_diff = np.abs(arr[:, 0] - INITIALS[stock])
                if np.max(init_diff) > STATE_ATOL:
                    raise RuntimeError(
                        f"{status}: initial condition mismatch for {stock}."
                    )

                stock_qc[stock] = {
                    "nan_count": int(np.isnan(arr).sum()),
                    "inf_count": int(np.isinf(arr).sum()),
                    "minimum": float(np.min(arr)),
                    "maximum": float(np.max(arr)),
                    "initial_max_abs_difference":
                        float(np.max(init_diff)),
                    "below_zero_beyond_tolerance_count":
                        int(np.sum(arr < -BOUND_ATOL)),
                }
                if stock == "Human Cognitive Evaluation Capability":
                    stock_qc[stock]["above_100_beyond_tolerance_count"] = int(
                        np.sum(arr > 100 + BOUND_ATOL)
                    )

            metrics = pd.DataFrame({
                "Validation Run": df["Simulation"].astype(int),
                "Status": status,
                "UCP Time Average":
                    np.trapezoid(
                        arrays["Unresolved Candidate Pool"],
                        x=TIME,
                        axis=1
                    ) / (END_MONTH - START_MONTH),
                "HCEC Month 60":
                    arrays["Human Cognitive Evaluation Capability"][:, -1],
                "VOKB Month 60":
                    arrays["Validated Organizational Knowledge Base"][:, -1],
                "AIP Month 60":
                    arrays["Active Innovation Portfolio"][:, -1],
            })
            for p in PARAMETERS:
                metrics[p] = df[p].to_numpy(float)

            status_metrics[status] = metrics

            qc["raw_exports"][status] = {
                "file": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "simulation_sequence_exact_1_to_512": True,
                "parameter_checks": parameter_qc,
                "stock_checks": stock_qc,
                "time_grid_structure": {
                    "time_columns_per_stock": 1921,
                    "T1_month": 0.0,
                    "T1921_month": 60.0,
                    "save_interval_month": 0.03125,
                },
                "passed": True,
            }

        # Exact pairing across all four exports after Vensim rounding.
        ref = raw_params["Base"].to_numpy(float)
        cross = {}
        for status in ["Adaptive", "Protected", "Additional"]:
            d = np.abs(raw_params[status].to_numpy(float) - ref)
            cross[status] = float(np.max(d))
            if np.max(d) != 0.0:
                raise RuntimeError(
                    f"{status}: parameter vectors differ from Base export."
                )

        qc["checks"]["cross_status_pairing"] = {
            "same_512_parameter_vectors_across_all_four_statuses": True,
            "maximum_absolute_differences_vs_base": cross,
            "passed": True,
        }

        # ------------------------------------------------------------
        # 3) External actual outcomes and paired policy targets
        # ------------------------------------------------------------
        all_metrics = pd.concat(
            [status_metrics[s] for s in RAW_FILES], ignore_index=True
        )
        all_metrics.to_csv(
            out / "External_Outcome_Metrics.csv",
            index=False,
            float_format="%.17g",
        )

        base = status_metrics["Base"].sort_values(
            "Validation Run"
        ).reset_index(drop=True)

        paired_rows = []
        actual_rows = []

        for status, policy in POLICY_MAP.items():
            pm = status_metrics[status].sort_values(
                "Validation Run"
            ).reset_index(drop=True)

            ucp = (
                base["UCP Time Average"].to_numpy(float)
                - pm["UCP Time Average"].to_numpy(float)
            )
            hcec = (
                pm["HCEC Month 60"].to_numpy(float)
                - base["HCEC Month 60"].to_numpy(float)
            )
            vokb = (
                pm["VOKB Month 60"].to_numpy(float)
                - base["VOKB Month 60"].to_numpy(float)
            )
            aip = (
                pm["AIP Month 60"].to_numpy(float)
                - base["AIP Month 60"].to_numpy(float)
            )

            target_arrays = {
                TARGETS[0]: ucp,
                TARGETS[1]: hcec,
                TARGETS[2]: vokb,
                TARGETS[3]: aip,
            }

            block = pd.DataFrame({
                "Validation Run": base["Validation Run"],
                "Policy": policy,
                TARGETS[0]: ucp,
                TARGETS[1]: hcec,
                TARGETS[2]: vokb,
                TARGETS[3]: aip,
            })
            for p in PARAMETERS:
                block[p] = sample[p].to_numpy(float)
            paired_rows.append(block)

            for target, arr in target_arrays.items():
                for i, val in enumerate(arr, start=1):
                    actual_rows.append({
                        "Validation Run": i,
                        "Policy": policy,
                        "Target": target,
                        "Actual External Improvement": float(val),
                    })

        paired = pd.concat(paired_rows, ignore_index=True)
        paired.to_csv(
            out / "External_Paired_Targets.csv",
            index=False,
            float_format="%.17g",
        )

        actual_long = pd.DataFrame(actual_rows)
        merged = predictions.merge(
            actual_long,
            on=["Validation Run", "Policy", "Target"],
            how="inner",
            validate="one_to_one",
        )
        if len(merged) != 6144:
            raise RuntimeError(
                f"Frozen-prediction merge produced {len(merged)} rows, expected 6144."
            )

        # Add base metric and numerical classifications.
        base_lookup = {}
        for target, metric in TARGET_TO_BASE_METRIC.items():
            for i, val in enumerate(base[metric].to_numpy(float), start=1):
                base_lookup[(i, target)] = float(val)

        merged["Base Metric Value"] = [
            base_lookup[(int(run), target)]
            for run, target in zip(merged["Validation Run"], merged["Target"])
        ]
        merged["Actual Classification"] = classify(
            merged["Actual External Improvement"].to_numpy(float),
            merged["Base Metric Value"].to_numpy(float),
        )
        merged["Tree Predicted Classification"] = classify(
            merged["Tree Prediction Before Simulation"].to_numpy(float),
            merged["Base Metric Value"].to_numpy(float),
        )
        merged.to_csv(
            out / "External_Predictions_vs_Actual.csv",
            index=False,
            float_format="%.17g",
        )

        # ------------------------------------------------------------
        # 4) External predictive performance
        # ------------------------------------------------------------
        perf_rows = []
        for (policy, target), g in merged.groupby(
            ["Policy", "Target"], sort=False
        ):
            y = g["Actual External Improvement"].to_numpy(float)

            for pred_col, model in [
                ("Linear Prediction Before Simulation", "Linear Regression"),
                ("Tree Prediction Before Simulation", "Regression Tree"),
            ]:
                yp = g[pred_col].to_numpy(float)
                perf_rows.append({
                    "Policy": policy,
                    "Target": target,
                    "Model": model,
                    "External N": int(len(g)),
                    "MAE": float(mean_absolute_error(y, yp)),
                    "RMSE": float(mean_squared_error(y, yp) ** 0.5),
                    "R2": float(r2_score(y, yp)),
                    "Median Absolute Error":
                        float(median_absolute_error(y, yp)),
                    "Mean Prediction Minus Actual":
                        float(np.mean(yp - y)),
                    "Actual Mean": float(np.mean(y)),
                    "Actual Median": float(np.median(y)),
                    "Prediction Mean": float(np.mean(yp)),
                })

        perf = pd.DataFrame(perf_rows)
        perf.to_csv(
            out / "External_Model_Performance.csv",
            index=False,
            float_format="%.17g",
        )

        # 12-problem side-by-side comparison, plus frozen internal metrics.
        ext = perf.pivot(
            index=["Policy", "Target"],
            columns="Model",
            values=["MAE", "RMSE", "R2", "Median Absolute Error"],
        ).reset_index()
        ext.columns = [
            " ".join([str(x) for x in tup if x]) if isinstance(tup, tuple) else tup
            for tup in ext.columns
        ]

        problem_comp = internal_perf.merge(
            ext, on=["Policy", "Target"], how="inner", validate="one_to_one"
        )
        problem_comp["Lower External MAE Model"] = np.where(
            problem_comp["MAE Linear Regression"]
            < problem_comp["MAE Regression Tree"],
            "Linear Regression",
            "Regression Tree",
        )
        problem_comp["Internal/External Lower-MAE Family Same"] = (
            problem_comp["Lower Internal-Test MAE Model"]
            == problem_comp["Lower External MAE Model"]
        )
        problem_comp["External Linear MAE / Internal Linear MAE"] = (
            problem_comp["MAE Linear Regression"] / problem_comp["Linear MAE"]
        )
        problem_comp["External Tree MAE / Internal Tree MAE"] = (
            problem_comp["MAE Regression Tree"] / problem_comp["Tree MAE"]
        )
        problem_comp.to_csv(
            out / "External_Problem_Comparison.csv",
            index=False,
            float_format="%.17g",
        )

        # ------------------------------------------------------------
        # 5) Validate all 90 frozen tree rules
        # ------------------------------------------------------------
        rule_rows = []
        for rule_id, g in merged.groupby("Tree Rule ID", sort=False):
            rr = rules[rules["Rule ID"] == rule_id]
            if len(rr) != 1:
                raise RuntimeError(f"Rule ID lookup failed: {rule_id}")
            rr = rr.iloc[0]

            pred_values = g["Tree Prediction Before Simulation"].to_numpy(float)
            if np.ptp(pred_values) != 0.0:
                raise RuntimeError(f"Tree prediction not constant within leaf: {rule_id}")

            pred_class_values = g["Tree Predicted Classification"].unique()
            if len(pred_class_values) != 1:
                raise RuntimeError(
                    f"Predicted classification not constant within rule: {rule_id}"
                )
            pred_class = pred_class_values[0]

            y = g["Actual External Improvement"].to_numpy(float)
            actual_cls = g["Actual Classification"].to_numpy()

            mean = float(np.mean(y))
            # Numerical rule-mean direction; 1e-6 is far below substantive effects.
            if mean > EFFECT_ATOL:
                mean_class = "Improved"
            elif mean < -EFFECT_ATOL:
                mean_class = "Declined"
            else:
                mean_class = "Negligible"

            rule_rows.append({
                "Rule ID": rule_id,
                "Policy": g["Policy"].iloc[0],
                "Target": g["Target"].iloc[0],
                "Leaf Node ID": int(g["Tree Leaf Node ID"].iloc[0]),
                "Rule Readable": g["Tree Rule Readable"].iloc[0],
                "Leaf Prediction Frozen Before Simulation":
                    float(pred_values[0]),
                "External N": int(len(g)),
                "External Coverage Percent": 100.0 * len(g) / 512.0,
                "External Actual Mean Improvement": mean,
                "External Actual Median Improvement": float(np.median(y)),
                "External Actual P25 Improvement":
                    float(np.percentile(y, 25)),
                "External Actual P75 Improvement":
                    float(np.percentile(y, 75)),
                "External Improved Share Percent":
                    100.0 * float(np.mean(actual_cls == "Improved")),
                "External Negligible Share Percent":
                    100.0 * float(np.mean(actual_cls == "Negligible")),
                "External Declined Share Percent":
                    100.0 * float(np.mean(actual_cls == "Declined")),
                "Frozen Predicted Direction": pred_class,
                "External Mean Direction": mean_class,
                "Mean Direction Replicated": bool(pred_class == mean_class),
                "Run-Level Direction Concordance Percent":
                    100.0 * float(np.mean(actual_cls == pred_class)),
                "External MAE vs Frozen Leaf Prediction":
                    float(np.mean(np.abs(y - pred_values[0]))),
                "Development N": int(rr["Development N"]),
                "Internal Test N": int(rr["Internal Test N"]),
            })

        rule_validation = pd.DataFrame(rule_rows)
        if len(rule_validation) != 90:
            raise RuntimeError(
                f"Expected 90 externally evaluated rules, found {len(rule_validation)}."
            )
        rule_validation.to_csv(
            out / "External_Rule_Validation.csv",
            index=False,
            float_format="%.17g",
        )

        # ------------------------------------------------------------
        # 6) External outcome behavior summary
        # ------------------------------------------------------------
        outcome_rows = []
        for (policy, target), g in merged.groupby(
            ["Policy", "Target"], sort=False
        ):
            # duplicate target rows exist once per run only here.
            y = g["Actual External Improvement"].to_numpy(float)
            cls = g["Actual Classification"].to_numpy()
            outcome_rows.append({
                "Policy": policy,
                "Target": target,
                "External N": int(len(g)),
                "Median Improvement": float(np.median(y)),
                "P05 Improvement": float(np.percentile(y, 5)),
                "P95 Improvement": float(np.percentile(y, 95)),
                "Improved Share Percent":
                    100.0 * float(np.mean(cls == "Improved")),
                "Negligible Share Percent":
                    100.0 * float(np.mean(cls == "Negligible")),
                "Declined Share Percent":
                    100.0 * float(np.mean(cls == "Declined")),
            })
        outcome_summary = pd.DataFrame(outcome_rows)
        outcome_summary.to_csv(
            out / "External_Outcome_Summary.csv",
            index=False,
            float_format="%.17g",
        )

        # ------------------------------------------------------------
        # 7) Final QC summary
        # ------------------------------------------------------------
        linear = perf[perf["Model"] == "Linear Regression"]
        tree = perf[perf["Model"] == "Regression Tree"]

        lower_external = problem_comp["Lower External MAE Model"]
        same_family = problem_comp[
            "Internal/External Lower-MAE Family Same"
        ].astype(bool)

        qc["checks"]["external_validation"] = {
            "prediction_actual_rows": int(len(merged)),
            "policy_outcome_problems": 12,
            "linear_external_r2_min": float(linear["R2"].min()),
            "linear_external_r2_max": float(linear["R2"].max()),
            "tree_external_r2_min": float(tree["R2"].min()),
            "tree_external_r2_max": float(tree["R2"].max()),
            "linear_lower_external_mae_count":
                int(np.sum(lower_external == "Linear Regression")),
            "tree_lower_external_mae_count":
                int(np.sum(lower_external == "Regression Tree")),
            "internal_external_lower_mae_family_same_count":
                int(same_family.sum()),
            "external_linear_mae_to_internal_ratio_min":
                float(problem_comp[
                    "External Linear MAE / Internal Linear MAE"
                ].min()),
            "external_linear_mae_to_internal_ratio_max":
                float(problem_comp[
                    "External Linear MAE / Internal Linear MAE"
                ].max()),
            "external_tree_mae_to_internal_ratio_min":
                float(problem_comp[
                    "External Tree MAE / Internal Tree MAE"
                ].min()),
            "external_tree_mae_to_internal_ratio_max":
                float(problem_comp[
                    "External Tree MAE / Internal Tree MAE"
                ].max()),
            "passed": True,
        }

        qc["checks"]["rule_validation"] = {
            "frozen_rules_total": 90,
            "externally_represented_rules": 90,
            "minimum_external_n_per_rule":
                int(rule_validation["External N"].min()),
            "maximum_external_n_per_rule":
                int(rule_validation["External N"].max()),
            "rule_mean_direction_replication_count":
                int(rule_validation["Mean Direction Replicated"].sum()),
            "rule_mean_direction_replication_total": 90,
            "median_run_level_direction_concordance_percent":
                float(rule_validation[
                    "Run-Level Direction Concordance Percent"
                ].median()),
            "minimum_run_level_direction_concordance_percent":
                float(rule_validation[
                    "Run-Level Direction Concordance Percent"
                ].min()),
            "passed": bool(
                len(rule_validation) == 90
                and rule_validation["Mean Direction Replicated"].all()
            ),
        }

        if not qc["checks"]["rule_validation"]["passed"]:
            raise RuntimeError("Frozen rule directional replication check failed.")

        # ------------------------------------------------------------
        # 8) Report
        # ------------------------------------------------------------
        report_lines = [
            "فاز 3F — اعتبارسنجی خارجی با شبیه‌سازی‌های جدید Vensim",
            "=" * 68,
            "",
            "وضعیت QC فنی: PASSED",
            "",
            "داده‌های خام:",
            "- 4 وضعیت × 512 اجرا = 2048 شبیه‌سازی جدید.",
            "- هر چهار Export دارای 512 ردیف و 7691 ستون هستند.",
            "- بردارهای شش پارامتر در هر چهار وضعیت دقیقاً Pair شده‌اند.",
            "- هیچ NaN/Inf، مقدار منفی غیرمجاز یا HCEC بالاتر از 100 مشاهده نشد.",
            "",
            "Freeze integrity:",
            "- Sample، Predictionها، Ruleها و فایل‌های Stage 3D با Hashهای Frozen منطبق‌اند.",
            "- هیچ مدل بازآموزی یا Retune نشده است.",
            "- هیچ Rule تغییر نکرده است.",
            "",
            "عملکرد خارجی:",
            f"- Linear R2 range: {linear['R2'].min():.4f} تا {linear['R2'].max():.4f}",
            f"- Tree R2 range: {tree['R2'].min():.4f} تا {tree['R2'].max():.4f}",
            f"- Linear lower external MAE: {(lower_external == 'Linear Regression').sum()}/12",
            f"- Tree lower external MAE: {(lower_external == 'Regression Tree').sum()}/12",
            f"- همان خانواده دارای MAE کمتر در Internal و External: {same_family.sum()}/12",
            "",
            "Rule validation:",
            "- هر 90 Rule در Validation جدید نماینده دارد.",
            f"- حداقل External N برای یک Rule: {rule_validation['External N'].min()}",
            f"- جهت Mean اثر در External با جهت Frozen Rule در "
            f"{rule_validation['Mean Direction Replicated'].sum()}/90 Rule منطبق است.",
            "",
            "نتیجه:",
            "Stage 3F از نظر فنی PASSED است. این نتیجه به معنی برتری یک خانواده مدل نیست؛",
            "بلکه نشان می‌دهد مدل‌ها و Ruleهای از قبل Freeze شده روی 512 ترکیب جدید",
            "پارامتری بدون Retraining/Retuning ارزیابی شده‌اند.",
        ]
        (out / "Stage_3F_Report_FA.txt").write_text(
            "\n".join(report_lines),
            encoding="utf-8",
        )

        # output hashes, excluding QC itself until final write
        qc["outputs"] = {}
        for filename in [
            "External_Outcome_Metrics.csv",
            "External_Paired_Targets.csv",
            "External_Predictions_vs_Actual.csv",
            "External_Model_Performance.csv",
            "External_Problem_Comparison.csv",
            "External_Rule_Validation.csv",
            "External_Outcome_Summary.csv",
            "Stage_3F_Report_FA.txt",
            Path(__file__).name,
        ]:
            p = out / filename if filename != Path(__file__).name else Path(__file__)
            qc["outputs"][filename] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

        qc["overall_status"] = "PASSED"
        checks_path = out / "Stage_3F_Validation_Checks.json"
        dump_json(qc, checks_path)

        print("=" * 76)
        print("PHASE 3F COMPLETE")
        print("=" * 76)
        print("Overall QC status: PASSED")
        print("Raw Vensim exports verified: 4/4")
        print("Runs per status: 512")
        print("Total fresh Vensim runs: 2048")
        print("Frozen predictions matched to actuals: 6144/6144")
        print(
            "Linear external R2 range: "
            f"{linear['R2'].min():.4f} to {linear['R2'].max():.4f}"
        )
        print(
            "Tree external R2 range: "
            f"{tree['R2'].min():.4f} to {tree['R2'].max():.4f}"
        )
        print(
            "Lower external MAE: Linear "
            f"{int(np.sum(lower_external == 'Linear Regression'))}/12, Tree "
            f"{int(np.sum(lower_external == 'Regression Tree'))}/12"
        )
        print(
            "Internal/external lower-MAE family same: "
            f"{int(same_family.sum())}/12"
        )
        print(
            "Frozen rule mean-direction replication: "
            f"{int(rule_validation['Mean Direction Replicated'].sum())}/90"
        )
        print("Models retrained/retuned: NO")
        print("Rules modified: NO")
        print(f"Output folder: {out}")

    except Exception as exc:
        qc["overall_status"] = "FAILED"
        qc["fatal_error"] = repr(exc)
        dump_json(qc, out / "Stage_3F_Validation_Checks.json")
        print("PHASE 3F FAILED")
        print(repr(exc))
        raise


if __name__ == "__main__":
    main()
