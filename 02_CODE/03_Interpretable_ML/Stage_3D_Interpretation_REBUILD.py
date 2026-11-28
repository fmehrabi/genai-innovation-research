#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 3D — Interpretation and comparison of frozen interpretable models
Code version: 3D.3.0-REBUILD

This stage DOES NOT retrain or retune the frozen final models from Phase 3C.
It:
1) verifies Stage 3C provenance,
2) loads the 12 frozen Linear Regression models and 12 frozen shallow Regression Trees,
3) re-verifies their internal-test predictions,
4) compares Median / Linear / Tree performance descriptively,
5) ranks linear effects,
6) extracts tree leaf rules and their Development/Internal-Test context,
7) evaluates fold-wise stability using Development only,
8) writes reproducible interpretation tables and QC metadata.

No single model-family winner is declared.
No external validation data are used.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

CODE_VERSION = "3D.3.0-REBUILD"

N_FOLDS = 5
TREE_RANDOM_STATE = 20260921

POLICIES = [
    "Policy_Adaptive_Admission_Control",
    "Policy_Protected_Evaluation",
    "Policy_Additional_Training_Time",
]

PARAMETERS = [
    "Substitution Erosion Rate",
    "Capability Recovery Time",
    "Knowledge Lifetime",
    "Shortcut Evaluation Effort",
    "Innovation Maintenance Load",
    "Knowledge Capacity Gain",
]

TARGETS = [
    "Target | UCP Time Average Improvement",
    "Target | HCEC Month 60 Improvement",
    "Target | VOKB Month 60 Improvement",
    "Target | AIP Month 60 Improvement",
]

TARGET_TO_PHASE2_METRIC = {
    "Target | UCP Time Average Improvement":
        "Unresolved Candidate Pool - Time Average",
    "Target | HCEC Month 60 Improvement":
        "Human Cognitive Evaluation Capability - Month 60",
    "Target | VOKB Month 60 Improvement":
        "Validated Organizational Knowledge Base - Month 60",
    "Target | AIP Month 60 Improvement":
        "Active Innovation Portfolio - Month 60",
}

POLICY_SLUG = {
    "Policy_Adaptive_Admission_Control": "Adaptive_Admission_Control",
    "Policy_Protected_Evaluation": "Protected_Evaluation",
    "Policy_Additional_Training_Time": "Additional_Training_Time",
}

TARGET_SLUG = {
    "Target | UCP Time Average Improvement": "UCP_Time_Average_Improvement",
    "Target | HCEC Month 60 Improvement": "HCEC_Month_60_Improvement",
    "Target | VOKB Month 60 Improvement": "VOKB_Month_60_Improvement",
    "Target | AIP Month 60 Improvement": "AIP_Month_60_Improvement",
}

EXPECTED_HASHES = {
    "Learning_AB_Data.csv":
        "1f2cd2cf629b528f6d8397ee27247fcdc63fc0c9ec9213549ff4fbe14d6d12ab",
    "Learning_Data_Split.csv":
        "e471fcbca70d32e1ed4a1f4d932ccd46609be1ca5c52daf1d42cd2911498792a",
    "Learning_Protocol.json":
        "9a6f471e9edec2007a6d382d686ecee53684f3f0ab9b8d4065df97d33d7b267f",
    "Learning_Candidate_CV_Performance.csv":
        "50cb57d964fad01b225c05c06e0588937d71fd8716182623efa5f420a7b55602",
    "Learning_Model_Performance.csv":
        "23746f7d7f46dcacb338fd832da908457286d331135d742e2a4597b11b1c31c4",
    "Learning_Test_Predictions.csv":
        "104b8b157719eaef1db062bec78ae0336815f616f530f00e6c26a5e4fcc3ba6e",
    "Linear_Coefficients.csv":
        "ff96c9934606612031e9145492f02848e2e608eeb17e1a78f74d2ff04e752186",
    "Selected_Tree_Settings_Before_Internal_Test.json":
        "39aa9abd2ba65e5fdb75332c14c8e4488fcb03ee7535f159deca02fa33b93358",
    "Policy_Paired_Comparisons.csv":
        "398ec38e4f26b4ac91e684ccb5383fcc669e2201cb802efea13ff43af3a3f6ee",
}

EFFECT_ATOL = 1e-6
EFFECT_RTOL = 1e-9

EXPECTED_DEV_ROWS = 820
EXPECTED_TEST_ROWS = 204
EXPECTED_DEV_BLOCKS = 410
EXPECTED_TEST_BLOCKS = 102


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dump_json(obj, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def safe_float(x):
    return None if pd.isna(x) else float(x)


def model_filename(policy: str, target: str, family: str) -> str:
    return f"{POLICY_SLUG[policy]}_{TARGET_SLUG[target]}_{family}.joblib"


def classify_improvement(improvement: np.ndarray, base: np.ndarray) -> np.ndarray:
    improvement = np.asarray(improvement, dtype=float)
    base = np.asarray(base, dtype=float)
    tol = EFFECT_ATOL + EFFECT_RTOL * np.abs(base)
    out = np.full(len(improvement), "Negligible", dtype=object)
    out[improvement > tol] = "Improved"
    out[improvement < -tol] = "Declined"
    return out


def extract_leaf_rules(tree: DecisionTreeRegressor):
    tr = tree.tree_
    rules = []

    def walk(node: int, conditions: list[dict]):
        left = tr.children_left[node]
        right = tr.children_right[node]
        if left == right:
            rules.append(
                {
                    "leaf_node_id": int(node),
                    "prediction": float(tr.value[node].ravel()[0]),
                    "conditions": list(conditions),
                }
            )
            return

        fi = int(tr.feature[node])
        feature = PARAMETERS[fi]
        threshold = float(tr.threshold[node])

        walk(
            int(left),
            conditions
            + [{"feature": feature, "operator": "<=", "threshold": threshold}],
        )
        walk(
            int(right),
            conditions
            + [{"feature": feature, "operator": ">", "threshold": threshold}],
        )

    walk(0, [])
    return sorted(rules, key=lambda r: r["leaf_node_id"])


def rule_text(conditions: list[dict], decimals: int | None = 3) -> str:
    if not conditions:
        return "ALL"
    out = []
    for c in conditions:
        th = (
            format(float(c["threshold"]), ".17g")
            if decimals is None
            else f"{float(c['threshold']):.{decimals}f}"
        )
        out.append(f"{c['feature']} {c['operator']} {th}")
    return " AND ".join(out)


def make_linear() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("linear", LinearRegression()),
        ]
    )


def main() -> None:
    stage_dir = Path(__file__).resolve().parent
    root = stage_dir.parent

    stage3a_results = root / "02_Data_Audit" / "Stage_3A_Results"
    stage3a_input_dir = root / "02_Data_Audit"
    stage3b_results = root / "03_Grouped_Split" / "Stage_3B_Results"
    stage3c_results = root / "04_Model_Training" / "Stage_3C_Results"
    model_dir = stage3c_results / "Models"

    out_dir = stage_dir / "Stage_3D_Results"
    out_dir.mkdir(parents=True, exist_ok=True)

    checks_path = out_dir / "Stage_3D_Interpretation_Checks.json"
    perf_out = out_dir / "Model_Performance_Comparison.csv"
    linear_out = out_dir / "Linear_Effect_Summary.csv"
    rules_out = out_dir / "Tree_Conditional_Rules.csv"
    context_out = out_dir / "Rule_Cross_Outcome_Context.csv"
    stability_out = out_dir / "Model_Stability_Summary.csv"
    report_out = out_dir / "Stage_3D_Report_FA.txt"

    paths = {
        "Learning_AB_Data.csv": stage3a_results / "Learning_AB_Data.csv",
        "Learning_Data_Split.csv": stage3b_results / "Learning_Data_Split.csv",
        "Learning_Protocol.json": stage3b_results / "Learning_Protocol.json",
        "Learning_Candidate_CV_Performance.csv":
            stage3c_results / "Learning_Candidate_CV_Performance.csv",
        "Learning_Model_Performance.csv":
            stage3c_results / "Learning_Model_Performance.csv",
        "Learning_Test_Predictions.csv":
            stage3c_results / "Learning_Test_Predictions.csv",
        "Linear_Coefficients.csv":
            stage3c_results / "Linear_Coefficients.csv",
        "Selected_Tree_Settings_Before_Internal_Test.json":
            stage3c_results / "Selected_Tree_Settings_Before_Internal_Test.json",
        "Policy_Paired_Comparisons.csv":
            stage3a_input_dir / "Policy_Paired_Comparisons.csv",
        "Stage_3C_Model_Checks.json":
            stage3c_results / "Stage_3C_Model_Checks.json",
    }

    qc = {
        "phase": "Phase 3D — Interpretation of frozen linear and tree models",
        "code_version": CODE_VERSION,
        "overall_status": "IN_PROGRESS",
        "fatal_error": None,
        "method": {
            "frozen_stage3c_models_reused": True,
            "final_models_retrained_or_retuned": False,
            "linear_and_tree_both_interpreted": True,
            "single_model_family_winner_declared": False,
            "external_validation_used": False,
            "stability_resampling": "5-fold GroupKFold on Development only",
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "inputs": {},
        "checks": {},
    }

    try:
        # ------------------------------------------------------------
        # 1. Input provenance
        # ------------------------------------------------------------
        for name, path in paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

            h = sha256_file(path)
            rec = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": h,
            }
            if name in EXPECTED_HASHES:
                rec["expected_sha256"] = EXPECTED_HASHES[name]
                rec["hash_match"] = h == EXPECTED_HASHES[name]
                if not rec["hash_match"]:
                    raise RuntimeError(f"Frozen input hash mismatch: {name}")
            qc["inputs"][name] = rec

        stage3c_qc = json.loads(
            paths["Stage_3C_Model_Checks.json"].read_text(encoding="utf-8")
        )
        if stage3c_qc.get("overall_status") != "PASSED":
            raise RuntimeError("Stage 3C QC is not PASSED.")
        if stage3c_qc.get("code_version") != "3C.2.0-REBUILD":
            raise RuntimeError(
                f"Unexpected Stage 3C version: {stage3c_qc.get('code_version')}"
            )

        # Verify all 24 frozen model files against Stage 3C QC.
        expected_models = stage3c_qc["outputs"]["Models"]
        if len(expected_models) != 24:
            raise RuntimeError("Stage 3C QC does not contain exactly 24 model fingerprints.")

        model_hash_failures = []
        for filename, meta in expected_models.items():
            p = model_dir / filename
            if not p.exists():
                model_hash_failures.append(f"missing:{filename}")
                continue
            if p.stat().st_size != int(meta["size_bytes"]):
                model_hash_failures.append(f"size:{filename}")
                continue
            if sha256_file(p) != meta["sha256"]:
                model_hash_failures.append(f"sha256:{filename}")

        if model_hash_failures:
            raise RuntimeError(
                "Frozen Stage 3C model verification failed: "
                + "; ".join(model_hash_failures[:10])
            )

        qc["checks"]["frozen_model_files"] = {
            "expected_models": 24,
            "verified_models": 24,
            "hash_failures": 0,
            "passed": True,
        }

        # ------------------------------------------------------------
        # 2. Load data and split
        # ------------------------------------------------------------
        learning = pd.read_csv(paths["Learning_AB_Data.csv"])
        split = pd.read_csv(paths["Learning_Data_Split.csv"])
        cv_perf = pd.read_csv(paths["Learning_Candidate_CV_Performance.csv"])
        perf = pd.read_csv(paths["Learning_Model_Performance.csv"])
        test_pred = pd.read_csv(paths["Learning_Test_Predictions.csv"])
        coefs = pd.read_csv(paths["Linear_Coefficients.csv"])
        paired = pd.read_csv(paths["Policy_Paired_Comparisons.csv"])

        learning = learning.merge(
            split[["Sampling Block", "Split"]],
            on="Sampling Block",
            how="left",
            validate="many_to_one",
        )
        if learning["Split"].isna().any():
            raise RuntimeError("Split assignment missing for some learning rows.")

        structure = {}
        for policy in POLICIES:
            p = learning[learning["Policy"] == policy]
            dev = p[p["Split"] == "Development"]
            test = p[p["Split"] == "Internal Test"]
            db = set(dev["Sampling Block"].astype(int))
            tb = set(test["Sampling Block"].astype(int))

            rec = {
                "development_rows": int(len(dev)),
                "internal_test_rows": int(len(test)),
                "development_blocks": int(len(db)),
                "internal_test_blocks": int(len(tb)),
                "block_overlap": int(len(db & tb)),
            }
            if rec != {
                "development_rows": EXPECTED_DEV_ROWS,
                "internal_test_rows": EXPECTED_TEST_ROWS,
                "development_blocks": EXPECTED_DEV_BLOCKS,
                "internal_test_blocks": EXPECTED_TEST_BLOCKS,
                "block_overlap": 0,
            }:
                raise RuntimeError(f"Frozen split recheck failed for {policy}: {rec}")
            structure[policy] = rec

        qc["checks"]["frozen_split_reverified"] = structure

        # ------------------------------------------------------------
        # 3. Stage 3C table structure
        # ------------------------------------------------------------
        if len(perf) != 36:
            raise RuntimeError("Learning_Model_Performance.csv must contain 36 rows.")
        if len(test_pred) != 12 * 204:
            raise RuntimeError("Learning_Test_Predictions.csv must contain 2448 rows.")
        if len(coefs) != 12 * 6:
            raise RuntimeError("Linear_Coefficients.csv must contain 72 rows.")
        if len(cv_perf) != 12 * 8:
            raise RuntimeError(
                "Learning_Candidate_CV_Performance.csv must contain 96 rows."
            )

        for (policy, target), g in perf.groupby(["Policy", "Target"]):
            if set(g["Model"]) != {
                "Median Benchmark",
                "Linear Regression",
                "Regression Tree",
            }:
                raise RuntimeError(f"Unexpected model set for {policy} / {target}")

        if not all(
            g.shape[0] == 8
            for _, g in cv_perf.groupby(["Policy", "Target"])
        ):
            raise RuntimeError("Each problem must contain exactly 8 CV candidates.")

        if not all(
            g.shape[0] == 6
            for _, g in coefs.groupby(["Policy", "Target"])
        ):
            raise RuntimeError("Each problem must contain exactly 6 linear coefficients.")

        # Standardized coefficient identity:
        # raw coefficient * predictor SD = coefficient on standardized predictor.
        coef_recalc = (
            coefs["Raw Scale Coefficient"].to_numpy(float)
            * coefs["Predictor Development SD"].to_numpy(float)
        )
        coef_diff = np.abs(
            coef_recalc
            - coefs["Standardized Coefficient"].to_numpy(float)
        )
        if float(coef_diff.max()) > 1e-10:
            raise RuntimeError("Linear standardized/raw coefficient consistency failed.")

        qc["checks"]["stage3c_tables"] = {
            "performance_rows": int(len(perf)),
            "prediction_rows": int(len(test_pred)),
            "coefficient_rows": int(len(coefs)),
            "cv_candidate_rows": int(len(cv_perf)),
            "problems": 12,
            "models_per_problem_internal_test": 3,
            "cv_candidates_per_problem": 8,
            "coefficients_per_problem": 6,
            "max_standardized_coefficient_reproduction_difference":
                float(coef_diff.max()),
            "passed": True,
        }

        # ------------------------------------------------------------
        # 4. Load frozen models and reproduce test predictions
        # ------------------------------------------------------------
        prediction_max_diff = {
            "Linear Regression": 0.0,
            "Regression Tree": 0.0,
        }
        loaded_models = {}

        for policy in POLICIES:
            pdata = learning[learning["Policy"] == policy].copy()
            test = (
                pdata[pdata["Split"] == "Internal Test"]
                .sort_values(["Sampling Block", "Independent Vector"])
                .reset_index(drop=True)
            )
            X_test = test[PARAMETERS]

            for target in TARGETS:
                linear_name = model_filename(
                    policy, target, "Linear_Regression"
                )
                tree_name = model_filename(
                    policy, target, "Regression_Tree"
                )
                linear = joblib.load(model_dir / linear_name)
                tree = joblib.load(model_dir / tree_name)

                loaded_models[(policy, target, "Linear Regression")] = linear
                loaded_models[(policy, target, "Regression Tree")] = tree

                pred_lin = np.asarray(linear.predict(X_test), dtype=float)
                pred_tree = np.asarray(tree.predict(X_test), dtype=float)

                stored = (
                    test_pred[
                        (test_pred["Policy"] == policy)
                        & (test_pred["Target"] == target)
                    ]
                    .sort_values(["Sampling Block", "Independent Vector"])
                    .reset_index(drop=True)
                )

                if not np.array_equal(
                    stored["Global Simulation"].astype(int).to_numpy(),
                    test["Global Simulation"].astype(int).to_numpy(),
                ):
                    raise RuntimeError("Stored prediction/test-row identity mismatch.")

                dl = np.max(
                    np.abs(
                        pred_lin
                        - stored["Linear Regression Prediction"].to_numpy(float)
                    )
                )
                dt = np.max(
                    np.abs(
                        pred_tree
                        - stored["Regression Tree Prediction"].to_numpy(float)
                    )
                )
                prediction_max_diff["Linear Regression"] = max(
                    prediction_max_diff["Linear Regression"], float(dl)
                )
                prediction_max_diff["Regression Tree"] = max(
                    prediction_max_diff["Regression Tree"], float(dt)
                )

        if max(prediction_max_diff.values()) > 1e-10:
            raise RuntimeError(
                f"Frozen-model prediction reproduction failed: {prediction_max_diff}"
            )

        qc["checks"]["frozen_prediction_reproduction"] = {
            "maximum_absolute_difference": prediction_max_diff,
            "passed": True,
        }

        # ------------------------------------------------------------
        # 5. Performance comparison
        # ------------------------------------------------------------
        performance_rows = []

        for (policy, target), g in perf.groupby(["Policy", "Target"]):
            d = g.set_index("Model")
            med = d.loc["Median Benchmark"]
            lin = d.loc["Linear Regression"]
            tree = d.loc["Regression Tree"]

            performance_rows.append(
                {
                    "Policy": policy,
                    "Target": target,
                    "Internal Test N": int(lin["Internal Test Rows"]),
                    "Median MAE": float(med["MAE"]),
                    "Linear MAE": float(lin["MAE"]),
                    "Tree MAE": float(tree["MAE"]),
                    "Median RMSE": float(med["RMSE"]),
                    "Linear RMSE": float(lin["RMSE"]),
                    "Tree RMSE": float(tree["RMSE"]),
                    "Median R2": float(med["R2"]),
                    "Linear R2": float(lin["R2"]),
                    "Tree R2": float(tree["R2"]),
                    "Median Absolute Error": float(
                        med["Median Absolute Error"]
                    ),
                    "Linear Median Absolute Error": float(
                        lin["Median Absolute Error"]
                    ),
                    "Tree Median Absolute Error": float(
                        tree["Median Absolute Error"]
                    ),
                    "Linear MAE Reduction vs Median Percent": float(
                        100.0 * (med["MAE"] - lin["MAE"]) / med["MAE"]
                    ),
                    "Tree MAE Reduction vs Median Percent": float(
                        100.0 * (med["MAE"] - tree["MAE"]) / med["MAE"]
                    ),
                    "Tree minus Linear MAE": float(
                        tree["MAE"] - lin["MAE"]
                    ),
                    "Lower Internal-Test MAE Model": (
                        "Linear Regression"
                        if lin["MAE"] < tree["MAE"]
                        else "Regression Tree"
                    ),
                    "Selected Tree Max Depth": int(
                        tree["Selected Tree Max Depth"]
                    ),
                    "Selected Tree Min Leaf Fraction": float(
                        tree["Selected Tree Min Leaf Fraction"]
                    ),
                }
            )

        perf_cmp = pd.DataFrame(performance_rows)
        perf_cmp.to_csv(perf_out, index=False)

        linear_lower = int(
            (perf_cmp["Lower Internal-Test MAE Model"] == "Linear Regression").sum()
        )
        tree_lower = int(
            (perf_cmp["Lower Internal-Test MAE Model"] == "Regression Tree").sum()
        )

        if not (
            (perf_cmp["Linear MAE"] < perf_cmp["Median MAE"]).all()
            and (perf_cmp["Tree MAE"] < perf_cmp["Median MAE"]).all()
        ):
            raise RuntimeError(
                "At least one interpretable model failed to outperform Median MAE."
            )

        qc["checks"]["performance_summary"] = {
            "problems": 12,
            "linear_lower_internal_test_mae_count": linear_lower,
            "tree_lower_internal_test_mae_count": tree_lower,
            "linear_outperformed_median_mae_count":
                int((perf_cmp["Linear MAE"] < perf_cmp["Median MAE"]).sum()),
            "tree_outperformed_median_mae_count":
                int((perf_cmp["Tree MAE"] < perf_cmp["Median MAE"]).sum()),
            "linear_r2_min": float(perf_cmp["Linear R2"].min()),
            "linear_r2_max": float(perf_cmp["Linear R2"].max()),
            "tree_r2_min": float(perf_cmp["Tree R2"].min()),
            "tree_r2_max": float(perf_cmp["Tree R2"].max()),
            "single_family_winner_declared": False,
        }

        # ------------------------------------------------------------
        # 6. Linear effect summary
        # ------------------------------------------------------------
        linear_effects = coefs.copy()
        linear_effects["Absolute Standardized Coefficient"] = (
            linear_effects["Standardized Coefficient"].abs()
        )
        linear_effects["Direction"] = np.where(
            linear_effects["Standardized Coefficient"] > 0,
            "Positive",
            np.where(
                linear_effects["Standardized Coefficient"] < 0,
                "Negative",
                "Zero",
            ),
        )
        linear_effects["Absolute Rank Within Problem"] = (
            linear_effects.groupby(["Policy", "Target"])[
                "Absolute Standardized Coefficient"
            ]
            .rank(method="first", ascending=False)
            .astype(int)
        )
        linear_effects = linear_effects.sort_values(
            ["Policy", "Target", "Absolute Rank Within Problem"]
        )
        linear_effects.to_csv(linear_out, index=False)

        # ------------------------------------------------------------
        # 7. Merge Base values for Phase-2-consistent classification
        # ------------------------------------------------------------
        base_cols = ["Global Simulation", "Policy"]
        for target in TARGETS:
            metric = TARGET_TO_PHASE2_METRIC[target]
            base_cols.append(f"Base | {metric}")

        paired_base = paired[base_cols].copy()
        learning = learning.merge(
            paired_base,
            on=["Global Simulation", "Policy"],
            how="left",
            validate="one_to_one",
        )
        if learning[
            [c for c in learning.columns if c.startswith("Base | ")]
        ].isna().any().any():
            raise RuntimeError("Missing Phase-2 Base values after merge.")

        # ------------------------------------------------------------
        # 8. Tree rules + cross-outcome context
        # ------------------------------------------------------------
        rule_rows = []
        context_rows = []

        for policy in POLICIES:
            pdata = learning[learning["Policy"] == policy].copy()
            dev = (
                pdata[pdata["Split"] == "Development"]
                .sort_values(["Sampling Block", "Independent Vector"])
                .reset_index(drop=True)
            )
            test = (
                pdata[pdata["Split"] == "Internal Test"]
                .sort_values(["Sampling Block", "Independent Vector"])
                .reset_index(drop=True)
            )

            X_dev = dev[PARAMETERS]
            X_test = test[PARAMETERS]

            for target in TARGETS:
                tree = loaded_models[(policy, target, "Regression Tree")]
                rules = extract_leaf_rules(tree)
                dev_leaf = tree.apply(X_dev)
                test_leaf = tree.apply(X_test)

                for rule_index, rule in enumerate(rules, start=1):
                    rule_id = (
                        f"{POLICY_SLUG[policy]}__"
                        f"{TARGET_SLUG[target]}__R{rule_index}"
                    )
                    leaf_id = rule["leaf_node_id"]

                    row = {
                        "Rule ID": rule_id,
                        "Policy": policy,
                        "Target": target,
                        "Tree Max Depth": int(tree.get_depth()),
                        "Tree Leaves": int(tree.get_n_leaves()),
                        "Leaf Node ID": leaf_id,
                        "Rule Full Precision": rule_text(
                            rule["conditions"], decimals=None
                        ),
                        "Rule Readable": rule_text(
                            rule["conditions"], decimals=3
                        ),
                        "Leaf Predicted Improvement":
                            float(rule["prediction"]),
                    }

                    for subset_name, sdf, assignments in [
                        ("Development", dev, dev_leaf),
                        ("Internal Test", test, test_leaf),
                    ]:
                        mask = assignments == leaf_id
                        region = sdf.loc[mask].copy()
                        prefix = (
                            "Development"
                            if subset_name == "Development"
                            else "Internal Test"
                        )

                        y = region[target].to_numpy(dtype=float)
                        base_metric = TARGET_TO_PHASE2_METRIC[target]
                        b = region[f"Base | {base_metric}"].to_numpy(dtype=float)
                        cls = (
                            classify_improvement(y, b)
                            if len(region)
                            else np.array([], dtype=object)
                        )

                        row[f"{prefix} N"] = int(len(region))
                        row[f"{prefix} Coverage Percent"] = float(
                            100.0 * len(region) / len(sdf)
                        )
                        row[f"{prefix} Actual Mean Improvement"] = (
                            float(np.mean(y)) if len(y) else np.nan
                        )
                        row[f"{prefix} Actual Median Improvement"] = (
                            float(np.median(y)) if len(y) else np.nan
                        )
                        row[f"{prefix} Actual P25 Improvement"] = (
                            float(np.quantile(y, 0.25)) if len(y) else np.nan
                        )
                        row[f"{prefix} Actual P75 Improvement"] = (
                            float(np.quantile(y, 0.75)) if len(y) else np.nan
                        )
                        row[f"{prefix} Improved Share Percent"] = (
                            float(100.0 * np.mean(cls == "Improved"))
                            if len(cls)
                            else np.nan
                        )
                        row[f"{prefix} Negligible Share Percent"] = (
                            float(100.0 * np.mean(cls == "Negligible"))
                            if len(cls)
                            else np.nan
                        )
                        row[f"{prefix} Declined Share Percent"] = (
                            float(100.0 * np.mean(cls == "Declined"))
                            if len(cls)
                            else np.nan
                        )

                        for context_target in TARGETS:
                            cm = TARGET_TO_PHASE2_METRIC[context_target]
                            yc = region[context_target].to_numpy(dtype=float)
                            bc = region[f"Base | {cm}"].to_numpy(dtype=float)
                            cc = (
                                classify_improvement(yc, bc)
                                if len(region)
                                else np.array([], dtype=object)
                            )

                            context_rows.append(
                                {
                                    "Rule ID": rule_id,
                                    "Policy": policy,
                                    "Rule Target": target,
                                    "Context Target": context_target,
                                    "Subset": subset_name,
                                    "N in Region": int(len(region)),
                                    "Median Improvement": (
                                        float(np.median(yc))
                                        if len(yc)
                                        else np.nan
                                    ),
                                    "P25 Improvement": (
                                        float(np.quantile(yc, 0.25))
                                        if len(yc)
                                        else np.nan
                                    ),
                                    "P75 Improvement": (
                                        float(np.quantile(yc, 0.75))
                                        if len(yc)
                                        else np.nan
                                    ),
                                    "Improved Share Percent": (
                                        float(100.0 * np.mean(cc == "Improved"))
                                        if len(cc)
                                        else np.nan
                                    ),
                                    "Negligible Share Percent": (
                                        float(100.0 * np.mean(cc == "Negligible"))
                                        if len(cc)
                                        else np.nan
                                    ),
                                    "Declined Share Percent": (
                                        float(100.0 * np.mean(cc == "Declined"))
                                        if len(cc)
                                        else np.nan
                                    ),
                                }
                            )

                    rule_rows.append(row)

        rules = pd.DataFrame(rule_rows)
        context = pd.DataFrame(context_rows)
        rules.to_csv(rules_out, index=False)
        context.to_csv(context_out, index=False)

        if rules[["Policy", "Target"]].drop_duplicates().shape[0] != 12:
            raise RuntimeError("Tree rules do not cover all 12 problems.")
        if (rules["Development N"] <= 0).any():
            raise RuntimeError("A frozen tree contains an empty development leaf.")

        # ------------------------------------------------------------
        # 9. Development-only fold stability
        # ------------------------------------------------------------
        stability_rows = []
        gkf = GroupKFold(n_splits=N_FOLDS)

        # Load frozen tree hyperparameters from performance table.
        tree_settings = (
            perf[perf["Model"] == "Regression Tree"]
            .set_index(["Policy", "Target"])[
                [
                    "Selected Tree Max Depth",
                    "Selected Tree Min Leaf Fraction",
                ]
            ]
        )

        for policy in POLICIES:
            pdata = learning[learning["Policy"] == policy].copy()
            dev = (
                pdata[pdata["Split"] == "Development"]
                .sort_values(["Sampling Block", "Independent Vector"])
                .reset_index(drop=True)
            )
            X = dev[PARAMETERS]
            groups = dev["Sampling Block"].astype(int)

            for target in TARGETS:
                y = dev[target].astype(float)

                depth = int(
                    tree_settings.loc[
                        (policy, target), "Selected Tree Max Depth"
                    ]
                )
                min_leaf = float(
                    tree_settings.loc[
                        (policy, target),
                        "Selected Tree Min Leaf Fraction",
                    ]
                )

                linear_std = {p: [] for p in PARAMETERS}
                tree_used_folds = {p: 0 for p in PARAMETERS}
                tree_root_folds = {p: 0 for p in PARAMETERS}
                tree_thresholds = {p: [] for p in PARAMETERS}

                for train_idx, valid_idx in gkf.split(
                    X, y, groups=groups
                ):
                    train_groups = set(
                        groups.iloc[train_idx].astype(int)
                    )
                    valid_groups = set(
                        groups.iloc[valid_idx].astype(int)
                    )
                    if train_groups & valid_groups:
                        raise RuntimeError(
                            "Group leakage detected during stability CV."
                        )

                    lin = make_linear()
                    lin.fit(X.iloc[train_idx], y.iloc[train_idx])
                    std_coef = np.asarray(
                        lin.named_steps["linear"].coef_,
                        dtype=float,
                    )
                    for j, p in enumerate(PARAMETERS):
                        linear_std[p].append(float(std_coef[j]))

                    tr_model = DecisionTreeRegressor(
                        max_depth=depth,
                        min_samples_leaf=min_leaf,
                        random_state=TREE_RANDOM_STATE,
                    )
                    tr_model.fit(
                        X.iloc[train_idx],
                        y.iloc[train_idx],
                    )
                    tr = tr_model.tree_

                    used = set()
                    for node in range(tr.node_count):
                        fi = int(tr.feature[node])
                        if fi >= 0:
                            p = PARAMETERS[fi]
                            used.add(p)
                            tree_thresholds[p].append(
                                float(tr.threshold[node])
                            )
                    for p in used:
                        tree_used_folds[p] += 1

                    root_idx = int(tr.feature[0])
                    if root_idx >= 0:
                        tree_root_folds[PARAMETERS[root_idx]] += 1

                for p in PARAMETERS:
                    vals = np.asarray(linear_std[p], dtype=float)
                    th = np.asarray(tree_thresholds[p], dtype=float)

                    stability_rows.append(
                        {
                            "Policy": policy,
                            "Target": target,
                            "Predictor": p,
                            "Linear Positive Coefficient Folds N":
                                int(np.sum(vals > 0)),
                            "Linear Negative Coefficient Folds N":
                                int(np.sum(vals < 0)),
                            "Linear Standardized Coefficient Minimum":
                                float(np.min(vals)),
                            "Linear Standardized Coefficient Median":
                                float(np.median(vals)),
                            "Linear Standardized Coefficient Maximum":
                                float(np.max(vals)),
                            "Linear Sign Stable Across 5 Folds":
                                bool(np.all(vals > 0) or np.all(vals < 0)),
                            "Tree Used in Folds N":
                                int(tree_used_folds[p]),
                            "Tree Root Feature in Folds N":
                                int(tree_root_folds[p]),
                            "Tree Split Threshold Count":
                                int(len(th)),
                            "Tree Split Threshold Minimum":
                                float(np.min(th)) if len(th) else np.nan,
                            "Tree Split Threshold Median":
                                float(np.median(th)) if len(th) else np.nan,
                            "Tree Split Threshold Maximum":
                                float(np.max(th)) if len(th) else np.nan,
                        }
                    )

        stability = pd.DataFrame(stability_rows)
        stability.to_csv(stability_out, index=False)

        if len(stability) != 72:
            raise RuntimeError(
                f"Expected 72 stability rows, found {len(stability)}."
            )

        # ------------------------------------------------------------
        # 10. Final audit/report
        # ------------------------------------------------------------
        qc["checks"]["interpretation_summary"] = {
            "linear_effect_rows": int(len(linear_effects)),
            "tree_rule_rows": int(len(rules)),
            "cross_outcome_context_rows": int(len(context)),
            "stability_rows": int(len(stability)),
            "tree_problems_covered": int(
                rules[["Policy", "Target"]]
                .drop_duplicates()
                .shape[0]
            ),
            "internal_test_used_for_new_tuning": False,
            "frozen_final_models_modified": False,
            "new_vensim_runs": False,
        }

        report = f"""فاز 3D — تفسیر مدل‌های خطی و درختی منجمد
================================================

وضعیت: PASSED
نسخه کد: {CODE_VERSION}

اصل روش:
- مدل‌های نهایی فاز 3C دوباره آموزش یا تنظیم نشدند.
- 12 رگرسیون خطی و 12 درخت رگرسیون منجمد همان فاز 3C بارگذاری شدند.
- پیش‌بینی‌های Internal Test دوباره از خود مدل‌های ذخیره‌شده تولید و با فایل فاز 3C تطبیق داده شدند.
- Internal Test برای هیچ tuning جدیدی استفاده نشد.
- هیچ خانواده مدلی به‌عنوان برنده کلی اعلام نشد.

نتیجه عملکرد داخلی:
- Linear Regression در {linear_lower} از 12 مسئله MAE کمتری از Tree داشت.
- Regression Tree در {tree_lower} از 12 مسئله MAE کمتری از Linear داشت.
- Linear Regression در هر 12 مسئله از Median Benchmark بر اساس MAE بهتر بود.
- Regression Tree در هر 12 مسئله از Median Benchmark بر اساس MAE بهتر بود.
- دامنه R2 خطی: {perf_cmp["Linear R2"].min():.3f} تا {perf_cmp["Linear R2"].max():.3f}
- دامنه R2 درخت: {perf_cmp["Tree R2"].min():.3f} تا {perf_cmp["Tree R2"].max():.3f}

تفسیر:
- Linear_Effect_Summary.csv جهت و شدت اثر کلی شش پارامتر را برای هر مسئله نشان می‌دهد.
- Tree_Conditional_Rules.csv شرط‌های اگر-آنگاه و آستانه‌های درخت را گزارش می‌کند.
- Rule_Cross_Outcome_Context.csv نشان می‌دهد هر ناحیه درخت برای چهار پیامد همان Policy چه رفتاری دارد.
- Model_Stability_Summary.csv پایداری علامت ضرایب خطی و استفاده/آستانه ویژگی‌های درخت را در پنج fold توسعه بررسی می‌کند.

تعداد Ruleهای برگ استخراج‌شده: {len(rules)}
تعداد ردیف‌های Cross-Outcome Context: {len(context)}

این مرحله هنوز External Validation نیست.
قواعد استخراج‌شده باید در مرحله بعد روی نقاط شبیه‌سازی جدید Vensim ارزیابی شوند.
"""
        report_out.write_text(report, encoding="utf-8")

        qc["outputs"] = {}
        for p in [
            perf_out,
            linear_out,
            rules_out,
            context_out,
            stability_out,
            report_out,
            Path(__file__),
        ]:
            qc["outputs"][p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

        qc["overall_status"] = "PASSED"
        dump_json(qc, checks_path)

        print("=" * 72)
        print("PHASE 3D COMPLETE")
        print("=" * 72)
        print("Overall QC status: PASSED")
        print("Frozen Stage-3C models verified: 24/24")
        print("Frozen-model prediction reproduction: PASSED")
        print(f"Linear lower internal-test MAE: {linear_lower}/12")
        print(f"Tree lower internal-test MAE: {tree_lower}/12")
        print("Linear better than Median MAE: 12/12")
        print("Tree better than Median MAE: 12/12")
        print(f"Tree leaf rules extracted: {len(rules)}")
        print("Final models retrained/retuned: NO")
        print("External validation used: NO")
        print(f"Output folder: {out_dir}")

    except Exception as exc:
        qc["overall_status"] = "FAILED"
        qc["fatal_error"] = repr(exc)
        dump_json(qc, checks_path)
        print("PHASE 3D FAILED")
        print(repr(exc))
        raise


if __name__ == "__main__":
    main()
