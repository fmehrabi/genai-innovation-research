#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 3C — Interpretable model training and one-time internal-test evaluation
Code version: 3C.2.0-REBUILD

Frozen design
-------------
- 12 separate regression problems = 3 policies × 4 targets.
- Predictors: six frozen uncertainty parameters.
- Development/Internal-Test split: frozen in Stage 3B by Sampling Block.
- Development resampling: 5-fold GroupKFold by Sampling Block.
- Candidate models per problem:
    1) Median constant benchmark
    2) Standardized ordinary least-squares Linear Regression
    3-8) Six shallow Regression Trees:
         max_depth in {1,2,3} × min_samples_leaf in {0.05,0.10}
- Tree hyperparameters are selected using development data only.
- Primary tuning metric: MAE.
- Tree selection: one-standard-error rule, preferring lower depth and then
  larger minimum-leaf fraction.
- No model-family winner is selected before internal test.
- After tree settings are frozen, Median, Linear, and selected Tree are
  fitted on all development data and evaluated once on the untouched
  internal test.

This script does NOT perform external Vensim validation.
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
import sklearn
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

CODE_VERSION = "3C.2.0-REBUILD"

# Exact Stage 3A / 3B frozen fingerprints.
EXPECTED = {
    "Learning_AB_Data.csv": "1f2cd2cf629b528f6d8397ee27247fcdc63fc0c9ec9213549ff4fbe14d6d12ab",
    "Learning_Data_Checks.json": "cdc5e67eab6f10a34e71d38444a03bff5ac5ba978f494ee49899bea5c193ea8a",
    "Learning_Data_Split.csv": "e471fcbca70d32e1ed4a1f4d932ccd46609be1ca5c52daf1d42cd2911498792a",
    "Learning_Protocol.json": "9a6f471e9edec2007a6d382d686ecee53684f3f0ab9b8d4065df97d33d7b267f",
    "Stage_3B_Split_Checks.json": "207ec82e079d2416d3fd5e03114022ed7abdb113a10e56efca307efb25d4b3e9",
}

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

TREE_DEPTHS = [1, 2, 3]
TREE_MIN_LEAF_FRACTIONS = [0.05, 0.10]
N_FOLDS = 5
TREE_RANDOM_STATE = 20260921


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dump_json(obj, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def safe_slug(text: str) -> str:
    repl = (
        text.replace("Policy_", "")
        .replace("Target | ", "")
        .replace(" ", "_")
        .replace("|", "")
        .replace("/", "_")
        .replace("-", "_")
    )
    while "__" in repl:
        repl = repl.replace("__", "_")
    return repl.strip("_")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "Median Absolute Error": float(median_absolute_error(y_true, y_pred)),
    }


def make_linear() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("linear", LinearRegression()),
        ]
    )


def make_tree(depth: int, min_leaf_fraction: float) -> DecisionTreeRegressor:
    return DecisionTreeRegressor(
        max_depth=depth,
        min_samples_leaf=min_leaf_fraction,
        random_state=TREE_RANDOM_STATE,
    )


def cv_candidate(
    model_name: str,
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    policy: str,
    target: str,
    extra: dict,
):
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_rows = []

    for fold_index, (train_idx, valid_idx) in enumerate(
        gkf.split(X, y, groups=groups), start=1
    ):
        est = clone(estimator)
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        # Group leakage guard.
        train_groups = set(groups.iloc[train_idx].astype(int).tolist())
        valid_groups = set(groups.iloc[valid_idx].astype(int).tolist())
        overlap = len(train_groups.intersection(valid_groups))
        if overlap:
            raise RuntimeError(
                f"Group leakage in CV: {policy} / {target} / fold {fold_index}"
            )

        est.fit(X_train, y_train)
        pred = est.predict(X_valid)
        m = metrics(y_valid.to_numpy(dtype=float), np.asarray(pred, dtype=float))

        row = {
            "Policy": policy,
            "Target": target,
            "Model": model_name,
            "Fold": fold_index,
            "Training Rows": int(len(train_idx)),
            "Validation Rows": int(len(valid_idx)),
            "Training Blocks": int(len(train_groups)),
            "Validation Blocks": int(len(valid_groups)),
            "Block Overlap": int(overlap),
            **extra,
            **m,
        }
        fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)
    mae_values = fold_df["MAE"].to_numpy(dtype=float)
    summary = {
        "Policy": policy,
        "Target": target,
        "Model": model_name,
        **extra,
        "CV Folds": N_FOLDS,
        "CV Mean MAE": float(np.mean(mae_values)),
        "CV SD MAE": float(np.std(mae_values, ddof=1)),
        "CV SE MAE": float(np.std(mae_values, ddof=1) / math.sqrt(N_FOLDS)),
        "CV Mean RMSE": float(fold_df["RMSE"].mean()),
        "CV Mean R2": float(fold_df["R2"].mean()),
        "CV Mean Median Absolute Error": float(
            fold_df["Median Absolute Error"].mean()
        ),
    }
    return summary, fold_rows


def select_tree_one_se(tree_summaries: pd.DataFrame) -> dict:
    """
    One-standard-error rule:
    1. Find the tree with the smallest mean CV MAE.
    2. Threshold = best mean CV MAE + SE of that best tree.
    3. Among trees under threshold, prefer:
       a) smaller max_depth,
       b) larger min_samples_leaf fraction,
       c) lower mean CV MAE as tie-breaker.
    """
    best_idx = tree_summaries["CV Mean MAE"].astype(float).idxmin()
    best = tree_summaries.loc[best_idx]
    threshold = float(best["CV Mean MAE"] + best["CV SE MAE"])

    eligible = tree_summaries[
        tree_summaries["CV Mean MAE"].astype(float) <= threshold + 1e-15
    ].copy()

    eligible = eligible.sort_values(
        by=["Max Depth", "Min Samples Leaf Fraction", "CV Mean MAE"],
        ascending=[True, False, True],
        kind="stable",
    )
    selected = eligible.iloc[0]

    return {
        "Best Mean MAE Depth": int(best["Max Depth"]),
        "Best Mean MAE Min Leaf Fraction": float(
            best["Min Samples Leaf Fraction"]
        ),
        "Best Mean MAE": float(best["CV Mean MAE"]),
        "Best Mean MAE SE": float(best["CV SE MAE"]),
        "One-SE Threshold": threshold,
        "Selected Max Depth": int(selected["Max Depth"]),
        "Selected Min Samples Leaf Fraction": float(
            selected["Min Samples Leaf Fraction"]
        ),
        "Selected CV Mean MAE": float(selected["CV Mean MAE"]),
    }


def main() -> None:
    stage_dir = Path(__file__).resolve().parent
    project_root = stage_dir.parent

    stage3a_dir = project_root / "02_Data_Audit" / "Stage_3A_Results"
    stage3b_dir = project_root / "03_Grouped_Split" / "Stage_3B_Results"

    paths = {
        "Learning_AB_Data.csv": stage3a_dir / "Learning_AB_Data.csv",
        "Learning_Data_Checks.json": stage3a_dir / "Learning_Data_Checks.json",
        "Learning_Data_Split.csv": stage3b_dir / "Learning_Data_Split.csv",
        "Learning_Protocol.json": stage3b_dir / "Learning_Protocol.json",
        "Stage_3B_Split_Checks.json": stage3b_dir / "Stage_3B_Split_Checks.json",
    }

    out_dir = stage_dir / "Stage_3C_Results"
    model_dir = out_dir / "Models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    cv_fold_path = out_dir / "Learning_CV_Fold_Performance.csv"
    cv_summary_path = out_dir / "Learning_Candidate_CV_Performance.csv"
    tree_selection_path = out_dir / "Selected_Tree_Settings_Before_Internal_Test.json"
    perf_path = out_dir / "Learning_Model_Performance.csv"
    pred_path = out_dir / "Learning_Test_Predictions.csv"
    coef_path = out_dir / "Linear_Coefficients.csv"
    qc_path = out_dir / "Stage_3C_Model_Checks.json"
    report_path = out_dir / "Stage_3C_Report_FA.txt"

    qc = {
        "phase": "Phase 3C — Interpretable model training and internal test",
        "code_version": CODE_VERSION,
        "overall_status": "IN_PROGRESS",
        "fatal_error": None,
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "inputs": {},
        "checks": {},
    }

    try:
        # ------------------------------------------------------------
        # 1. Provenance lock
        # ------------------------------------------------------------
        for name, path in paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Required frozen input missing: {path}")
            actual = sha256_file(path)
            expected = EXPECTED[name]
            qc["inputs"][name] = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": actual,
                "expected_sha256": expected,
                "hash_match": actual == expected,
            }
            if actual != expected:
                raise RuntimeError(
                    f"Frozen input hash mismatch for {name}. STOP."
                )

        stage3a_qc = json.loads(
            paths["Learning_Data_Checks.json"].read_text(encoding="utf-8")
        )
        stage3b_qc = json.loads(
            paths["Stage_3B_Split_Checks.json"].read_text(encoding="utf-8")
        )
        protocol = json.loads(
            paths["Learning_Protocol.json"].read_text(encoding="utf-8")
        )

        if stage3a_qc.get("overall_status") != "PASSED":
            raise RuntimeError("Stage 3A status is not PASSED.")
        if stage3b_qc.get("overall_status") != "PASSED":
            raise RuntimeError("Stage 3B status is not PASSED.")
        if protocol.get("protocol_version") != "3B-PROTOCOL-2.0":
            raise RuntimeError("Unexpected modeling protocol version.")

        # ------------------------------------------------------------
        # 2. Rebuild joined modeling table and verify split
        # ------------------------------------------------------------
        data = pd.read_csv(paths["Learning_AB_Data.csv"])
        split = pd.read_csv(paths["Learning_Data_Split.csv"])

        if len(data) != 3072:
            raise RuntimeError("Learning data must contain 3072 rows.")
        if len(split) != 512:
            raise RuntimeError("Split file must contain 512 Sampling Blocks.")
        if split["Sampling Block"].duplicated().any():
            raise RuntimeError("Duplicate Sampling Block in split file.")
        if set(split["Split"].unique()) != {"Development", "Internal Test"}:
            raise RuntimeError("Unexpected split labels.")

        joined = data.merge(
            split,
            on="Sampling Block",
            how="left",
            validate="many_to_one",
        )
        if joined["Split"].isna().any():
            raise RuntimeError("Unassigned rows after split merge.")

        split_checks = {}
        for policy in POLICIES:
            p = joined[joined["Policy"] == policy]
            dev = p[p["Split"] == "Development"]
            test = p[p["Split"] == "Internal Test"]
            dev_groups = set(dev["Sampling Block"].astype(int))
            test_groups = set(test["Sampling Block"].astype(int))
            overlap = len(dev_groups.intersection(test_groups))
            split_checks[policy] = {
                "development_rows": int(len(dev)),
                "internal_test_rows": int(len(test)),
                "development_blocks": int(len(dev_groups)),
                "internal_test_blocks": int(len(test_groups)),
                "block_overlap": overlap,
            }
            if len(dev) != 820 or len(test) != 204:
                raise RuntimeError(f"Split row counts failed for {policy}.")
            if len(dev_groups) != 410 or len(test_groups) != 102:
                raise RuntimeError(f"Split block counts failed for {policy}.")
            if overlap != 0:
                raise RuntimeError(f"Split block leakage detected for {policy}.")

        qc["checks"]["frozen_split_reverified"] = split_checks

        numeric = joined[PARAMETERS + TARGETS].to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise RuntimeError("Non-finite predictor/target values detected.")

        # ------------------------------------------------------------
        # 3. Development-only cross-validation
        # ------------------------------------------------------------
        candidate_rows = []
        fold_rows = []
        selection_manifest = {
            "phase": "Tree settings frozen before internal-test evaluation",
            "code_version": CODE_VERSION,
            "primary_metric": "MAE",
            "development_only": True,
            "cross_validation": "5-fold GroupKFold by Sampling Block",
            "selection_rule": (
                "One-standard-error rule within tree family; "
                "prefer smaller max_depth, then larger min_samples_leaf fraction"
            ),
            "problems": {},
        }

        # Store development-trained final estimators only AFTER selection is frozen.
        problem_cache = {}

        for policy in POLICIES:
            p = joined[joined["Policy"] == policy].copy()
            dev = p[p["Split"] == "Development"].reset_index(drop=True)

            X_dev = dev[PARAMETERS].astype(float)
            groups_dev = dev["Sampling Block"].astype(int)

            for target in TARGETS:
                y_dev = dev[target].astype(float)
                problem_key = f"{policy} || {target}"

                # Candidate 1: median constant benchmark.
                median_est = DummyRegressor(strategy="median")
                summary, folds = cv_candidate(
                    "Median Benchmark",
                    median_est,
                    X_dev,
                    y_dev,
                    groups_dev,
                    policy,
                    target,
                    {
                        "Max Depth": np.nan,
                        "Min Samples Leaf Fraction": np.nan,
                    },
                )
                candidate_rows.append(summary)
                fold_rows.extend(folds)

                # Candidate 2: standardized OLS linear regression.
                linear_est = make_linear()
                summary, folds = cv_candidate(
                    "Linear Regression",
                    linear_est,
                    X_dev,
                    y_dev,
                    groups_dev,
                    policy,
                    target,
                    {
                        "Max Depth": np.nan,
                        "Min Samples Leaf Fraction": np.nan,
                    },
                )
                candidate_rows.append(summary)
                fold_rows.extend(folds)

                # Candidates 3-8: shallow trees.
                tree_problem_summaries = []
                for depth in TREE_DEPTHS:
                    for min_leaf in TREE_MIN_LEAF_FRACTIONS:
                        tree_est = make_tree(depth, min_leaf)
                        summary, folds = cv_candidate(
                            "Regression Tree",
                            tree_est,
                            X_dev,
                            y_dev,
                            groups_dev,
                            policy,
                            target,
                            {
                                "Max Depth": depth,
                                "Min Samples Leaf Fraction": min_leaf,
                            },
                        )
                        candidate_rows.append(summary)
                        fold_rows.extend(folds)
                        tree_problem_summaries.append(summary)

                tree_df = pd.DataFrame(tree_problem_summaries)
                selected = select_tree_one_se(tree_df)
                selection_manifest["problems"][problem_key] = selected

                problem_cache[problem_key] = {
                    "policy": policy,
                    "target": target,
                    "X_dev": X_dev,
                    "y_dev": y_dev,
                    "groups_dev": groups_dev,
                    "selected_depth": selected["Selected Max Depth"],
                    "selected_min_leaf": selected[
                        "Selected Min Samples Leaf Fraction"
                    ],
                }

        cv_summary = pd.DataFrame(candidate_rows)
        cv_folds = pd.DataFrame(fold_rows)

        # Expected 8 candidates/problem × 12 problems.
        if len(cv_summary) != 96:
            raise RuntimeError(
                f"Expected 96 candidate summaries, found {len(cv_summary)}."
            )
        if len(cv_folds) != 96 * N_FOLDS:
            raise RuntimeError(
                f"Expected {96*N_FOLDS} CV-fold rows, found {len(cv_folds)}."
            )
        if int(cv_folds["Block Overlap"].sum()) != 0:
            raise RuntimeError("Group leakage detected in development CV.")

        cv_summary.to_csv(cv_summary_path, index=False)
        cv_folds.to_csv(cv_fold_path, index=False)

        # ------------------------------------------------------------
        # 4. FREEZE selected tree settings BEFORE touching test targets
        # ------------------------------------------------------------
        dump_json(selection_manifest, tree_selection_path)
        selection_manifest_hash = sha256_file(tree_selection_path)

        qc["checks"]["tree_settings_frozen_before_internal_test"] = {
            "passed": True,
            "selection_manifest_file": tree_selection_path.name,
            "selection_manifest_sha256": selection_manifest_hash,
            "problems": len(selection_manifest["problems"]),
            "internal_test_used_for_tree_tuning": False,
        }

        # ------------------------------------------------------------
        # 5. One-time internal-test evaluation
        # ------------------------------------------------------------
        perf_rows = []
        prediction_rows = []
        coefficient_rows = []
        model_hashes = {}

        for policy in POLICIES:
            p = joined[joined["Policy"] == policy].copy()
            dev = p[p["Split"] == "Development"].reset_index(drop=True)
            test = p[p["Split"] == "Internal Test"].reset_index(drop=True)

            X_dev = dev[PARAMETERS].astype(float)
            X_test = test[PARAMETERS].astype(float)

            for target in TARGETS:
                y_dev = dev[target].astype(float)
                y_test = test[target].astype(float)
                problem_key = f"{policy} || {target}"
                info = problem_cache[problem_key]

                estimators = {
                    "Median Benchmark": DummyRegressor(strategy="median"),
                    "Linear Regression": make_linear(),
                    "Regression Tree": make_tree(
                        int(info["selected_depth"]),
                        float(info["selected_min_leaf"]),
                    ),
                }

                fitted = {}
                predictions = {}

                for model_name, est in estimators.items():
                    est.fit(X_dev, y_dev)
                    pred = np.asarray(est.predict(X_test), dtype=float)
                    fitted[model_name] = est
                    predictions[model_name] = pred

                    m = metrics(y_test.to_numpy(dtype=float), pred)
                    perf_rows.append(
                        {
                            "Policy": policy,
                            "Target": target,
                            "Model": model_name,
                            "Development Rows": int(len(dev)),
                            "Internal Test Rows": int(len(test)),
                            "Selected Tree Max Depth": (
                                int(info["selected_depth"])
                                if model_name == "Regression Tree"
                                else np.nan
                            ),
                            "Selected Tree Min Leaf Fraction": (
                                float(info["selected_min_leaf"])
                                if model_name == "Regression Tree"
                                else np.nan
                            ),
                            **m,
                        }
                    )

                # Row-level test predictions, keeping the three models side-by-side.
                for i in range(len(test)):
                    prediction_rows.append(
                        {
                            "Policy": policy,
                            "Target": target,
                            "Sampling Block": int(test.at[i, "Sampling Block"]),
                            "Independent Vector": test.at[i, "Independent Vector"],
                            "Global Simulation": int(test.at[i, "Global Simulation"]),
                            "Actual": float(y_test.iloc[i]),
                            "Median Benchmark Prediction": float(
                                predictions["Median Benchmark"][i]
                            ),
                            "Linear Regression Prediction": float(
                                predictions["Linear Regression"][i]
                            ),
                            "Regression Tree Prediction": float(
                                predictions["Regression Tree"][i]
                            ),
                        }
                    )

                # Linear coefficients in standardized and raw predictor units.
                linear_pipe = fitted["Linear Regression"]
                scaler = linear_pipe.named_steps["scaler"]
                linear = linear_pipe.named_steps["linear"]
                standardized_coefs = np.asarray(linear.coef_, dtype=float)
                raw_coefs = standardized_coefs / np.asarray(
                    scaler.scale_, dtype=float
                )
                raw_intercept = float(
                    linear.intercept_
                    - np.sum(
                        standardized_coefs
                        * np.asarray(scaler.mean_, dtype=float)
                        / np.asarray(scaler.scale_, dtype=float)
                    )
                )

                for j, param in enumerate(PARAMETERS):
                    coefficient_rows.append(
                        {
                            "Policy": policy,
                            "Target": target,
                            "Predictor": param,
                            "Standardized Coefficient": float(
                                standardized_coefs[j]
                            ),
                            "Raw Scale Coefficient": float(raw_coefs[j]),
                            "Raw Scale Intercept": raw_intercept,
                            "Predictor Development Mean": float(
                                scaler.mean_[j]
                            ),
                            "Predictor Development SD": float(
                                scaler.scale_[j]
                            ),
                        }
                    )

                # Save only the two interpretable fitted models.
                for model_name in ["Linear Regression", "Regression Tree"]:
                    slug = safe_slug(f"{policy}__{target}__{model_name}")
                    model_path = model_dir / f"{slug}.joblib"
                    joblib.dump(fitted[model_name], model_path)
                    model_hashes[model_path.name] = {
                        "size_bytes": model_path.stat().st_size,
                        "sha256": sha256_file(model_path),
                    }

        performance = pd.DataFrame(perf_rows)
        predictions = pd.DataFrame(prediction_rows)
        coefficients = pd.DataFrame(coefficient_rows)

        if len(performance) != 36:
            raise RuntimeError(
                f"Expected 36 internal-test performance rows, found {len(performance)}."
            )
        if len(predictions) != 12 * 204:
            raise RuntimeError(
                f"Expected {12*204} prediction rows, found {len(predictions)}."
            )
        if len(coefficients) != 12 * 6:
            raise RuntimeError(
                f"Expected {12*6} coefficient rows, found {len(coefficients)}."
            )

        if not np.isfinite(
            performance[["MAE", "RMSE", "R2", "Median Absolute Error"]].to_numpy()
        ).all():
            raise RuntimeError("Non-finite internal-test performance metric.")

        performance.to_csv(perf_path, index=False)
        predictions.to_csv(pred_path, index=False)
        coefficients.to_csv(coef_path, index=False)

        qc["checks"]["modeling_summary"] = {
            "problems_evaluated": 12,
            "development_rows_per_problem": 820,
            "internal_test_rows_per_problem": 204,
            "candidate_models_per_problem": 8,
            "development_cv_folds": N_FOLDS,
            "development_cv_group_variable": "Sampling Block",
            "tree_settings_selected_before_internal_test": True,
            "internal_test_used_for_selection_or_tuning": False,
            "models_evaluated_on_internal_test_per_problem": [
                "Median Benchmark",
                "Linear Regression",
                "Regression Tree",
            ],
            "single_model_family_winner_declared": False,
            "saved_interpretable_models": len(model_hashes),
        }

        # ------------------------------------------------------------
        # 6. Report + output fingerprints
        # ------------------------------------------------------------
        report = f"""فاز 3C — آموزش مدل‌های قابل‌تفسیر و ارزیابی داخلی
===================================================

وضعیت: PASSED
نسخه کد: {CODE_VERSION}

این مرحله برای 12 مسئله مستقل اجرا شد:
3 Policy × 4 Target.

Development:
- 410 Sampling Block
- 820 ردیف برای هر مسئله
- 5-fold GroupKFold بر اساس Sampling Block
- هیچ Block بین Train/Validation یک Fold مشترک نبود.

Candidateها برای هر مسئله:
1) Median Benchmark
2) Linear Regression
3-8) شش Regression Tree کم‌عمق
   depth = 1, 2, 3
   min_samples_leaf fraction = 0.05, 0.10

انتخاب Tree:
- فقط با Development
- معیار اصلی MAE
- one-standard-error rule
- ترجیح مدل ساده‌تر: depth کمتر، سپس min leaf بزرگ‌تر

قبل از مشاهده/ارزیابی Internal Test:
- تنظیم نهایی Tree هر 12 مسئله در
  Selected_Tree_Settings_Before_Internal_Test.json
  فریز شد.
- SHA-256 این manifest:
  {selection_manifest_hash}

Internal Test:
- 102 Sampling Block
- 204 ردیف برای هر مسئله
- فقط یک بار برای ارزیابی نهایی داخلی استفاده شد.
- Median، Linear و Tree منتخب گزارش شدند.
- هیچ winner بین Linear و Tree در این مرحله اعلام نشده است.

خروجی‌های اصلی:
- Learning_Candidate_CV_Performance.csv
- Learning_CV_Fold_Performance.csv
- Selected_Tree_Settings_Before_Internal_Test.json
- Learning_Model_Performance.csv
- Learning_Test_Predictions.csv
- Linear_Coefficients.csv
- Models/*.joblib
- Stage_3C_Model_Checks.json
"""

        report_path.write_text(report, encoding="utf-8")

        outputs = {}
        for p in [
            cv_summary_path,
            cv_fold_path,
            tree_selection_path,
            perf_path,
            pred_path,
            coef_path,
            report_path,
            Path(__file__),
        ]:
            outputs[p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        outputs["Models"] = model_hashes
        qc["outputs"] = outputs

        qc["overall_status"] = "PASSED"
        dump_json(qc, qc_path)

        print("=" * 72)
        print("PHASE 3C COMPLETE")
        print("=" * 72)
        print("Overall QC status: PASSED")
        print("Problems: 12")
        print("Candidates per problem: 8")
        print("Development rows per problem: 820")
        print("Internal-test rows per problem: 204")
        print("Development CV: 5-fold GroupKFold")
        print("CV block overlap: 0")
        print("Tree tuning used internal test: NO")
        print("Tree settings frozen before internal test: YES")
        print("Models evaluated per problem: Median + Linear + Selected Tree")
        print("Single family winner declared: NO")
        print(f"Output folder: {out_dir}")

    except Exception as exc:
        qc["overall_status"] = "FAILED"
        qc["fatal_error"] = repr(exc)
        dump_json(qc, qc_path)
        print("PHASE 3C FAILED")
        print(repr(exc))
        raise


if __name__ == "__main__":
    main()
