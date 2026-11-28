#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 3E — Fresh External Validation Design
Code version: 3E.2.0-REBUILD

PURPOSE
-------
Create a completely new, outcome-blind, pre-simulation validation design
AFTER Phase 3D has been frozen.

This script:
1) verifies the frozen Phase 3C/3D artifacts and 24 saved models,
2) generates 512 NEW scrambled Sobol points in the six uncertainty dimensions,
3) confirms no overlap with any of the original 4096 Phase-2 design vectors,
4) writes the exact 512-row Vensim sample matrix,
5) freezes Linear + Tree predictions BEFORE any new Vensim output exists,
6) maps every Tree prediction to the already-frozen Phase-3D rule IDs,
7) writes a freeze manifest for the later external validation stage.

IMPORTANT
---------
- This is NOT a new sensitivity-index design.
- This stage does NOT read any new Vensim validation output.
- Models are NOT refit, retrained, or retuned.
- Rules are NOT changed.
- The previous external-validation seed 20260922 is deliberately NOT reused.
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
import scipy
from scipy.spatial import cKDTree
from scipy.stats import qmc

CODE_VERSION = "3E.2.0-REBUILD"

# ---------------------------------------------------------------------
# Fresh validation design
# ---------------------------------------------------------------------
VALIDATION_SEED = 20261001
PROHIBITED_OLD_VALIDATION_SEED = 20260922
SOBOL_POWER = 9
N_VALIDATION = 2 ** SOBOL_POWER  # 512
DIMENSION = 6
DUPLICATE_TOL_NORMALIZED = 1e-12

PARAMETERS = [
    "Substitution Erosion Rate",
    "Capability Recovery Time",
    "Knowledge Lifetime",
    "Shortcut Evaluation Effort",
    "Innovation Maintenance Load",
    "Knowledge Capacity Gain",
]

BOUNDS = {
    "Substitution Erosion Rate": (0.4, 1.0),
    "Capability Recovery Time": (0.25, 0.75),
    "Knowledge Lifetime": (0.25, 0.75),
    "Shortcut Evaluation Effort": (0.2, 0.5),
    "Innovation Maintenance Load": (0.25, 0.75),
    "Knowledge Capacity Gain": (0.25, 0.75),
}

POLICIES = [
    "Policy_Adaptive_Admission_Control",
    "Policy_Protected_Evaluation",
    "Policy_Additional_Training_Time",
]

TARGETS = [
    "Target | UCP Time Average Improvement",
    "Target | HCEC Month 60 Improvement",
    "Target | VOKB Month 60 Improvement",
    "Target | AIP Month 60 Improvement",
]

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

# Frozen hashes from the CURRENT rebuilt pipeline only.
EXPECTED_HASHES = {
    "Policy_Paired_Comparisons.csv":
        "398ec38e4f26b4ac91e684ccb5383fcc669e2201cb802efea13ff43af3a3f6ee",
    "Stage_3C_Model_Checks.json":
        "b76049d39339038b4eeea1ae73696cb73b9e72bc6ebdaad14ab1bd1002a12734",
    "Model_Performance_Comparison.csv":
        "5ac82e6b04e75ba18a7a8a67bc9fb34052c1fcf6779270e58c282f867f770aa6",
    "Linear_Effect_Summary.csv":
        "3defca241263e45fc82b7669dde703f39ed4d1a78f6d2dfa98134ddb5fdfb5fd",
    "Tree_Conditional_Rules.csv":
        "83de0826b7036cc5d28bfaa9b5bae596b77c69aa7600685a154d91a506730a29",
    "Rule_Cross_Outcome_Context.csv":
        "9a5844e7a40f36ec7187fd0eb4183a48e42f4c4130d4f4a2648d00fee5588e80",
    "Model_Stability_Summary.csv":
        "6ebd27232793f299bc02a9026c244e1761eef8df0fd7f7ec314b8c946964a584",
}

EXPECTED_STAGE3D_VERSION = "3D.3.0-REBUILD"
EXPECTED_STAGE3C_VERSION = "3C.2.0-REBUILD"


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


def model_filename(policy: str, target: str, family: str) -> str:
    return f"{POLICY_SLUG[policy]}_{TARGET_SLUG[target]}_{family}.joblib"


def normalize_matrix(x: np.ndarray) -> np.ndarray:
    lo = np.array([BOUNDS[p][0] for p in PARAMETERS], dtype=float)
    hi = np.array([BOUNDS[p][1] for p in PARAMETERS], dtype=float)
    return (np.asarray(x, dtype=float) - lo) / (hi - lo)


def write_tab_exact(df: pd.DataFrame, path: Path) -> None:
    """
    Write a Vensim-friendly tab-delimited parameter matrix.
    17 significant digits are used for IEEE-754 round-trip precision.
    """
    df.to_csv(
        path,
        sep="\t",
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )


def feature_list_from_model(model) -> list[str] | None:
    names = getattr(model, "feature_names_in_", None)
    if names is None and hasattr(model, "named_steps"):
        names = getattr(model, "feature_names_in_", None)
    if names is None:
        return None
    return [str(x) for x in names]


def main() -> None:
    if VALIDATION_SEED == PROHIBITED_OLD_VALIDATION_SEED:
        raise RuntimeError("Fresh validation seed accidentally equals the prohibited old seed.")

    stage_dir = Path(__file__).resolve().parent
    root = stage_dir.parent

    # Current rebuilt pipeline folders.
    stage3a_input = root / "02_Data_Audit"
    stage3c_results = root / "04_Model_Training" / "Stage_3C_Results"
    model_dir = stage3c_results / "Models"
    stage3d_results = root / "05_Interpretation" / "Stage_3D_Results"

    out_dir = stage_dir / "Stage_3E_Results"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples_path = out_dir / "Fresh_Validation_Samples.tab"
    runmap_path = out_dir / "Fresh_Validation_Run_Map.csv"
    pred_path = out_dir / "Fresh_Validation_Predictions_Before_Simulation.csv"
    rulecov_path = out_dir / "Fresh_Validation_Rule_Coverage_Before_Simulation.csv"
    design_path = out_dir / "Fresh_Validation_Design.json"
    manifest_path = out_dir / "Validation_Freeze_Manifest.json"
    instructions_path = out_dir / "Vensim_Validation_Instructions_FA.txt"
    checks_path = out_dir / "Stage_3E_Design_Checks.json"

    inputs = {
        "Policy_Paired_Comparisons.csv":
            stage3a_input / "Policy_Paired_Comparisons.csv",
        "Stage_3C_Model_Checks.json":
            stage3c_results / "Stage_3C_Model_Checks.json",
        "Stage_3D_Interpretation_Checks.json":
            stage3d_results / "Stage_3D_Interpretation_Checks.json",
        "Model_Performance_Comparison.csv":
            stage3d_results / "Model_Performance_Comparison.csv",
        "Linear_Effect_Summary.csv":
            stage3d_results / "Linear_Effect_Summary.csv",
        "Tree_Conditional_Rules.csv":
            stage3d_results / "Tree_Conditional_Rules.csv",
        "Rule_Cross_Outcome_Context.csv":
            stage3d_results / "Rule_Cross_Outcome_Context.csv",
        "Model_Stability_Summary.csv":
            stage3d_results / "Model_Stability_Summary.csv",
    }

    qc = {
        "phase": "Phase 3E — Fresh external validation design and pre-simulation freeze",
        "code_version": CODE_VERSION,
        "overall_status": "IN_PROGRESS",
        "fatal_error": None,
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
        "design": {
            "generator": "scipy.stats.qmc.Sobol",
            "dimension": DIMENSION,
            "scramble": True,
            "seed": VALIDATION_SEED,
            "prohibited_previous_external_validation_seed": PROHIBITED_OLD_VALIDATION_SEED,
            "sample_size": N_VALIDATION,
            "generation_method": f"random_base2(m={SOBOL_POWER})",
            "purpose": (
                "Fresh external prediction/rule validation; "
                "NOT a Saltelli/Sobol sensitivity-index design"
            ),
            "parameter_ranges": {
                p: {"lower": BOUNDS[p][0], "upper": BOUNDS[p][1]}
                for p in PARAMETERS
            },
        },
        "inputs": {},
        "checks": {},
    }

    try:
        # ============================================================
        # 1. Verify frozen inputs
        # ============================================================
        for name, path in inputs.items():
            if not path.exists():
                raise FileNotFoundError(f"Required frozen input not found: {path}")

            h = sha256_file(path)
            rec = {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": h,
            }
            if name in EXPECTED_HASHES:
                rec["expected_sha256"] = EXPECTED_HASHES[name]
                rec["hash_match"] = (h == EXPECTED_HASHES[name])
                if not rec["hash_match"]:
                    raise RuntimeError(f"Frozen input hash mismatch: {name}")
            qc["inputs"][name] = rec

        stage3c_qc = json.loads(
            inputs["Stage_3C_Model_Checks.json"].read_text(encoding="utf-8")
        )
        if stage3c_qc.get("overall_status") != "PASSED":
            raise RuntimeError("Stage 3C QC is not PASSED.")
        if stage3c_qc.get("code_version") != EXPECTED_STAGE3C_VERSION:
            raise RuntimeError(
                f"Unexpected Stage 3C version: {stage3c_qc.get('code_version')}"
            )

        stage3d_qc = json.loads(
            inputs["Stage_3D_Interpretation_Checks.json"].read_text(encoding="utf-8")
        )
        if stage3d_qc.get("overall_status") != "PASSED":
            raise RuntimeError("Stage 3D QC is not PASSED.")
        if stage3d_qc.get("code_version") != EXPECTED_STAGE3D_VERSION:
            raise RuntimeError(
                f"Unexpected Stage 3D version: {stage3d_qc.get('code_version')}"
            )
        if stage3d_qc["checks"]["interpretation_summary"]["tree_rule_rows"] != 90:
            raise RuntimeError("Expected exactly 90 frozen Phase-3D tree rules.")

        # Verify 24 frozen model files using the hashes in frozen Stage 3C QC.
        model_manifest = stage3c_qc["outputs"]["Models"]
        if len(model_manifest) != 24:
            raise RuntimeError("Expected exactly 24 frozen Stage-3C model files.")

        model_objects = {}
        feature_failures = []
        for policy in POLICIES:
            for target in TARGETS:
                for family_key, family_label in [
                    ("Linear_Regression", "Linear Regression"),
                    ("Regression_Tree", "Regression Tree"),
                ]:
                    filename = model_filename(policy, target, family_key)
                    if filename not in model_manifest:
                        raise RuntimeError(
                            f"Model missing from Stage-3C manifest: {filename}"
                        )

                    path = model_dir / filename
                    if not path.exists():
                        raise FileNotFoundError(f"Frozen model file not found: {path}")

                    meta = model_manifest[filename]
                    if path.stat().st_size != int(meta["size_bytes"]):
                        raise RuntimeError(f"Frozen model size mismatch: {filename}")
                    if sha256_file(path) != meta["sha256"]:
                        raise RuntimeError(f"Frozen model hash mismatch: {filename}")

                    model = joblib.load(path)
                    names = feature_list_from_model(model)
                    if names is not None and names != PARAMETERS:
                        feature_failures.append({
                            "model": filename,
                            "feature_names": names,
                        })
                    model_objects[(policy, target, family_label)] = model

        if feature_failures:
            raise RuntimeError(
                "Frozen model feature-list mismatch: "
                + json.dumps(feature_failures[:3], ensure_ascii=False)
            )

        qc["checks"]["frozen_models"] = {
            "linear_models_loaded": 12,
            "tree_models_loaded": 12,
            "all_24_model_hashes_match_stage3c_qc": True,
            "all_available_feature_lists_exact": True,
            "models_refit_or_retuned": False,
            "passed": True,
        }

        # ============================================================
        # 2. Reconstruct the original 4096-vector design from Phase 2
        # ============================================================
        paired = pd.read_csv(inputs["Policy_Paired_Comparisons.csv"])
        required_paired = ["Policy", "Global Simulation", *PARAMETERS]
        missing = [c for c in required_paired if c not in paired.columns]
        if missing:
            raise RuntimeError(f"Paired table missing columns: {missing}")

        reference_policy = POLICIES[0]
        old = (
            paired[paired["Policy"] == reference_policy]
            .sort_values("Global Simulation")
            .reset_index(drop=True)
        )
        if len(old) != 4096:
            raise RuntimeError(
                f"Expected 4096 original rows for reference policy, found {len(old)}."
            )
        if old["Global Simulation"].astype(int).tolist() != list(range(1, 4097)):
            raise RuntimeError("Original Global Simulation sequence is not 1..4096.")

        old_x = old[PARAMETERS].to_numpy(dtype=float)
        if not np.isfinite(old_x).all():
            raise RuntimeError("Original design contains non-finite parameter values.")

        # Confirm all three policies used the exact same original parameter vectors.
        policy_vector_checks = {}
        for policy in POLICIES[1:]:
            p = (
                paired[paired["Policy"] == policy]
                .sort_values("Global Simulation")
                .reset_index(drop=True)
            )
            if len(p) != 4096:
                raise RuntimeError(f"{policy}: expected 4096 rows.")
            diff = np.abs(p[PARAMETERS].to_numpy(float) - old_x)
            policy_vector_checks[policy] = float(diff.max())
            if float(diff.max()) != 0.0:
                raise RuntimeError(
                    f"{policy}: Phase-2 parameter vectors differ from reference policy."
                )

        # ============================================================
        # 3. Generate the NEW 512-point scrambled Sobol design
        # ============================================================
        sampler = qmc.Sobol(
            d=DIMENSION,
            scramble=True,
            seed=VALIDATION_SEED,
        )
        unit = sampler.random_base2(m=SOBOL_POWER)

        lower = np.array([BOUNDS[p][0] for p in PARAMETERS], dtype=float)
        upper = np.array([BOUNDS[p][1] for p in PARAMETERS], dtype=float)
        x_new = qmc.scale(unit, lower, upper)

        if x_new.shape != (N_VALIDATION, DIMENSION):
            raise RuntimeError(f"Unexpected validation matrix shape: {x_new.shape}")
        if not np.isfinite(x_new).all():
            raise RuntimeError("New validation design contains non-finite values.")

        for j, p in enumerate(PARAMETERS):
            lo, hi = BOUNDS[p]
            if np.any(x_new[:, j] < lo) or np.any(x_new[:, j] > hi):
                raise RuntimeError(f"New validation values outside range for {p}.")

        unique_count = np.unique(x_new, axis=0).shape[0]
        if unique_count != N_VALIDATION:
            raise RuntimeError(
                f"New validation design is not unique: {unique_count}/{N_VALIDATION}"
            )

        # Compare in normalized [0,1]^6 space to all original 4096 vectors.
        old_norm = normalize_matrix(old_x)
        new_norm = normalize_matrix(x_new)

        old_tree = cKDTree(old_norm)
        nearest_dist, nearest_idx = old_tree.query(new_norm, k=1)

        overlap_mask = nearest_dist <= DUPLICATE_TOL_NORMALIZED
        overlap_count = int(np.sum(overlap_mask))
        if overlap_count != 0:
            raise RuntimeError(
                f"Fresh design overlaps original design at {overlap_count} point(s)."
            )

        # Also evaluate within-new-design nearest-neighbor spacing.
        new_tree = cKDTree(new_norm)
        new_nn_dist, _ = new_tree.query(new_norm, k=2)
        within_new_nn = new_nn_dist[:, 1]

        qc["checks"]["new_design"] = {
            "rows": N_VALIDATION,
            "unique_parameter_vectors": unique_count,
            "old_design_rows_compared": 4096,
            "old_design_overlap_count": overlap_count,
            "normalized_duplicate_tolerance": DUPLICATE_TOL_NORMALIZED,
            "minimum_normalized_nearest_neighbor_distance_to_old_design":
                float(np.min(nearest_dist)),
            "median_normalized_nearest_neighbor_distance_to_old_design":
                float(np.median(nearest_dist)),
            "minimum_normalized_nearest_neighbor_distance_within_new_design":
                float(np.min(within_new_nn)),
            "median_normalized_nearest_neighbor_distance_within_new_design":
                float(np.median(within_new_nn)),
            "same_original_vectors_across_all_policies":
                all(v == 0.0 for v in policy_vector_checks.values()),
            "prior_external_validation_seed_reused": False,
            "passed": True,
        }

        # ============================================================
        # 4. Write sample matrix and verify numerical round-trip
        # ============================================================
        samples = pd.DataFrame(x_new, columns=PARAMETERS)
        write_tab_exact(samples, samples_path)

        reloaded = pd.read_csv(samples_path, sep="\t")
        if list(reloaded.columns) != PARAMETERS:
            raise RuntimeError("Validation .tab header/order changed after write/read.")

        rt = np.abs(reloaded[PARAMETERS].to_numpy(float) - x_new)
        max_rt = float(rt.max())
        if max_rt > 1e-15:
            raise RuntimeError(
                f"Validation sample round-trip precision failed: max diff={max_rt}"
            )

        qc["checks"]["sample_file_roundtrip"] = {
            "rows": int(len(reloaded)),
            "columns": int(len(reloaded.columns)),
            "header_order_exact": True,
            "maximum_absolute_difference": max_rt,
            "absolute_tolerance": 1e-15,
            "numerically_preserved_to_machine_precision": True,
            "passed": True,
        }

        # Human-readable run map.
        runmap = samples.copy()
        runmap.insert(0, "Validation Run", np.arange(1, N_VALIDATION + 1))
        runmap.to_csv(runmap_path, index=False, float_format="%.17g")

        # ============================================================
        # 5. Freeze predictions BEFORE any new Vensim results
        # ============================================================
        rules = pd.read_csv(inputs["Tree_Conditional_Rules.csv"])
        required_rule_cols = [
            "Rule ID",
            "Policy",
            "Target",
            "Leaf Node ID",
            "Rule Full Precision",
            "Rule Readable",
        ]
        missing = [c for c in required_rule_cols if c not in rules.columns]
        if missing:
            raise RuntimeError(f"Frozen rule file missing columns: {missing}")

        if len(rules) != 90:
            raise RuntimeError(f"Expected 90 frozen rules, found {len(rules)}.")
        if rules["Rule ID"].duplicated().any():
            raise RuntimeError("Duplicate frozen Rule ID detected.")

        rule_lookup = {
            (row["Policy"], row["Target"], int(row["Leaf Node ID"])): {
                "Rule ID": row["Rule ID"],
                "Rule Full Precision": row["Rule Full Precision"],
                "Rule Readable": row["Rule Readable"],
            }
            for _, row in rules.iterrows()
        }

        X_new = samples[PARAMETERS]
        pred_rows = []
        coverage_counts = {}

        for policy in POLICIES:
            for target in TARGETS:
                linear = model_objects[(policy, target, "Linear Regression")]
                tree = model_objects[(policy, target, "Regression Tree")]

                linear_pred = np.asarray(linear.predict(X_new), dtype=float)
                tree_pred = np.asarray(tree.predict(X_new), dtype=float)
                leaf_ids = np.asarray(tree.apply(X_new), dtype=int)

                if not (
                    np.isfinite(linear_pred).all()
                    and np.isfinite(tree_pred).all()
                ):
                    raise RuntimeError(
                        f"Non-finite frozen-model prediction: {policy} / {target}"
                    )

                for i in range(N_VALIDATION):
                    key = (policy, target, int(leaf_ids[i]))
                    if key not in rule_lookup:
                        raise RuntimeError(
                            f"Tree leaf has no frozen Phase-3D Rule ID: {key}"
                        )

                    rr = rule_lookup[key]
                    cov_key = (policy, target, rr["Rule ID"])
                    coverage_counts[cov_key] = coverage_counts.get(cov_key, 0) + 1

                    rec = {
                        "Validation Run": i + 1,
                        "Policy": policy,
                        "Target": target,
                    }
                    for p in PARAMETERS:
                        rec[p] = float(samples.at[i, p])
                    rec.update({
                        "Linear Prediction Before Simulation":
                            float(linear_pred[i]),
                        "Tree Prediction Before Simulation":
                            float(tree_pred[i]),
                        "Tree Leaf Node ID": int(leaf_ids[i]),
                        "Tree Rule ID": rr["Rule ID"],
                        "Tree Rule Full Precision": rr["Rule Full Precision"],
                        "Tree Rule Readable": rr["Rule Readable"],
                    })
                    pred_rows.append(rec)

        predictions = pd.DataFrame(pred_rows)
        expected_pred_rows = N_VALIDATION * len(POLICIES) * len(TARGETS)
        if len(predictions) != expected_pred_rows:
            raise RuntimeError(
                f"Prediction freeze rows mismatch: {len(predictions)} "
                f"!= {expected_pred_rows}"
            )
        predictions.to_csv(pred_path, index=False, float_format="%.17g")

        # ============================================================
        # 6. Pre-simulation rule-coverage table
        # ============================================================
        rulecov_rows = []
        for _, r in rules.iterrows():
            key = (r["Policy"], r["Target"], r["Rule ID"])
            n = int(coverage_counts.get(key, 0))
            rulecov_rows.append({
                "Rule ID": r["Rule ID"],
                "Policy": r["Policy"],
                "Target": r["Target"],
                "Leaf Node ID": int(r["Leaf Node ID"]),
                "Rule Readable": r["Rule Readable"],
                "Validation N Before Simulation": n,
                "Validation Coverage Percent Before Simulation":
                    100.0 * n / N_VALIDATION,
                "Development N": int(r["Development N"]),
                "Internal Test N": int(r["Internal Test N"]),
            })

        rulecov = pd.DataFrame(rulecov_rows)
        rulecov.to_csv(rulecov_path, index=False)

        represented_rules = int((rulecov["Validation N Before Simulation"] > 0).sum())
        unrepresented_rules = int((rulecov["Validation N Before Simulation"] == 0).sum())
        min_rule_n = int(rulecov["Validation N Before Simulation"].min())

        # We do not alter the sample based on outcomes; at this point no new Vensim
        # output exists. Rule coverage is diagnostic only.
        qc["checks"]["pre_simulation_freeze"] = {
            "predictions_rows": int(len(predictions)),
            "validation_runs": N_VALIDATION,
            "policy_outcome_problems": 12,
            "rows_per_problem": N_VALIDATION,
            "all_tree_predictions_mapped_to_existing_rule_ids": True,
            "frozen_rules_total": int(len(rules)),
            "frozen_rules_represented_by_new_design": represented_rules,
            "frozen_rules_not_represented_by_new_design": unrepresented_rules,
            "minimum_validation_points_per_frozen_rule": min_rule_n,
            "prediction_file_written_before_new_vensim_results": True,
            "new_vensim_results_read_by_this_script": False,
            "models_refit_or_retuned": False,
            "rules_changed": False,
            "passed": True,
        }

        # ============================================================
        # 7. Design metadata
        # ============================================================
        design = {
            "phase": "Phase 3E — Fresh external validation design",
            "code_version": CODE_VERSION,
            "freeze_timing": (
                "Generated after Stage 3D freeze and before any fresh Vensim "
                "external-validation output is read."
            ),
            "generator": {
                "type": "scrambled Sobol low-discrepancy sequence",
                "implementation": "scipy.stats.qmc.Sobol",
                "dimension": DIMENSION,
                "scramble": True,
                "seed": VALIDATION_SEED,
                "sample_size": N_VALIDATION,
                "generation_method": f"random_base2(m={SOBOL_POWER})",
                "old_external_validation_seed_explicitly_excluded":
                    PROHIBITED_OLD_VALIDATION_SEED,
            },
            "purpose": (
                "Out-of-design external validation of frozen Linear Regression "
                "predictions, frozen shallow Regression Tree predictions, and "
                "frozen tree conditional rules."
            ),
            "not_for": [
                "Sobol sensitivity-index estimation",
                "model retraining",
                "hyperparameter retuning",
                "rule modification",
            ],
            "parameter_order": PARAMETERS,
            "parameter_ranges": {
                p: {
                    "lower": BOUNDS[p][0],
                    "upper": BOUNDS[p][1],
                    "distributional_design_assumption": "Uniform design range",
                }
                for p in PARAMETERS
            },
            "planned_vensim_evaluations": {
                "parameter_vectors": N_VALIDATION,
                "statuses": [
                    "Base",
                    "Adaptive Admission Control",
                    "Protected Evaluation",
                    "Additional Training Time",
                ],
                "runs_per_status": N_VALIDATION,
                "total_new_vensim_runs": N_VALIDATION * 4,
                "same_parameter_vectors_used_for_all_statuses": True,
            },
            "target_convention": {
                "UCP Time Average Improvement": "Base - Policy",
                "HCEC Month 60 Improvement": "Policy - Base",
                "VOKB Month 60 Improvement": "Policy - Base",
                "AIP Month 60 Improvement": "Policy - Base",
                "positive_means": "Policy improvement vs Base",
            },
            "external_evaluation_plan": {
                "predictive_metrics": [
                    "MAE",
                    "RMSE",
                    "R-squared",
                    "Median Absolute Error",
                ],
                "rule_validation": (
                    "Compare actual Vensim outcomes inside each pre-frozen "
                    "Tree Rule ID with the rule's pre-simulation prediction "
                    "and directional behavior."
                ),
                "no_retraining_after_external_results": True,
                "no_retuning_after_external_results": True,
                "no_rule_editing_after_external_results": True,
            },
        }
        dump_json(design, design_path)

        # ============================================================
        # 8. Vensim instructions (no invented control-file syntax)
        # ============================================================
        instructions = f"""فاز 3E — دستور اجرای Validation در Vensim
================================================

این مرحله فقط طراحی و Freeze مجموعه Validation را انجام داده است.
هنوز هیچ خروجی جدید Vensim نباید وارد تحلیل شده باشد.

فایل اصلی ورودی:
Fresh_Validation_Samples.tab

مشخصات:
- 512 ردیف
- 6 پارامتر
- ترتیب پارامترها دقیقاً مطابق مراحل قبلی
- Seed جدید: {VALIDATION_SEED}
- Seed قدیمی {PROHIBITED_OLD_VALIDATION_SEED} استفاده نشده است.
- این Sample با 4096 بردار طراحی قبلی overlap ندارد.

در Vensim همان روش Fixed Sample / Sensitivity Sample که در Phase 1 و Phase 2
برای وارد کردن فایل نمونه استفاده شد به کار رود. ساختار مدل و معادلات تغییر نکند.

همین فایل 512 ردیفی باید بدون تغییر برای چهار Status اجرا شود:

1) Base
2) Adaptive Admission Control
3) Protected Evaluation
4) Additional Training Time

بنابراین:
512 × 4 = 2048 شبیه‌سازی جدید

قوانین مهم:
- ترتیب 512 Run در هر چهار Status باید یکسان باشد.
- پارامترهای هر Run باید دقیقاً با همان ردیف Fresh_Validation_Samples.tab منطبق باشند.
- هیچ مدل Machine Learning دوباره Train یا Tune نشود.
- Tree Ruleها تغییر نکنند.
- فایل Fresh_Validation_Predictions_Before_Simulation.csv قبل از دیدن نتایج Vensim Freeze شده است.

برای خروجی Vensim همان چهار Stock مورد استفاده در Phase 2 لازم است:
- Unresolved Candidate Pool
- Human Cognitive Evaluation Capability
- Validated Organizational Knowledge Base
- Active Innovation Portfolio

برای Validation نهایی:
- UCP: Time Average روی 0 تا 60 ماه
- HCEC: مقدار ماه 60
- VOKB: مقدار ماه 60
- AIP: مقدار ماه 60

نام پیشنهادی فایل‌های خروجی:
FreshValidation_Base.tab
FreshValidation_Adaptive.tab
FreshValidation_Protected.tab
FreshValidation_Additional.tab

بعد از تولید این چهار فایل، آنها در Stage 3F با Freeze Manifest کنترل خواهند شد.
"""
        instructions_path.write_text(instructions, encoding="utf-8")

        # ============================================================
        # 9. Freeze manifest BEFORE future Vensim outputs
        # ============================================================
        freeze_files = [
            samples_path,
            runmap_path,
            pred_path,
            rulecov_path,
            design_path,
            instructions_path,
            Path(__file__),
        ]

        manifest = {
            "freeze_point": (
                "BEFORE any fresh Vensim external-validation output is read"
            ),
            "code_version": CODE_VERSION,
            "fresh_validation_seed": VALIDATION_SEED,
            "prohibited_old_validation_seed": PROHIBITED_OLD_VALIDATION_SEED,
            "validation_parameter_vectors": N_VALIDATION,
            "planned_vensim_statuses": 4,
            "planned_total_new_vensim_runs": N_VALIDATION * 4,
            "files": {
                p.name: {
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
                for p in freeze_files
            },
            "frozen_stage3c_models": {
                filename: meta["sha256"]
                for filename, meta in sorted(model_manifest.items())
            },
            "frozen_stage3d_artifacts": {
                name: qc["inputs"][name]["sha256"]
                for name in [
                    "Model_Performance_Comparison.csv",
                    "Linear_Effect_Summary.csv",
                    "Tree_Conditional_Rules.csv",
                    "Rule_Cross_Outcome_Context.csv",
                    "Model_Stability_Summary.csv",
                    "Stage_3D_Interpretation_Checks.json",
                ]
            },
            "guardrails": {
                "models_must_not_be_refit_after_external_results": True,
                "hyperparameters_must_not_be_retuned_after_external_results": True,
                "rules_must_not_be_modified_after_external_results": True,
                "validation_sample_must_not_be_replaced_after_external_results": True,
            },
        }
        dump_json(manifest, manifest_path)

        qc["checks"]["freeze_manifest"] = {
            "manifest_file": manifest_path.name,
            "manifest_sha256": sha256_file(manifest_path),
            "manifest_written_before_any_new_vensim_results": True,
            "self_hash_intentionally_not_embedded_in_manifest": True,
            "passed": True,
        }

        # ============================================================
        # 10. Final QC metadata
        # ============================================================
        qc["outputs"] = {}
        for p in [
            samples_path,
            runmap_path,
            pred_path,
            rulecov_path,
            design_path,
            manifest_path,
            instructions_path,
            Path(__file__),
        ]:
            qc["outputs"][p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

        qc["overall_status"] = "PASSED"
        dump_json(qc, checks_path)

        print("=" * 76)
        print("PHASE 3E COMPLETE")
        print("=" * 76)
        print("Overall QC status: PASSED")
        print(f"Fresh validation seed: {VALIDATION_SEED}")
        print(f"Validation vectors: {N_VALIDATION}")
        print("Old Phase-2 design overlap: 0")
        print("Frozen Linear models verified: 12")
        print("Frozen Tree models verified: 12")
        print(f"Pre-simulation predictions frozen: {len(predictions)} rows")
        print(f"Frozen tree rules represented: {represented_rules}/90")
        print(f"Minimum new validation points per rule: {min_rule_n}")
        print("New Vensim results read: NO")
        print("Models retrained/retuned: NO")
        print("Rules changed: NO")
        print(f"Planned new Vensim runs: {N_VALIDATION * 4}")
        print(f"Output folder: {out_dir}")

    except Exception as exc:
        qc["overall_status"] = "FAILED"
        qc["fatal_error"] = repr(exc)
        dump_json(qc, checks_path)
        print("PHASE 3E FAILED")
        print(repr(exc))
        raise


if __name__ == "__main__":
    main()
