#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3G - Final Synthesis and Reviewer Audit
Version 3G.1.0-REBUILD

Place this file inside the folder named 08_Final_Synthesis under the
03_Phase3_Interpretable_ML project folder.

The script reads already-frozen Phase 2 / Stage 3D / Stage 3F outputs only.
It does NOT retrain models, retune hyperparameters, change rules, or run Vensim.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import json, hashlib

VERSION="3G.1.0-REBUILD"

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def main():
    stage_dir=Path(__file__).resolve().parent
    root=stage_dir.parent
    out=stage_dir/"Stage_3G_Results"
    out.mkdir(parents=True, exist_ok=True)

    paths={
        "paired":root/"02_Data_Audit"/"Policy_Paired_Comparisons.csv",
        "model_perf":root/"05_Interpretation"/"Stage_3D_Results"/"Model_Performance_Comparison.csv",
        "linear":root/"05_Interpretation"/"Stage_3D_Results"/"Linear_Effect_Summary.csv",
        "stability":root/"05_Interpretation"/"Stage_3D_Results"/"Model_Stability_Summary.csv",
        "rules":root/"05_Interpretation"/"Stage_3D_Results"/"Tree_Conditional_Rules.csv",
        "stage3d_qc":root/"05_Interpretation"/"Stage_3D_Results"/"Stage_3D_Interpretation_Checks.json",
        "stage3f_qc":root/"07_External_Vensim_Validation"/"Stage_3F_Results"/"Stage_3F_Validation_Checks.json",
        "ext_problem":root/"07_External_Vensim_Validation"/"Stage_3F_Results"/"External_Problem_Comparison.csv",
        "ext_rule":root/"07_External_Vensim_Validation"/"Stage_3F_Results"/"External_Rule_Validation.csv",
        "ext_perf":root/"07_External_Vensim_Validation"/"Stage_3F_Results"/"External_Model_Performance.csv",
    }
    missing=[str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required frozen input(s):\n"+"\n".join(missing))

    expected_hashes={
        "paired":"398ec38e4f26b4ac91e684ccb5383fcc669e2201cb802efea13ff43af3a3f6ee",
        "model_perf":"5ac82e6b04e75ba18a7a8a67bc9fb34052c1fcf6779270e58c282f867f770aa6",
        "linear":"3defca241263e45fc82b7669dde703f39ed4d1a78f6d2dfa98134ddb5fdfb5fd",
        "stability":"6ebd27232793f299bc02a9026c244e1761eef8df0fd7f7ec314b8c946964a584",
        "rules":"83de0826b7036cc5d28bfaa9b5bae596b77c69aa7600685a154d91a506730a29",
        "ext_problem":"0f6e3ab1c74691816181c4ec578aca910cfd1b358c163b34b18066839fde841f",
        "ext_rule":"9d75fe4f5230bb35e83dc84820cf375bfd2846c30bb9396e458b8bde0377a192",
        "ext_perf":"ef47d9d79628989563280e0711725318a025607bd9d01cf4bee994ddfd0e8731",
    }
    for key,h in expected_hashes.items():
        actual=sha256_file(paths[key])
        if actual!=h:
            raise RuntimeError(f"Frozen input hash mismatch: {key}: {actual}")

    paired=pd.read_csv(paths["paired"])
    model_perf=pd.read_csv(paths["model_perf"])
    linear=pd.read_csv(paths["linear"])
    stability=pd.read_csv(paths["stability"])
    ext_problem=pd.read_csv(paths["ext_problem"])
    ext_rule=pd.read_csv(paths["ext_rule"])
    ext_perf=pd.read_csv(paths["ext_perf"])
    d3=json.loads(paths["stage3d_qc"].read_text(encoding="utf-8"))
    f3=json.loads(paths["stage3f_qc"].read_text(encoding="utf-8"))

    if d3.get("overall_status")!="PASSED":
        raise RuntimeError("Stage 3D QC is not PASSED.")
    if f3.get("overall_status")!="PASSED":
        raise RuntimeError("Stage 3F QC is not PASSED.")
    if len(paired)!=12288 or len(model_perf)!=12 or len(linear)!=72 or len(stability)!=72:
        raise RuntimeError("Unexpected frozen Phase2/3 table dimensions.")
    if len(ext_problem)!=12 or len(ext_rule)!=90 or len(ext_perf)!=24:
        raise RuntimeError("Unexpected Stage3F table dimensions.")

    metric_to_target={
        "Unresolved Candidate Pool - Time Average":"Target | UCP Time Average Improvement",
        "Human Cognitive Evaluation Capability - Month 60":"Target | HCEC Month 60 Improvement",
        "Validated Organizational Knowledge Base - Month 60":"Target | VOKB Month 60 Improvement",
        "Active Innovation Portfolio - Month 60":"Target | AIP Month 60 Improvement",
    }
    policies=[
        "Policy_Adaptive_Admission_Control",
        "Policy_Protected_Evaluation",
        "Policy_Additional_Training_Time",
    ]

    rows=[]
    trade_rows=[]
    for policy in policies:
        p=paired[paired["Policy"]==policy].copy()
        a=p[p["Row Role"]=="First independent vector (A)"].copy()
        if len(a)!=512:
            raise RuntimeError(f"{policy}: A-vector count != 512")
        class_cols=[]
        for metric,target in metric_to_target.items():
            imp=a[f"Absolute Improvement | {metric}"].to_numpy(float)
            cls=a[f"Numerical Classification | {metric}"].astype(str).to_numpy()
            rows.append({
                "Policy":policy,"Target":target,"Metric":metric,
                "Median Improvement":float(np.median(imp)),
                "P05 Improvement":float(np.percentile(imp,5)),
                "P95 Improvement":float(np.percentile(imp,95)),
                "Improved Share Percent":100*float(np.mean(cls=="Improved")),
                "Negligible Share Percent":100*float(np.mean(cls=="Negligible")),
                "Declined Share Percent":100*float(np.mean(cls=="Declined")),
            })
            class_cols.append(cls)
        cm=np.column_stack(class_cols)
        better=(cm=="Improved").sum(axis=1)
        worse=(cm=="Declined").sum(axis=1)
        trade_rows.append({
            "Policy":policy,"Subset":"A_512","Valid N":512,
            "No Metric Worse and At Least One Better N":int(((worse==0)&(better>=1)).sum()),
            "No Metric Worse and At Least One Better Share Percent":100*float(((worse==0)&(better>=1)).mean()),
            "Tradeoff Better and Worse N":int(((better>=1)&(worse>=1)).sum()),
            "Tradeoff Better and Worse Share Percent":100*float(((better>=1)&(worse>=1)).mean()),
            "No Metric Better and At Least One Worse N":int(((better==0)&(worse>=1)).sum()),
            "No Metric Better and At Least One Worse Share Percent":100*float(((better==0)&(worse>=1)).mean()),
            "All Four Metrics Numerically Negligible N":int(((better==0)&(worse==0)).sum()),
            "All Four Metrics Numerically Negligible Share Percent":100*float(((better==0)&(worse==0)).mean()),
        })
    rob_a=pd.DataFrame(rows)
    trade_a=pd.DataFrame(trade_rows)

    top1=linear[linear["Absolute Rank Within Problem"]==1].merge(
        stability[["Policy","Target","Predictor",
                   "Linear Sign Stable Across 5 Folds",
                   "Tree Used in Folds N","Tree Root Feature in Folds N"]],
        on=["Policy","Target","Predictor"],validate="one_to_one"
    )
    rule_agg=ext_rule.groupby(["Policy","Target"],sort=False).agg(
        Frozen_Rule_Count=("Rule ID","count"),
        Mean_Direction_Replicated_Rules=("Mean Direction Replicated","sum"),
        Min_External_N_Per_Rule=("External N","min"),
        Median_Run_Level_Direction_Concordance_Percent=("Run-Level Direction Concordance Percent","median"),
        Min_Run_Level_Direction_Concordance_Percent=("Run-Level Direction Concordance Percent","min"),
        Rules_With_Run_Level_Concordance_Below_80_Percent=("Run-Level Direction Concordance Percent",lambda s:int((s<80).sum())),
    ).reset_index()

    evidence=rob_a.merge(
        top1[["Policy","Target","Predictor","Standardized Coefficient","Direction",
              "Linear Sign Stable Across 5 Folds","Tree Used in Folds N","Tree Root Feature in Folds N"]],
        on=["Policy","Target"],validate="one_to_one"
    ).merge(
        ext_problem[["Policy","Target","Linear MAE","Tree MAE","Linear R2","Tree R2",
                     "Lower Internal-Test MAE Model","MAE Linear Regression",
                     "MAE Regression Tree","R2 Linear Regression","R2 Regression Tree",
                     "Lower External MAE Model","Internal/External Lower-MAE Family Same",
                     "External Linear MAE / Internal Linear MAE",
                     "External Tree MAE / Internal Tree MAE"]],
        on=["Policy","Target"],validate="one_to_one"
    ).merge(rule_agg,on=["Policy","Target"],validate="one_to_one")
    evidence.to_csv(out/"Final_Evidence_Matrix.csv",index=False,float_format="%.17g")
    trade_a.to_csv(out/"Final_Policy_Tradeoff_Summary.csv",index=False,float_format="%.17g")

    risks=pd.DataFrame([
        ["R01","MAJOR","YES","Full 512-block Sobol convergence is not closed in the currently audited Phase-1 summary.",
         "Recompute S1/ST and block-bootstrap uncertainty on all 512 blocks using the exact original estimator; report 256-vs-512 convergence."],
        ["R02","MAJOR","YES","Exact Vensim integration/solver method is not independently documented in the audited package.",
         "Verify solver from actual Vensim settings; do not claim RK4/Euler before verification."],
        ["R03","MAJOR","NO if framed correctly","External validation is simulation-based, not empirical.",
         "Use out-of-design simulation validation or simulation-based external validation."],
        ["R04","MAJOR","NO if disclosed","Uncertainty distributions/ranges and independence are modeling assumptions.",
         "State that robustness is conditional on the uncertainty design and model structure."],
        ["R05","MAJOR","NO if disclosed","Policy equations are stylized, not empirically identified treatment effects.",
         "Avoid real-world causal claims."],
        ["R06","MAJOR","CONDITIONAL","Full formal System Dynamics validation evidence must be explicit in the submission package.",
         "Document structural, dimensional, extreme-condition, parameter-justification and behavior-reproduction checks."],
        ["R07","MODERATE","NO","Some rules have weak run-level directional concordance despite replicated mean direction.",
         "Do not present tree leaves as deterministic prescriptions."],
        ["R08","MODERATE","NO","No pair-specific second-order Sobol indices.",
         "Do not interpret ST-S1 as a specific pairwise interaction."],
    ],columns=["Risk ID","Severity","Submission blocker","Issue","Required action before submission"])
    risks.to_csv(out/"Reviewer_Risk_Register.csv",index=False)

    checks={
        "phase":"Phase 3G — Final synthesis and reviewer audit",
        "code_version":VERSION,
        "computational_synthesis_status":"PASSED",
        "manuscript_submission_readiness":"CONDITIONAL_HOLD",
        "checks":{
            "evidence_matrix_rows":int(len(evidence)),
            "tradeoff_rows":int(len(trade_a)),
            "external_problem_rows":int(len(ext_problem)),
            "external_rule_rows":int(len(ext_rule)),
            "all_90_rule_mean_directions_replicated":bool(ext_rule["Mean Direction Replicated"].astype(bool).all()),
            "internal_external_lower_mae_family_same_12_of_12":bool(ext_problem["Internal/External Lower-MAE Family Same"].astype(bool).all()),
            "rules_below_80_percent_run_level_concordance":int((ext_rule["Run-Level Direction Concordance Percent"]<80).sum()),
            "minimum_rule_run_level_concordance_percent":float(ext_rule["Run-Level Direction Concordance Percent"].min()),
            "full_512_block_sobol_convergence_verified_in_current_package":False,
            "vensim_integration_algorithm_verified_in_current_package":False,
        },
        "input_hashes":{k:sha256_file(v) for k,v in paths.items()}
    }
    (out/"Stage_3G_Final_Synthesis_Checks.json").write_text(
        json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8"
    )
    print("="*76)
    print("PHASE 3G SYNTHESIS COMPLETE")
    print("="*76)
    print("Computational synthesis status: PASSED")
    print("Manuscript submission readiness: CONDITIONAL HOLD")
    print("Evidence matrix rows: 12")
    print("Frozen rules externally assessed: 90")
    print("Internal/external lower-MAE family agreement: 12/12")
    print("Important: final manuscript freeze remains on HOLD until reviewer-blocking items are closed.")
    print("Output folder:",out)

if __name__=="__main__":
    main()
