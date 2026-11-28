# Managing Generative AI–Enabled Innovation: A System Dynamics Approach for Evaluation Capacity, Organizational Learning, and Implementation Dynamics

This repository provides the computational models, simulation data, analysis code, and supporting materials for a study of GenAI-enabled innovation, focusing on evaluation capacity, organizational learning, and innovation implementation.

## Research Framework

- **Phase 1:** System Dynamics Modeling and Global Sensitivity Analysis (Sobol)
- **Phase 2:** Policy Robustness Analysis under Parameter Uncertainty
- **Phase 3:** Interpretable Machine Learning and Simulation-Based Validation

The study examines three managerial interventions: Adaptive Admission Control, Protected Evaluation, and Additional Training Time.

## Repository Structure

| Directory | Contents |
|---|---|
| `01_MODEL` | System Dynamics models and Vensim simulation settings |
| `02_CODE` | Analysis and visualization scripts |
| `03_DATA` | Input and processed data |
| `04_RESULTS` | Analytical results, trained ML models, figures, and tables |
| `05_VALIDATION` | Quality-control and validation reports |
| `06_REPRODUCIBILITY` | File manifests, provenance, and computational environment |

## Raw Simulation Data

The raw simulation outputs are hosted separately on Google Drive:

**[Access Raw Simulation Data](https://drive.google.com/drive/folders/1_TWTF0SHiKr4v7tEs6Xxrjjhi9CHNhOa?usp=drive_link)**

The Base simulation outputs are shared between Phases 1 and 2. Phase 3 uses fresh parameter samples for independent simulation-based evaluation rather than empirical validation.

## Reproducibility

The analyses were conducted using Vensim and Python 3.13.15. Required Python packages are listed in `requirements.txt`.

To prepare an isolated working environment:

```bash
python prepare_workspace.py ../geai_replay --raw /path/to/downloaded/raw_data
```

The staging utility verifies file integrity and prepares working copies with documented portability adjustments. Separate working copies should be used for individual analysis stages to preserve frozen reference outputs.

Full end-to-end reproduction has not been independently tested.

## File Integrity

`Release_SHA256_Manifest.csv` records the released file hashes, while `Release_Source_Mapping.csv` documents file provenance and portability adjustments. Historical manifests and quality-control reports are retained as supporting evidence.

## Release Status

Final Vensim models and the corrected Stage 3G script are pending inclusion. The available Stage 3G script (3G.1.0-REBUILD) does not fully reproduce the corrected synthesis report (3G.1.1-CORRECTED).