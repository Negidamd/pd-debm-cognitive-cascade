# PD Cognitive Cascade: Disease Event-Based Model Analysis

Temporal ordering of biomarker abnormality events leading to cognitive impairment in Parkinson's disease using the Disease Event-Based Model (DEBM) framework applied to the PPMI cohort.

## Overview

This repository contains the complete analysis code for estimating the temporal cascade of 13 clinical and 7 fluid biomarker abnormality events preceding cognitive impairment in Parkinson's disease. The DEBM framework uses Gaussian mixture modeling and pairwise likelihood comparisons with bootstrap uncertainty quantification.

### Key Findings

The estimated primary cascade (N = 1,873):

1. Motor dysfunction (MDS-UPDRS III)
2. Depressive symptoms (UPDRS I)
3. Subjective cognitive complaints (UPDRS I)
4. Apathy (UPDRS I)
5. Global cognitive decline (MoCA)
6. Autonomic dysfunction (SCOPA-AUT)
7. Executive function (Semantic Fluency)
8. Attention/Working Memory (Letter-Number Sequencing)
9. Processing speed (Symbol Digit Modalities)
10. Visuospatial function (Judgment of Line Orientation)
11. Episodic memory (HVLT-R Total Recall)
12. Episodic memory (HVLT-R Delayed Recall)
13. RBD symptoms (RBDSQ)

## Interactive Staging Calculator

An interactive web-based tool for estimating a patient's position in the biomarker cascade is available at:

**https://negidamd.github.io/pd-cognitive-cascade/**

## Requirements

```
numpy>=1.21
pandas>=1.3
matplotlib>=3.5
seaborn>=0.11
scipy>=1.7
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python debm_analysis.py \
    --data /path/to/PPMI_Master_Merged.csv \
    --outdir /path/to/output \
    --n-bootstrap 1000 \
    --seed 42
```

### Arguments

| Argument | Required | Default | Description |
|---|---|---|---|
| `--data` | Yes | - | Path to PPMI Master Merged CSV |
| `--outdir` | Yes | - | Output directory for results |
| `--n-bootstrap` | No | 1000 | Number of bootstrap iterations |
| `--seed` | No | 42 | Random seed for reproducibility |

### Input Data

Requires the PPMI Master Merged CSV containing:
- Cohort definitions (`COHORT_DEFINITION`)
- Demographically corrected cognitive scores (`DVT_*`, `DVS_*`, `DVZ_*`)
- Motor scores (`NP3TOT_BEST`)
- Non-motor scales (`SCAU_TOTAL`, `RBDSQ_TOTAL`, `NP1APAT`, `NP1DPRS`, `NP1COG`)
- MoCA total (`MCATOT`)
- CSF biomarkers (`CSF_pTau`, `CSF_tTau`, `CSF_ABeta42`, `CSF_NfL`, `CSF_aSyn`)
- Plasma biomarkers (`Plasma_NfL`, `Plasma_GFAP`)
- Functional cognition (`FNCDTCOG`)
- Visit timing (`EVENT_ID`, `ST_years_from_bl`)

Data available from [PPMI](https://www.ppmi-info.org) (registration required).

## Outputs

### Figures
- **Figure 1**: Positional variance heatmap (primary, 13 clinical biomarkers)
- **Figure 2**: Mean event position bar chart with 95% CIs
- **Figure 3**: DEBM stage distribution by cognitive impairment group
- **Figure 4**: Positional variance heatmap (CSF subsample)
- **Figure 5**: Positional variance heatmap (Plasma subsample)
- **Figure 6**: Mean event probability heatmap by CI group
- **Figure S1**: Gaussian mixture model fits for each biomarker

### Tables
- **Table 1**: Demographics by cognitive impairment group
- **Table 2**: Primary DEBM sequence with bootstrap confidence
- **Table 3**: CSF subsample DEBM sequence

### Data Files
- `analytical_dataset.csv`: Primary analytical dataset
- `analytical_dataset_staged.csv`: Dataset with DEBM stage assignments
- `*.npy`: NumPy arrays of event probabilities, positional variance, and optimal sequences

## Methods

### Cognitive Impairment Classification (MDS Criteria)

- **Level 1**: MoCA ≤ 25
- **Level 2**: Impairment (≤ -1.5 SD demographically corrected) on ≥2 tests across ≥2 of 5 cognitive domains
- **PDD**: Level 2 MCI + functional cognitive impairment

### DEBM Framework

1. **Mixture modeling**: Normal distribution from HC; abnormal from most affected PD patients (15th/85th percentile tail)
2. **Event probabilities**: P(event | x) via Bayes' rule with equal priors
3. **Sequence estimation**: Greedy pairwise likelihood maximization
4. **Bootstrap uncertainty**: 1,000 iterations resampling subjects with replacement
5. **Patient staging**: Maximum likelihood stage assignment (0 to N)

### Sensitivity Analyses

- Stricter MCI cutoff (-2.0 SD)
- Baseline-only analysis (Kendall's tau concordance)

## Citation

```
Negida A. Temporal Ordering of Biomarker Abnormality Events Leading to
Cognitive Impairment in Parkinson's Disease: A Disease Event-Based Model
Analysis of the PPMI Cohort. 2026.
```

## Data Source

Data used in the preparation of this work were obtained from the Parkinson's Progression Markers Initiative (PPMI) database (www.ppmi-info.org). PPMI is funded by The Michael J. Fox Foundation for Parkinson's Research.

## License

MIT License
