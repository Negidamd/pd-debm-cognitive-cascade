#!/usr/bin/env python3
"""
Disease Event-Based Model (DEBM) Analysis:
Temporal Ordering of Biomarker Abnormality Events Leading to Cognitive
Impairment in Parkinson's Disease
==========================================================================

Analysis of the PPMI cohort using the DEBM framework to estimate the
temporal sequence of clinical and fluid biomarker changes preceding
cognitive impairment in Parkinson's disease.

MDS PD-CI Criteria:
  Level 1: MoCA ≤ 25
  Level 2: Impairment (≤ -1.5 SD demographically corrected) on ≥2 tests
           across ≥2 of 5 cognitive domains

Data Source:
  Parkinson's Progression Markers Initiative (PPMI) - www.ppmi-info.org
  PPMI is funded by The Michael J. Fox Foundation for Parkinson's Research.

Author: Ahmed Negida, MD, PhD
        Virginia Commonwealth University

Citation:
  Negida A. Temporal Ordering of Biomarker Abnormality Events Leading to
  Cognitive Impairment in Parkinson's Disease: A Disease Event-Based Model
  Analysis of the PPMI Cohort. 2026.

License: MIT
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu, spearmanr, kendalltau
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

# ─── Configuration ────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description='DEBM analysis of cognitive impairment cascade in PD (PPMI)')
    parser.add_argument('--data', required=True,
                        help='Path to PPMI Master Merged CSV')
    parser.add_argument('--outdir', required=True,
                        help='Output directory for results')
    parser.add_argument('--n-bootstrap', type=int, default=1000,
                        help='Number of bootstrap iterations (default: 1000)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    return parser.parse_args()

# ─── Style ────────────────────────────────────────────────────────────────────
sns.set_style('whitegrid')
PAL = sns.color_palette('muted', 12)
plt.rcParams.update({
    'font.size': 10, 'axes.labelsize': 11, 'xtick.labelsize': 9,
    'ytick.labelsize': 9, 'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'font.family': 'sans-serif'
})

# ─── Domain color palette ────────────────────────────────────────────────────
DOMAIN_COLORS = {
    'Memory': '#1f77b4',
    'Attention/WM': '#ff7f0e',
    'Processing Speed': '#2ca02c',
    'Executive': '#d62728',
    'Visuospatial': '#9467bd',
    'Global Cognition': '#8c564b',
    'Motor': '#e377c2',
    'Autonomic': '#7f7f7f',
    'Sleep/RBD': '#bcbd22',
    'Neuropsychiatric': '#17becf',
    'Subjective Cognition': '#aec7e8',
    'CSF Tau': '#e6550d',
    'CSF Amyloid': '#756bb1',
    'Neurodegeneration': '#31a354',
    'Synucleinopathy': '#d62728',
    'Neuroinflammation': '#636363',
}

# ═══════════════════════════════════════════════════════════════════════════════
# Biomarker Definitions
# ═══════════════════════════════════════════════════════════════════════════════

# Primary clinical biomarkers
# direction: 'lower' = lower values are worse; 'higher' = higher values are worse
BIOMARKERS = {
    'DVT_TOTAL_RECALL':   {'name': 'HVLT Total Recall',          'domain': 'Memory',               'dir': 'lower'},
    'DVT_DELAYED_RECALL': {'name': 'HVLT Delayed Recall',        'domain': 'Memory',               'dir': 'lower'},
    'DVS_LNS':            {'name': 'Letter-Number Seq.',         'domain': 'Attention/WM',         'dir': 'lower'},
    'DVT_SDM':            {'name': 'Symbol Digit Mod.',          'domain': 'Processing Speed',     'dir': 'lower'},
    'DVT_SFTANIM':        {'name': 'Semantic Fluency',           'domain': 'Executive',            'dir': 'lower'},
    'DVS_JLO_MSSA':       {'name': 'Judgment Line Orient.',      'domain': 'Visuospatial',         'dir': 'lower'},
    'MCATOT':             {'name': 'MoCA Total',                 'domain': 'Global Cognition',     'dir': 'lower'},
    'NP3TOT_BEST':        {'name': 'MDS-UPDRS Part III',         'domain': 'Motor',                'dir': 'higher'},
    'SCAU_TOTAL':         {'name': 'SCOPA-AUT Total',            'domain': 'Autonomic',            'dir': 'higher'},
    'RBDSQ_TOTAL':        {'name': 'RBDSQ Total',                'domain': 'Sleep/RBD',            'dir': 'higher'},
    'NP1APAT':            {'name': 'Apathy (UPDRS I)',           'domain': 'Neuropsychiatric',     'dir': 'higher'},
    'NP1DPRS':            {'name': 'Depression (UPDRS I)',        'domain': 'Neuropsychiatric',     'dir': 'higher'},
    'NP1COG':             {'name': 'Cognitive Comp. (UPDRS I)',  'domain': 'Subjective Cognition', 'dir': 'higher'},
}

# CSF fluid biomarkers (for secondary analysis)
FLUID_BIOMARKERS = {
    'CSF_pTau':     {'name': 'CSF p-Tau',        'domain': 'CSF Tau',           'dir': 'higher'},
    'CSF_tTau':     {'name': 'CSF t-Tau',        'domain': 'CSF Tau',           'dir': 'higher'},
    'CSF_ABeta42':  {'name': 'CSF Aβ-42',        'domain': 'CSF Amyloid',       'dir': 'lower'},
    'CSF_NfL':      {'name': 'CSF NfL',          'domain': 'Neurodegeneration', 'dir': 'higher'},
    'CSF_aSyn':     {'name': 'CSF α-Synuclein',  'domain': 'Synucleinopathy',   'dir': 'lower'},
    'Plasma_NfL':   {'name': 'Plasma NfL',       'domain': 'Neurodegeneration', 'dir': 'higher'},
    'Plasma_GFAP':  {'name': 'Plasma GFAP',      'domain': 'Neuroinflammation', 'dir': 'higher'},
}


# ═══════════════════════════════════════════════════════════════════════════════
# MDS PD-CI Criteria
# ═══════════════════════════════════════════════════════════════════════════════

T_CUTOFF = 35      # -1.5 SD for T-scores (mean=50, SD=10)
SS_CUTOFF = 5.5    # -1.5 SD for scaled scores (mean=10, SD=3)
Z_CUTOFF = -1.5    # -1.5 SD for z-scores

def apply_mds_criteria(data):
    """
    Apply MDS Level 1 and Level 2 PD-CI criteria.

    Level 1: MoCA ≤ 25
    Level 2: Impairment (≤-1.5 SD) on ≥2 tests across ≥2 of 5 cognitive domains
    PDD: Level 2 MCI + functional impairment (FNCDTCOG=1)

    Cognitive domains:
      1. Attention/Working Memory: LNS (scaled), SDMT (T-score)
      2. Executive Function: Semantic Fluency (T-score), TMT-B (z-score)
      3. Language: Phonemic Fluency FAS (T-score)
      4. Memory: HVLT Total Recall, Delayed Recall (T-scores)
      5. Visuospatial: JLO (scaled score)

    Returns DataFrame with CI_Group column:
      PDD, PD-MCI, PD-MCI_L1, PD-NC, Unclassified
    """
    d = data.copy()

    # Level 1: MoCA ≤ 25
    d['MDS_Level1'] = (d['MCATOT'] <= 25).astype(float)
    d.loc[d['MCATOT'].isna(), 'MDS_Level1'] = np.nan

    # Domain 1: Attention/Working Memory
    d['imp_LNS'] = (d['DVS_LNS'] <= SS_CUTOFF).astype(float)
    d['imp_SDM'] = (d['DVT_SDM'] <= T_CUTOFF).astype(float)
    d.loc[d['DVS_LNS'].isna(), 'imp_LNS'] = np.nan
    d.loc[d['DVT_SDM'].isna(), 'imp_SDM'] = np.nan
    d['domain1_impaired'] = ((d['imp_LNS'] == 1) | (d['imp_SDM'] == 1)).astype(float)
    d.loc[d['imp_LNS'].isna() & d['imp_SDM'].isna(), 'domain1_impaired'] = np.nan

    # Domain 2: Executive Function
    d['imp_SFT'] = (d['DVT_SFTANIM'] <= T_CUTOFF).astype(float)
    d['imp_TMTB'] = (d['DVZ_TMTB'] <= Z_CUTOFF).astype(float)
    d.loc[d['DVT_SFTANIM'].isna(), 'imp_SFT'] = np.nan
    d.loc[d['DVZ_TMTB'].isna(), 'imp_TMTB'] = np.nan
    d['domain2_impaired'] = ((d['imp_SFT'] == 1) | (d['imp_TMTB'] == 1)).astype(float)
    d.loc[d['imp_SFT'].isna() & d['imp_TMTB'].isna(), 'domain2_impaired'] = np.nan

    # Domain 3: Language
    d['imp_FAS'] = (d['DVT_FAS'] <= T_CUTOFF).astype(float)
    d.loc[d['DVT_FAS'].isna(), 'imp_FAS'] = np.nan
    d['domain3_impaired'] = d['imp_FAS']

    # Domain 4: Memory
    d['imp_HVLT_TR'] = (d['DVT_TOTAL_RECALL'] <= T_CUTOFF).astype(float)
    d['imp_HVLT_DR'] = (d['DVT_DELAYED_RECALL'] <= T_CUTOFF).astype(float)
    d.loc[d['DVT_TOTAL_RECALL'].isna(), 'imp_HVLT_TR'] = np.nan
    d.loc[d['DVT_DELAYED_RECALL'].isna(), 'imp_HVLT_DR'] = np.nan
    d['domain4_impaired'] = ((d['imp_HVLT_TR'] == 1) | (d['imp_HVLT_DR'] == 1)).astype(float)
    d.loc[d['imp_HVLT_TR'].isna() & d['imp_HVLT_DR'].isna(), 'domain4_impaired'] = np.nan

    # Domain 5: Visuospatial
    d['imp_JLO'] = (d['DVS_JLO_MSSA'] <= SS_CUTOFF).astype(float)
    d.loc[d['DVS_JLO_MSSA'].isna(), 'imp_JLO'] = np.nan
    d['domain5_impaired'] = d['imp_JLO']

    # Count impaired domains and tests
    domain_cols = ['domain1_impaired', 'domain2_impaired', 'domain3_impaired',
                   'domain4_impaired', 'domain5_impaired']
    d['n_domains_impaired'] = d[domain_cols].sum(axis=1)
    d['n_domains_assessed'] = d[domain_cols].notna().sum(axis=1)

    test_cols = ['imp_LNS', 'imp_SDM', 'imp_SFT', 'imp_TMTB', 'imp_FAS',
                 'imp_HVLT_TR', 'imp_HVLT_DR', 'imp_JLO']
    d['n_tests_impaired'] = d[test_cols].sum(axis=1)
    d['n_tests_assessed'] = d[test_cols].notna().sum(axis=1)

    # Level 2 MCI: ≥2 impaired domains with ≥2 impaired tests, ≥3 domains assessed
    d['MDS_Level2_MCI'] = ((d['n_domains_impaired'] >= 2) &
                           (d['n_tests_impaired'] >= 2)).astype(float)
    d.loc[d['n_domains_assessed'] < 3, 'MDS_Level2_MCI'] = np.nan

    # Functional impairment for PDD classification
    d['functional_impairment'] = d['FNCDTCOG']

    # Cognitive group assignment
    conditions = [
        (d['MDS_Level2_MCI'] == 1) & (d['functional_impairment'] == 1),
        (d['MDS_Level2_MCI'] == 1) & ((d['functional_impairment'] == 0) | d['functional_impairment'].isna()),
        (d['MDS_Level1'] == 1) & (d['MDS_Level2_MCI'] != 1),
        (d['MDS_Level1'] == 0) & ((d['MDS_Level2_MCI'] == 0) | d['MDS_Level2_MCI'].isna()),
    ]
    choices = ['PDD', 'PD-MCI', 'PD-MCI_L1', 'PD-NC']
    d['CI_Group'] = np.select(conditions, choices, default='Unclassified')

    return d


# ═══════════════════════════════════════════════════════════════════════════════
# DEBM Implementation
# ═══════════════════════════════════════════════════════════════════════════════

class DEBM:
    """
    Discriminative Event-Based Model.

    Estimates the most probable ordering of biomarker abnormality events
    using cross-sectional data. Uses Gaussian mixture models to determine
    normal vs. abnormal distributions for each biomarker, then finds the
    maximum likelihood event ordering via pairwise comparisons with
    bootstrap uncertainty quantification.

    References:
    - Fonteijn HM et al. An event-based model for disease progression and its
      application in familial Alzheimer's disease and Huntington's disease.
      NeuroImage. 2012;60(3):1880-1889.
    - Venkatraghavan V et al. Disease progression timeline estimation for
      Alzheimer's disease using discriminative event based modeling.
      NeuroImage. 2019;186:518-532.
    - Young AL et al. A data-driven model of biomarker changes in sporadic
      Alzheimer's disease. Brain. 2014;137(Pt 9):2564-2577.
    """

    def __init__(self, biomarker_info, n_bootstrap=1000, random_state=42):
        self.biomarker_info = biomarker_info
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.RandomState(random_state)
        self.n_biomarkers = len(biomarker_info)
        self.event_probs = None
        self.optimal_sequence = None
        self.positional_variance = None
        self.mixture_params = {}

    def _fit_mixture(self, hc_values, patient_values, direction):
        """
        Fit normal/abnormal distributions for a single biomarker.

        Normal distribution: estimated from healthy controls.
        Abnormal distribution: estimated from the most affected tail (15th/85th
        percentile) of the patient distribution.

        Returns (mu_normal, std_normal, mu_abnormal, std_abnormal).
        """
        mu_normal = np.nanmean(hc_values)
        std_normal = np.nanstd(hc_values)
        if std_normal < 1e-6:
            std_normal = 1.0

        if direction == 'lower':
            threshold = np.nanpercentile(patient_values, 15)
            abnormal_values = patient_values[patient_values <= threshold]
        else:
            threshold = np.nanpercentile(patient_values, 85)
            abnormal_values = patient_values[patient_values >= threshold]

        if len(abnormal_values) < 5:
            abnormal_values = patient_values

        mu_abnormal = np.nanmean(abnormal_values)
        std_abnormal = np.nanstd(abnormal_values)
        if std_abnormal < 1e-6:
            std_abnormal = std_normal

        return mu_normal, std_normal, mu_abnormal, std_abnormal

    def _compute_event_prob(self, values, mu_n, std_n, mu_a, std_a, direction):
        """
        Compute P(event has occurred | biomarker value) using Bayes' rule.

        P(event | x) = P(x | abnormal) / [P(x | normal) + P(x | abnormal)]
        Assumes equal prior P(normal) = P(abnormal) = 0.5.
        """
        p_normal = stats.norm.pdf(values, mu_n, std_n)
        p_abnormal = stats.norm.pdf(values, mu_a, std_a)

        denom = p_normal + p_abnormal
        denom[denom < 1e-300] = 1e-300

        event_prob = p_abnormal / denom
        event_prob = np.clip(event_prob, 0.001, 0.999)

        return event_prob

    def fit(self, data, hc_mask, biomarker_cols):
        """
        Fit DEBM to data.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame containing biomarker columns.
        hc_mask : pd.Series (bool)
            Boolean mask indicating healthy control subjects.
        biomarker_cols : list of str
            Column names for biomarkers to include in the model.

        Returns
        -------
        self
        """
        self.biomarker_cols = biomarker_cols
        n_subjects = len(data)
        n_bm = len(biomarker_cols)

        # Step 1: Compute event probabilities for each biomarker
        print("  Computing event probabilities...")
        self.event_probs = np.full((n_subjects, n_bm), np.nan)

        hc_data = data[hc_mask]
        patient_data = data[~hc_mask]

        for i, col in enumerate(biomarker_cols):
            info = self.biomarker_info[col]
            hc_vals = hc_data[col].dropna().values
            pt_vals = patient_data[col].dropna().values

            if len(hc_vals) < 10 or len(pt_vals) < 10:
                print(f"    Warning: insufficient data for {info['name']} "
                      f"(HC={len(hc_vals)}, PD={len(pt_vals)})")
                continue

            mu_n, std_n, mu_a, std_a = self._fit_mixture(hc_vals, pt_vals, info['dir'])
            self.mixture_params[col] = {
                'mu_n': mu_n, 'std_n': std_n,
                'mu_a': mu_a, 'std_a': std_a
            }

            valid_mask = data[col].notna()
            vals = data.loc[valid_mask, col].values.astype(float)
            self.event_probs[valid_mask, i] = self._compute_event_prob(
                vals, mu_n, std_n, mu_a, std_a, info['dir'])

            hc_ep = self.event_probs[hc_mask.values, i]
            pt_ep = self.event_probs[(~hc_mask).values, i]
            hc_ep_valid = hc_ep[~np.isnan(hc_ep)]
            pt_ep_valid = pt_ep[~np.isnan(pt_ep)]
            print(f"    {info['name']:30s}: HC event prob = {np.mean(hc_ep_valid):.3f}, "
                  f"PD event prob = {np.mean(pt_ep_valid):.3f}")

        # Step 2: Find optimal ordering using greedy pairwise likelihood
        print("  Finding optimal biomarker ordering...")
        self.optimal_sequence = self._find_optimal_sequence(self.event_probs, hc_mask.values)

        seq_names = [self.biomarker_info[biomarker_cols[i]]['name']
                     for i in self.optimal_sequence]
        print(f"  Optimal sequence: {' -> '.join(seq_names)}")

        # Step 3: Bootstrap for positional variance
        print(f"  Bootstrapping ({self.n_bootstrap} iterations)...")
        self.positional_variance = self._bootstrap(data, hc_mask, biomarker_cols)

        return self

    def _find_optimal_sequence(self, event_probs, hc_mask):
        """
        Find the maximum likelihood event ordering using greedy algorithm
        with pairwise comparisons.

        For each pair (i, j), computes P(event i before event j) as the
        proportion of subjects with higher event probability for i than j.
        Then greedily selects the event with the most pairwise wins among
        remaining events.
        """
        n_bm = event_probs.shape[1]

        # Pairwise comparison matrix
        P = np.zeros((n_bm, n_bm))
        for i in range(n_bm):
            for j in range(n_bm):
                if i == j:
                    continue
                both_valid = ~np.isnan(event_probs[:, i]) & ~np.isnan(event_probs[:, j])
                if both_valid.sum() < 10:
                    P[i, j] = 0.5
                    continue
                P[i, j] = np.mean(event_probs[both_valid, i] > event_probs[both_valid, j])

        # Greedy ordering based on pairwise wins
        remaining = list(range(n_bm))
        sequence = []
        for _ in range(n_bm):
            best_event = None
            best_score = -np.inf
            for event in remaining:
                score = sum(P[event, other] for other in remaining if other != event)
                if score > best_score:
                    best_score = score
                    best_event = event
            sequence.append(best_event)
            remaining.remove(best_event)

        return sequence

    def _bootstrap(self, data, hc_mask, biomarker_cols):
        """
        Bootstrap resampling to estimate positional variance.

        Resamples subjects with replacement, refits mixture models and
        recomputes the optimal sequence on each iteration. Returns a
        matrix of positional probabilities [n_biomarkers x n_positions].
        """
        n_subjects = len(data)
        n_bm = len(biomarker_cols)
        position_counts = np.zeros((n_bm, n_bm))

        for b in range(self.n_bootstrap):
            idx = self.rng.choice(n_subjects, size=n_subjects, replace=True)
            boot_data = data.iloc[idx].reset_index(drop=True)
            boot_hc = hc_mask.iloc[idx].reset_index(drop=True)

            boot_ep = np.full((n_subjects, n_bm), np.nan)
            hc_d = boot_data[boot_hc]
            pt_d = boot_data[~boot_hc]

            valid_bm = True
            for i, col in enumerate(biomarker_cols):
                info = self.biomarker_info[col]
                hc_vals = hc_d[col].dropna().values
                pt_vals = pt_d[col].dropna().values
                if len(hc_vals) < 5 or len(pt_vals) < 5:
                    valid_bm = False
                    break
                mu_n, std_n, mu_a, std_a = self._fit_mixture(hc_vals, pt_vals, info['dir'])
                valid_mask = boot_data[col].notna()
                vals = boot_data.loc[valid_mask, col].values.astype(float)
                boot_ep[valid_mask, i] = self._compute_event_prob(
                    vals, mu_n, std_n, mu_a, std_a, info['dir'])

            if not valid_bm:
                continue

            seq = self._find_optimal_sequence(boot_ep, boot_hc.values)
            for pos, bm_idx in enumerate(seq):
                position_counts[bm_idx, pos] += 1

            if (b + 1) % 100 == 0:
                print(f"    Bootstrap {b+1}/{self.n_bootstrap}")

        row_sums = position_counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return position_counts / row_sums


# ═══════════════════════════════════════════════════════════════════════════════
# Patient Staging
# ═══════════════════════════════════════════════════════════════════════════════

def compute_patient_stage(event_probs, sequence):
    """
    Assign each subject a DEBM stage (0 to N) based on maximum likelihood.

    Stage k means events 0..k-1 in the estimated sequence have likely occurred.
    For each candidate stage k, the log-likelihood is:
      sum over positions < k: log P(event occurred)
      sum over positions >= k: log P(event not occurred)
    The stage maximizing this likelihood is assigned.
    """
    n_subjects, n_bm = event_probs.shape
    stages = np.full(n_subjects, np.nan)

    for s in range(n_subjects):
        ep = event_probs[s, :]
        if np.all(np.isnan(ep)):
            continue

        best_stage = 0
        best_ll = 0

        for k in range(n_bm + 1):
            ll = 0
            for pos in range(n_bm):
                bm_idx = sequence[pos]
                if np.isnan(ep[bm_idx]):
                    continue
                if pos < k:
                    ll += np.log(ep[bm_idx] + 1e-10)
                else:
                    ll += np.log(1 - ep[bm_idx] + 1e-10)
            if ll > best_ll or k == 0:
                best_ll = ll
                best_stage = k

        stages[s] = best_stage

    return stages


# ═══════════════════════════════════════════════════════════════════════════════
# Figure Generation
# ═══════════════════════════════════════════════════════════════════════════════

def make_pv_figure(pv_matrix, sequence, bm_list, bm_info, figsize, filepath):
    """Positional variance heatmap with color-coded y-axis labels."""
    fig, ax = plt.subplots(figsize=figsize)

    bm_names = [bm_info[bm_list[i]]['name'] for i in sequence]
    bm_domains = [bm_info[bm_list[i]]['domain'] for i in sequence]
    pv_ordered = pv_matrix[sequence, :]

    im = ax.imshow(pv_ordered, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1,
                   interpolation='nearest')

    for i in range(pv_ordered.shape[0]):
        for j in range(pv_ordered.shape[1]):
            val = pv_ordered[i, j]
            if val > 0.01:
                color = 'white' if val > 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=7, color=color)

    ax.set_yticks(range(len(bm_names)))
    ax.set_yticklabels(bm_names, fontsize=9)
    for i, (label, domain) in enumerate(zip(ax.get_yticklabels(), bm_domains)):
        label.set_color(DOMAIN_COLORS.get(domain, '#333333'))
        label.set_fontweight('bold')

    ax.set_xticks(range(pv_ordered.shape[1]))
    ax.set_xticklabels([f'Stage {i+1}' for i in range(pv_ordered.shape[1])],
                       fontsize=9, rotation=45, ha='right')
    ax.set_xlabel('Event Position in Sequence', fontsize=11)

    unique_domains = list(dict.fromkeys(bm_domains))
    legend_elements = [Patch(facecolor=DOMAIN_COLORS.get(d, '#333'), label=d)
                       for d in unique_domains]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=7,
              framealpha=0.95, edgecolor='#cccccc', title='Domain', title_fontsize=8)

    plt.colorbar(im, ax=ax, shrink=0.8, label='Positional Probability')
    plt.tight_layout()
    fig.savefig(filepath + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(filepath + '.pdf', bbox_inches='tight')
    plt.close()


def make_sequence_figure(pv_matrix, bm_list, bm_info, filepath):
    """Horizontal bar chart of mean event positions with 95% CIs, sorted."""
    n_bm = pv_matrix.shape[0]
    data = []
    for bm_idx in range(n_bm):
        pos_probs = pv_matrix[bm_idx, :]
        mean_pos = np.sum(pos_probs * np.arange(len(pos_probs))) + 1
        cumsum = np.cumsum(pos_probs)
        ci_low = np.searchsorted(cumsum, 0.025) + 1
        ci_high = np.searchsorted(cumsum, 0.975) + 1
        name = bm_info[bm_list[bm_idx]]['name']
        domain = bm_info[bm_list[bm_idx]]['domain']
        data.append((bm_idx, name, domain, mean_pos, ci_low, ci_high))

    data.sort(key=lambda x: x[3])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [d[1] for d in data]
    domains = [d[2] for d in data]
    means = [d[3] for d in data]
    ci_lows = [d[3] - d[4] for d in data]
    ci_highs = [d[5] - d[3] for d in data]
    colors = [DOMAIN_COLORS.get(d, '#333') for d in domains]

    y_pos = list(range(len(data)))
    ax.barh(y_pos, means, color=colors, edgecolor='white', height=0.7, alpha=0.85)
    ax.errorbar(means, y_pos, xerr=[ci_lows, ci_highs],
                fmt='none', ecolor='black', capsize=3, linewidth=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel('Mean Event Position (95% CI from Bootstrap)', fontsize=11)
    ax.set_xlim(0, n_bm + 1)
    ax.invert_yaxis()

    unique_domains = list(dict.fromkeys(domains))
    legend_elements = [Patch(facecolor=DOMAIN_COLORS.get(d, '#333'), label=d)
                       for d in unique_domains]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8,
              framealpha=0.95, edgecolor='#cccccc', title='Domain', title_fontsize=8)

    plt.tight_layout()
    fig.savefig(filepath + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(filepath + '.pdf', bbox_inches='tight')
    plt.close()


def make_staging_figure(analytical, biomarker_cols, filepath):
    """Violin plot of DEBM stages by cognitive impairment group."""
    fig, ax = plt.subplots(figsize=(8, 5))

    group_order = ['HC', 'PD-NC', 'PD-MCI_L1', 'PD-MCI', 'PDD']
    group_labels = ['HC', 'PD-NC', 'PD-MCI\n(Level 1)', 'PD-MCI\n(Level 2)', 'PDD']
    group_colors = ['#4daf4a', '#377eb8', '#ff7f00', '#e41a1c', '#984ea3']

    stage_data = analytical[['worst_CI', 'DEBM_Stage']].dropna()

    for i, (grp, lbl, col) in enumerate(zip(group_order, group_labels, group_colors)):
        grp_stages = stage_data[stage_data['worst_CI'] == grp]['DEBM_Stage']
        if len(grp_stages) > 0:
            parts = ax.violinplot([grp_stages.values], positions=[i],
                                  showmedians=True, widths=0.7)
            for pc in parts['bodies']:
                pc.set_facecolor(col)
                pc.set_alpha(0.7)
            for key in ['cmins', 'cmaxes', 'cmedians', 'cbars']:
                if key in parts:
                    parts[key].set_color('black')

    ax.set_xticks(range(len(group_labels)))
    ax.set_xticklabels(group_labels, fontsize=10)
    ax.set_ylabel('DEBM Stage', fontsize=11)
    ax.set_ylim(-0.5, len(biomarker_cols) + 0.5)
    plt.tight_layout()
    fig.savefig(filepath + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(filepath + '.pdf', bbox_inches='tight')
    plt.close()


def make_event_prob_heatmap(analytical, debm, biomarker_cols, seq, bm_info, filepath):
    """Heatmap of mean event probabilities by CI group."""
    fig, ax = plt.subplots(figsize=(10, 5))

    groups = ['HC', 'PD-NC', 'PD-MCI_L1', 'PD-MCI', 'PDD']
    group_labels_short = ['HC', 'PD-NC', 'PD-MCI (L1)', 'PD-MCI (L2)', 'PDD']
    bm_names = [bm_info[biomarker_cols[i]]['name'] for i in seq]

    ep_by_group = np.zeros((len(groups), len(biomarker_cols)))
    for i, grp in enumerate(groups):
        mask = analytical['worst_CI'] == grp
        for j, col_idx in enumerate(seq):
            vals = debm.event_probs[mask.values, col_idx]
            vals = vals[~np.isnan(vals)]
            ep_by_group[i, j] = np.mean(vals) if len(vals) > 0 else np.nan

    im = ax.imshow(ep_by_group, cmap='RdYlBu_r', aspect='auto', vmin=0, vmax=1)

    for i in range(ep_by_group.shape[0]):
        for j in range(ep_by_group.shape[1]):
            val = ep_by_group[i, j]
            if not np.isnan(val):
                color = 'white' if val > 0.6 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=8, color=color)

    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(group_labels_short, fontsize=10)
    ax.set_xticks(range(len(bm_names)))
    ax.set_xticklabels(bm_names, fontsize=8, rotation=45, ha='right')
    ax.set_xlabel('Biomarker (ordered by DEBM sequence)', fontsize=11)

    plt.colorbar(im, ax=ax, shrink=0.8, label='Mean Event Probability')
    plt.tight_layout()
    fig.savefig(filepath + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(filepath + '.pdf', bbox_inches='tight')
    plt.close()


def make_mixture_figure(analytical, biomarker_cols, bm_info, debm, filepath):
    """Supplementary figure: mixture model fits for each biomarker."""
    n_cols = 4
    n_rows = int(np.ceil(len(biomarker_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.5 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(biomarker_cols):
        ax = axes[i]
        info = bm_info[col]
        params = debm.mixture_params.get(col)
        if params is None:
            continue

        hc_vals = analytical.loc[analytical['is_HC'] == 1, col].dropna()
        pd_vals = analytical.loc[analytical['is_HC'] == 0, col].dropna()

        all_vals = pd.concat([hc_vals, pd_vals])
        bins = np.linspace(all_vals.quantile(0.01), all_vals.quantile(0.99), 40)

        ax.hist(hc_vals, bins=bins, density=True, alpha=0.4, color='#4daf4a', label='HC')
        ax.hist(pd_vals, bins=bins, density=True, alpha=0.4, color='#e41a1c', label='PD')

        x = np.linspace(bins[0], bins[-1], 200)
        ax.plot(x, stats.norm.pdf(x, params['mu_n'], params['std_n']),
                color='#4daf4a', linewidth=2, linestyle='--', label='Normal')
        ax.plot(x, stats.norm.pdf(x, params['mu_a'], params['std_a']),
                color='#e41a1c', linewidth=2, linestyle='--', label='Abnormal')

        ax.set_xlabel(info['name'], fontsize=9)
        ax.set_ylabel('Density', fontsize=9)
        if i == 0:
            ax.legend(fontsize=7)

    for i in range(len(biomarker_cols), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    fig.savefig(filepath + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(filepath + '.pdf', bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════════

def get_best_visit(patient_data, required_cols):
    """Get the latest visit with ≥80% of required biomarkers available."""
    valid = patient_data.dropna(subset=required_cols, thresh=len(required_cols) - 2)
    if len(valid) == 0:
        return None
    valid = valid.sort_values('ST_years_from_bl', ascending=False)
    return valid.iloc[0]


def apply_strict_mds(data):
    """Apply MDS Level 2 with stricter -2.0 SD cutoff (sensitivity analysis)."""
    d = data.copy()
    T_CUT = 30   # -2 SD for T-scores
    SS_CUT = 4   # -2 SD for scaled scores
    Z_CUT = -2.0

    d['s_dom1'] = ((d['DVS_LNS'] <= SS_CUT) | (d['DVT_SDM'] <= T_CUT)).astype(float)
    d['s_dom2'] = ((d['DVT_SFTANIM'] <= T_CUT) | (d['DVZ_TMTB'] <= Z_CUT)).astype(float)
    d['s_dom3'] = (d['DVT_FAS'] <= T_CUT).astype(float)
    d['s_dom4'] = ((d['DVT_TOTAL_RECALL'] <= T_CUT) | (d['DVT_DELAYED_RECALL'] <= T_CUT)).astype(float)
    d['s_dom5'] = (d['DVS_JLO_MSSA'] <= SS_CUT).astype(float)

    d.loc[d['DVS_LNS'].isna() & d['DVT_SDM'].isna(), 's_dom1'] = np.nan
    d.loc[d['DVT_SFTANIM'].isna() & d['DVZ_TMTB'].isna(), 's_dom2'] = np.nan
    d.loc[d['DVT_FAS'].isna(), 's_dom3'] = np.nan
    d.loc[d['DVT_TOTAL_RECALL'].isna() & d['DVT_DELAYED_RECALL'].isna(), 's_dom4'] = np.nan
    d.loc[d['DVS_JLO_MSSA'].isna(), 's_dom5'] = np.nan

    n_imp = d[['s_dom1', 's_dom2', 's_dom3', 's_dom4', 's_dom5']].sum(axis=1)
    n_assess = d[['s_dom1', 's_dom2', 's_dom3', 's_dom4', 's_dom5']].notna().sum(axis=1)
    d['strict_MCI'] = ((n_imp >= 2) & (n_assess >= 3)).astype(float)
    return d


# ═══════════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    DATA_PATH = args.data
    OUT = args.outdir
    N_BOOTSTRAP = args.n_bootstrap
    SEED = args.seed

    os.makedirs(OUT, exist_ok=True)

    # ─── STEP 1: Load and prepare data ────────────────────────────────────────
    print("=" * 70)
    print("STEP 1: Loading and preparing data")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} cols")

    pd_all = df[df['COHORT_DEFINITION'] == "Parkinson's Disease"].copy()
    hc_all = df[df['COHORT_DEFINITION'] == "Healthy Control"].copy()
    print(f"PD visits: {len(pd_all)}, HC visits: {len(hc_all)}")

    # ─── STEP 2: Apply MDS PD-CI criteria ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 2: Applying MDS PD-CI criteria")
    print("=" * 70)

    pd_classified = apply_mds_criteria(pd_all)
    hc_classified = apply_mds_criteria(hc_all)

    print("\nPD Cognitive Classification (all visits):")
    print(pd_classified['CI_Group'].value_counts())
    print(f"\nHC Cognitive Classification (all visits):")
    print(hc_classified['CI_Group'].value_counts())

    # ─── STEP 3: Build analytical datasets ────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 3: Building analytical datasets")
    print("=" * 70)

    biomarker_cols = list(BIOMARKERS.keys())
    fluid_cols = list(FLUID_BIOMARKERS.keys())

    all_data = pd.concat([pd_classified, hc_classified], ignore_index=True)
    all_data['group'] = all_data['COHORT_DEFINITION']
    all_data.loc[all_data['COHORT_DEFINITION'] == "Parkinson's Disease", 'group'] = \
        all_data.loc[all_data['COHORT_DEFINITION'] == "Parkinson's Disease", 'CI_Group']

    # Worst cognitive state per PD patient across all visits
    pd_worst = pd_classified.groupby('PATNO').apply(
        lambda x: pd.Series({
            'worst_CI': 'PDD' if 'PDD' in x['CI_Group'].values else
                        'PD-MCI' if 'PD-MCI' in x['CI_Group'].values else
                        'PD-MCI_L1' if 'PD-MCI_L1' in x['CI_Group'].values else
                        'PD-NC' if 'PD-NC' in x['CI_Group'].values else 'Unclassified',
            'n_visits': len(x),
            'n_classified': (x['CI_Group'] != 'Unclassified').sum()
        })
    ).reset_index()

    print("\nWorst cognitive state per PD patient:")
    print(pd_worst['worst_CI'].value_counts())

    # One row per subject: latest visit with sufficient biomarker data
    print("\nBuilding primary analytical dataset...")
    pd_analytical = []
    for patno, pdata in pd_classified.groupby('PATNO'):
        row = get_best_visit(pdata, biomarker_cols)
        if row is not None:
            pd_analytical.append(row)
    pd_analytical = pd.DataFrame(pd_analytical)
    print(f"PD patients with sufficient biomarker data: {len(pd_analytical)}")

    hc_analytical = []
    for patno, pdata in hc_classified.groupby('PATNO'):
        row = get_best_visit(pdata, biomarker_cols)
        if row is not None:
            hc_analytical.append(row)
    hc_analytical = pd.DataFrame(hc_analytical)
    print(f"HC subjects with sufficient biomarker data: {len(hc_analytical)}")

    analytical = pd.concat([pd_analytical, hc_analytical], ignore_index=True)
    analytical['is_HC'] = (analytical['COHORT_DEFINITION'] == 'Healthy Control').astype(int)
    analytical = analytical.merge(pd_worst[['PATNO', 'worst_CI']], on='PATNO', how='left')
    analytical.loc[analytical['is_HC'] == 1, 'worst_CI'] = 'HC'

    print(f"\nPrimary analytical dataset: {len(analytical)} subjects")
    print(analytical['worst_CI'].value_counts())

    print("\nBiomarker availability:")
    for col in biomarker_cols:
        n = analytical[col].notna().sum()
        print(f"  {BIOMARKERS[col]['name']}: {n} ({100*n/len(analytical):.1f}%)")

    analytical.to_csv(os.path.join(OUT, 'analytical_dataset.csv'), index=False)

    # ─── STEP 4: Primary DEBM ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 4: Primary DEBM (13 clinical biomarkers)")
    print("=" * 70)

    debm_data = analytical[biomarker_cols + ['is_HC', 'PATNO', 'worst_CI']].copy()
    hc_mask = debm_data['is_HC'] == 1

    debm = DEBM(BIOMARKERS, n_bootstrap=N_BOOTSTRAP, random_state=SEED)
    debm.fit(debm_data, hc_mask, biomarker_cols)

    np.save(os.path.join(OUT, 'event_probs.npy'), debm.event_probs)
    np.save(os.path.join(OUT, 'positional_variance.npy'), debm.positional_variance)
    np.save(os.path.join(OUT, 'optimal_sequence.npy'), np.array(debm.optimal_sequence))

    # ─── STEP 5: CSF Subsample DEBM ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 5: Secondary DEBM (CSF subsample)")
    print("=" * 70)

    csf_cols_needed = ['CSF_pTau', 'CSF_tTau', 'CSF_ABeta42', 'CSF_NfL', 'CSF_aSyn']
    csf_subset_cols = ['DVT_TOTAL_RECALL', 'DVT_DELAYED_RECALL', 'DVS_LNS', 'DVT_SDM',
                       'DVT_SFTANIM', 'DVS_JLO_MSSA', 'MCATOT', 'NP3TOT_BEST'] + csf_cols_needed

    csf_all_info = {**{k: BIOMARKERS[k] for k in csf_subset_cols if k in BIOMARKERS},
                    **{k: FLUID_BIOMARKERS[k] for k in csf_cols_needed if k in FLUID_BIOMARKERS}}

    pd_csf = pd_classified[pd_classified[csf_cols_needed].notna().all(axis=1)].copy()
    hc_csf = hc_classified[hc_classified[csf_cols_needed].notna().all(axis=1)].copy()

    pd_csf_analytical = pd_csf.sort_values('ST_years_from_bl', ascending=False).drop_duplicates('PATNO', keep='first')
    hc_csf_analytical = hc_csf.sort_values('ST_years_from_bl', ascending=False).drop_duplicates('PATNO', keep='first')

    csf_analytical = pd.concat([pd_csf_analytical, hc_csf_analytical], ignore_index=True)
    csf_analytical['is_HC'] = (csf_analytical['COHORT_DEFINITION'] == 'Healthy Control').astype(int)
    csf_analytical = csf_analytical.merge(pd_worst[['PATNO', 'worst_CI']], on='PATNO', how='left')
    csf_analytical.loc[csf_analytical['is_HC'] == 1, 'worst_CI'] = 'HC'

    print(f"CSF subsample: {len(csf_analytical)} subjects")
    csf_biomarker_cols = list(csf_all_info.keys())
    csf_debm_data = csf_analytical[csf_biomarker_cols + ['is_HC', 'PATNO', 'worst_CI']].copy()
    csf_hc_mask = csf_debm_data['is_HC'] == 1

    debm_csf = DEBM(csf_all_info, n_bootstrap=N_BOOTSTRAP, random_state=SEED)
    debm_csf.fit(csf_debm_data, csf_hc_mask, csf_biomarker_cols)

    np.save(os.path.join(OUT, 'csf_event_probs.npy'), debm_csf.event_probs)
    np.save(os.path.join(OUT, 'csf_positional_variance.npy'), debm_csf.positional_variance)
    np.save(os.path.join(OUT, 'csf_optimal_sequence.npy'), np.array(debm_csf.optimal_sequence))

    # ─── STEP 6: Plasma Subsample DEBM ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 6: Tertiary DEBM (Plasma subsample)")
    print("=" * 70)

    plasma_cols_needed = ['Plasma_NfL', 'Plasma_GFAP']
    plasma_subset_cols = ['DVT_TOTAL_RECALL', 'DVT_DELAYED_RECALL', 'DVS_LNS', 'DVT_SDM',
                          'DVT_SFTANIM', 'DVS_JLO_MSSA', 'MCATOT', 'NP3TOT_BEST',
                          'SCAU_TOTAL', 'RBDSQ_TOTAL'] + plasma_cols_needed

    plasma_all_info = {**{k: BIOMARKERS[k] for k in plasma_subset_cols if k in BIOMARKERS},
                       **{k: FLUID_BIOMARKERS[k] for k in plasma_cols_needed if k in FLUID_BIOMARKERS}}

    pd_plasma = pd_classified[pd_classified[plasma_cols_needed].notna().all(axis=1)].copy()
    hc_plasma = hc_classified[hc_classified[plasma_cols_needed].notna().all(axis=1)].copy()

    pd_plasma_analytical = pd_plasma.sort_values('ST_years_from_bl', ascending=False).drop_duplicates('PATNO', keep='first')
    hc_plasma_analytical = hc_plasma.sort_values('ST_years_from_bl', ascending=False).drop_duplicates('PATNO', keep='first')

    plasma_analytical = pd.concat([pd_plasma_analytical, hc_plasma_analytical], ignore_index=True)
    plasma_analytical['is_HC'] = (plasma_analytical['COHORT_DEFINITION'] == 'Healthy Control').astype(int)
    plasma_analytical = plasma_analytical.merge(pd_worst[['PATNO', 'worst_CI']], on='PATNO', how='left')
    plasma_analytical.loc[plasma_analytical['is_HC'] == 1, 'worst_CI'] = 'HC'

    print(f"Plasma subsample: {len(plasma_analytical)} subjects")
    plasma_biomarker_cols = list(plasma_all_info.keys())
    plasma_debm_data = plasma_analytical[plasma_biomarker_cols + ['is_HC', 'PATNO', 'worst_CI']].copy()
    plasma_hc_mask = plasma_debm_data['is_HC'] == 1

    debm_plasma = DEBM(plasma_all_info, n_bootstrap=N_BOOTSTRAP, random_state=SEED)
    debm_plasma.fit(plasma_debm_data, plasma_hc_mask, plasma_biomarker_cols)

    np.save(os.path.join(OUT, 'plasma_event_probs.npy'), debm_plasma.event_probs)
    np.save(os.path.join(OUT, 'plasma_positional_variance.npy'), debm_plasma.positional_variance)
    np.save(os.path.join(OUT, 'plasma_optimal_sequence.npy'), np.array(debm_plasma.optimal_sequence))

    # ─── STEP 7: Patient Staging ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 7: Patient staging")
    print("=" * 70)

    stages = compute_patient_stage(debm.event_probs, debm.optimal_sequence)
    analytical['DEBM_Stage'] = stages

    print("DEBM Stage distribution:")
    print(pd.crosstab(analytical['worst_CI'], analytical['DEBM_Stage'].astype(int), margins=True))

    analytical.to_csv(os.path.join(OUT, 'analytical_dataset_staged.csv'), index=False)

    # ─── STEP 8: Figures ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 8: Generating figures")
    print("=" * 70)

    # Figure 1: Primary positional variance
    make_pv_figure(debm.positional_variance, debm.optimal_sequence,
                   biomarker_cols, BIOMARKERS, (10, 6),
                   os.path.join(OUT, 'Figure1_Positional_Variance_Primary'))
    print("Saved Figure 1")

    # Figure 2: Event sequence bar chart
    make_sequence_figure(debm.positional_variance, biomarker_cols, BIOMARKERS,
                         os.path.join(OUT, 'Figure2_Event_Sequence_Primary'))
    print("Saved Figure 2")

    # Figure 3: Staging by CI group
    make_staging_figure(analytical, biomarker_cols,
                        os.path.join(OUT, 'Figure3_Staging_by_CI_Group'))
    print("Saved Figure 3")

    # Figure 4: CSF positional variance
    make_pv_figure(debm_csf.positional_variance, debm_csf.optimal_sequence,
                   csf_biomarker_cols, csf_all_info, (12, 7),
                   os.path.join(OUT, 'Figure4_Positional_Variance_CSF'))
    print("Saved Figure 4")

    # Figure 5: Plasma positional variance
    make_pv_figure(debm_plasma.positional_variance, debm_plasma.optimal_sequence,
                   plasma_biomarker_cols, plasma_all_info, (10, 7),
                   os.path.join(OUT, 'Figure5_Positional_Variance_Plasma'))
    print("Saved Figure 5")

    # Figure 6: Event probability heatmap
    make_event_prob_heatmap(analytical, debm, biomarker_cols,
                            debm.optimal_sequence, BIOMARKERS,
                            os.path.join(OUT, 'Figure6_Event_Prob_by_Group'))
    print("Saved Figure 6")

    # Supplementary Figure S1: Mixture model fits
    make_mixture_figure(analytical, biomarker_cols, BIOMARKERS, debm,
                        os.path.join(OUT, 'FigureS1_Mixture_Models'))
    print("Saved Figure S1")

    # ─── STEP 9: Statistical Validation ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 9: Statistical validation")
    print("=" * 70)

    stage_data = analytical[['worst_CI', 'DEBM_Stage']].dropna()

    # Kruskal-Wallis: DEBM stage across CI groups
    groups_for_kw = []
    for grp in ['HC', 'PD-NC', 'PD-MCI_L1', 'PD-MCI', 'PDD']:
        g = stage_data[stage_data['worst_CI'] == grp]['DEBM_Stage'].values
        if len(g) > 0:
            groups_for_kw.append(g)

    kw_stat, kw_p = kruskal(*groups_for_kw)
    print(f"Kruskal-Wallis: H={kw_stat:.2f}, p={kw_p:.2e}")

    # Spearman correlation: ordinal CI group vs DEBM stage
    ci_order = {'HC': 0, 'PD-NC': 1, 'PD-MCI_L1': 2, 'PD-MCI': 3, 'PDD': 4}
    stage_data = stage_data.copy()
    stage_data['ci_ordinal'] = stage_data['worst_CI'].map(ci_order)
    rho, p_rho = spearmanr(stage_data['ci_ordinal'], stage_data['DEBM_Stage'])
    print(f"Spearman (CI group vs DEBM stage): rho={rho:.3f}, p={p_rho:.2e}")

    # Pairwise Mann-Whitney between adjacent groups
    pairs = [('HC', 'PD-NC'), ('PD-NC', 'PD-MCI_L1'),
             ('PD-MCI_L1', 'PD-MCI'), ('PD-MCI', 'PDD')]
    for g1, g2 in pairs:
        s1 = stage_data[stage_data['worst_CI'] == g1]['DEBM_Stage'].values
        s2 = stage_data[stage_data['worst_CI'] == g2]['DEBM_Stage'].values
        if len(s1) > 0 and len(s2) > 0:
            u, p = mannwhitneyu(s1, s2, alternative='less')
            print(f"  {g1} vs {g2}: U={u:.0f}, p={p:.2e}, "
                  f"median diff={np.median(s2)-np.median(s1):.1f}")

    # Stage summary by group
    print("\nDEBM Stage summary by group:")
    for grp in ['HC', 'PD-NC', 'PD-MCI_L1', 'PD-MCI', 'PDD']:
        stages_grp = stage_data[stage_data['worst_CI'] == grp]['DEBM_Stage']
        if len(stages_grp) > 0:
            print(f"  {grp:12s}: N={len(stages_grp):5d}, "
                  f"median={np.median(stages_grp):.1f}, "
                  f"IQR=[{np.percentile(stages_grp, 25):.1f}-"
                  f"{np.percentile(stages_grp, 75):.1f}], "
                  f"mean={np.mean(stages_grp):.2f} +/- {np.std(stages_grp):.2f}")

    # ─── STEP 10: Tables ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 10: Generating tables")
    print("=" * 70)

    # Table 1: Demographics
    demo_cols = {
        'AGE_AT_VISIT': 'Age, years',
        'SEX': 'Sex, male (%)',
        'EDUCYRS': 'Education, years',
        'MCATOT': 'MoCA Total',
        'NP3TOT_BEST': 'MDS-UPDRS Part III',
        'NHY_BEST': 'Hoehn & Yahr',
        'SCAU_TOTAL': 'SCOPA-AUT Total',
        'RBDSQ_TOTAL': 'RBDSQ Total',
        'LEDD_TOTAL_CURRENT': 'LEDD, mg/day',
        'ST_years_from_bl': 'Disease Duration, years',
    }

    table1_rows = []
    for grp in ['HC', 'PD-NC', 'PD-MCI_L1', 'PD-MCI', 'PDD']:
        grp_data = analytical[analytical['worst_CI'] == grp]
        row = {'Group': grp, 'N': len(grp_data)}
        for col, label in demo_cols.items():
            vals = grp_data[col].dropna()
            if col == 'SEX':
                male_pct = (vals == 1).sum() / len(vals) * 100 if len(vals) > 0 else np.nan
                row[label] = f"{male_pct:.1f}%"
            elif col == 'NHY_BEST':
                row[label] = (f"{vals.median():.1f} "
                              f"[{vals.quantile(0.25):.1f}-{vals.quantile(0.75):.1f}]"
                              if len(vals) > 0 else '-')
            else:
                row[label] = f"{vals.mean():.1f} +/- {vals.std():.1f}" if len(vals) > 0 else '-'
        table1_rows.append(row)

    table1 = pd.DataFrame(table1_rows)
    table1.to_csv(os.path.join(OUT, 'Table1_Demographics.csv'), index=False)
    print("Saved Table 1: Demographics")
    print(table1.to_string(index=False))

    # Table 2: Primary DEBM Sequence
    table2_rows = []
    for pos, bm_idx in enumerate(debm.optimal_sequence):
        col = biomarker_cols[bm_idx]
        info = BIOMARKERS[col]
        pos_probs = debm.positional_variance[bm_idx, :]
        mean_pos = np.sum(pos_probs * np.arange(len(pos_probs)))
        mode_pos = np.argmax(pos_probs)
        cumsum = np.cumsum(pos_probs)
        ci_low = np.searchsorted(cumsum, 0.025) + 1
        ci_high = np.searchsorted(cumsum, 0.975) + 1
        confidence = pos_probs[mode_pos]

        table2_rows.append({
            'Rank': pos + 1,
            'Biomarker': info['name'],
            'Domain': info['domain'],
            'Mean Position': f"{mean_pos + 1:.1f}",
            'Mode Position': mode_pos + 1,
            '95% CI': f"[{ci_low}-{ci_high}]",
            'Confidence': f"{confidence:.2f}",
        })

    table2 = pd.DataFrame(table2_rows)
    table2.to_csv(os.path.join(OUT, 'Table2_DEBM_Sequence.csv'), index=False)
    print("\nSaved Table 2: DEBM Sequence")
    print(table2.to_string(index=False))

    # Table 3: CSF Subsample Sequence
    table3_rows = []
    for pos, bm_idx in enumerate(debm_csf.optimal_sequence):
        col = csf_biomarker_cols[bm_idx]
        info = csf_all_info[col]
        pos_probs = debm_csf.positional_variance[bm_idx, :]
        mean_pos = np.sum(pos_probs * np.arange(len(pos_probs)))
        mode_pos = np.argmax(pos_probs)
        cumsum = np.cumsum(pos_probs)
        ci_low = np.searchsorted(cumsum, 0.025) + 1
        ci_high = np.searchsorted(cumsum, 0.975) + 1
        confidence = pos_probs[mode_pos]

        table3_rows.append({
            'Rank': pos + 1,
            'Biomarker': info['name'],
            'Domain': info['domain'],
            'Mean Position': f"{mean_pos + 1:.1f}",
            'Mode Position': mode_pos + 1,
            '95% CI': f"[{ci_low}-{ci_high}]",
            'Confidence': f"{confidence:.2f}",
        })

    table3 = pd.DataFrame(table3_rows)
    table3.to_csv(os.path.join(OUT, 'Table3_DEBM_Sequence_CSF.csv'), index=False)
    print("\nSaved Table 3: CSF Subsample Sequence")
    print(table3.to_string(index=False))

    # ─── STEP 11: Sensitivity Analyses ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 11: Sensitivity analyses")
    print("=" * 70)

    # Sensitivity 1: Stricter -2.0 SD cutoff
    print("\n--- Sensitivity 1: -2.0 SD cutoff ---")
    pd_strict = apply_strict_mds(pd_classified)
    strict_worst = pd_strict.groupby('PATNO')['strict_MCI'].max().reset_index()
    strict_worst.columns = ['PATNO', 'ever_strict_MCI']
    print(f"PD patients with strict MCI at any visit: "
          f"{(strict_worst['ever_strict_MCI']==1).sum()}")

    # Sensitivity 2: Baseline-only DEBM
    print("\n--- Sensitivity 2: Baseline-only DEBM ---")
    bl_pd = pd_classified[pd_classified['EVENT_ID'] == 'BL'].copy()
    bl_hc = hc_classified[hc_classified['EVENT_ID'] == 'BL'].copy()
    bl_combined = pd.concat([bl_pd, bl_hc], ignore_index=True)
    bl_combined['is_HC'] = (bl_combined['COHORT_DEFINITION'] == 'Healthy Control').astype(int)

    bl_debm_data = bl_combined[biomarker_cols + ['is_HC']].copy()
    bl_hc_mask_val = bl_debm_data['is_HC'] == 1

    print(f"Baseline-only sample: {len(bl_combined)} (PD={len(bl_pd)}, HC={len(bl_hc)})")

    debm_bl = DEBM(BIOMARKERS, n_bootstrap=min(500, N_BOOTSTRAP), random_state=SEED)
    debm_bl.fit(bl_debm_data, bl_hc_mask_val, biomarker_cols)

    print("\nSequence comparison (Primary vs Baseline-only):")
    print(f"  Primary: {' -> '.join([BIOMARKERS[biomarker_cols[i]]['name'] for i in debm.optimal_sequence])}")
    print(f"  BL-only: {' -> '.join([BIOMARKERS[biomarker_cols[i]]['name'] for i in debm_bl.optimal_sequence])}")

    primary_ranks = np.zeros(len(biomarker_cols))
    bl_ranks = np.zeros(len(biomarker_cols))
    for pos, idx in enumerate(debm.optimal_sequence):
        primary_ranks[idx] = pos
    for pos, idx in enumerate(debm_bl.optimal_sequence):
        bl_ranks[idx] = pos
    tau, p_tau = kendalltau(primary_ranks, bl_ranks)
    print(f"  Kendall's tau: {tau:.3f}, p={p_tau:.4f}")

    # ─── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nOutput directory: {OUT}")
    print("Files generated:")
    for f in sorted(os.listdir(OUT)):
        fpath = os.path.join(OUT, f)
        if os.path.isfile(fpath):
            size = os.path.getsize(fpath)
            print(f"  {f} ({size/1024:.1f} KB)")


if __name__ == '__main__':
    main()
