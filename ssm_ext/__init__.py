"""
ssm_ext — Regime-model extensions to ssm.

Public API:
  fit:        fit_rSLDS, fit_rSLDS_restricted, fit_rSLDS_restricted_em,
              fit_SLDS, fit_SLDS_restricted, fit_HMM, fit_AR_HMM
  inference:  inference_rSLDS, inference_SLDS, causal_cpll_SLDS,
              inference_HMM, inference_ARHMM,
              causal_cpll_h, fit_null_transitions, t3_pair_scores
  evaluate:   evaluate_regimes_synthetic, evaluate_regimes_actual
  bounds:     max_cpll_causal_bound, compute_stability_margin
  params:     print_rSLDS_matrices, extract_params_records
"""

from .fit import (
    fit_rSLDS, fit_rSLDS_restricted, fit_rSLDS_restricted_em,
    fit_SLDS, fit_SLDS_restricted,
    fit_HMM, fit_AR_HMM,
)
from .inference import (
    inference_rSLDS, inference_SLDS, causal_cpll_SLDS,
    inference_HMM, inference_ARHMM,
    causal_cpll_h, fit_null_transitions, t3_pair_scores,
)
from .evaluate import evaluate_regimes_synthetic, evaluate_regimes_actual
from .bounds import max_cpll_causal_bound, compute_stability_margin
from .params import print_rSLDS_matrices, extract_params_records

__all__ = [
    "fit_rSLDS", "fit_rSLDS_restricted", "fit_rSLDS_restricted_em",
    "fit_SLDS", "fit_SLDS_restricted",
    "fit_HMM", "fit_AR_HMM",
    "inference_rSLDS", "inference_SLDS", "causal_cpll_SLDS",
    "inference_HMM", "inference_ARHMM",
    "causal_cpll_h", "fit_null_transitions", "t3_pair_scores",
    "evaluate_regimes_synthetic", "evaluate_regimes_actual",
    "max_cpll_causal_bound", "compute_stability_margin",
    "print_rSLDS_matrices", "extract_params_records",
]
