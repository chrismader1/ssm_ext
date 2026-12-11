# ssm_ext

Regime-model extensions to [lindermanlab/ssm](https://github.com/lindermanlab/ssm).

Provides uniform fit wrappers and causal filters for rSLDS, SLDS, HMM, and
AR-HMM models, restricted-EM variants of rSLDS and SLDS, sticky (persistence-
biased) transition models, h-step conditional predictive log-likelihood
(CPLL) scoring for the rSLDS-vs-SLDS state-dependence test, and generic
regime-evaluation utilities. Domain-agnostic.

## Installation

```bash
pip install git+https://github.com/chrismader1/ssm_ext.git
```

Pulls `ssm` from the Linderman lab repo automatically.

## Public API

```python
from ssm_ext import (
    # Fit wrappers (uniform signature across model families)
    fit_rSLDS, fit_rSLDS_restricted, fit_rSLDS_restricted_em,
    fit_SLDS, fit_SLDS_restricted, fit_HMM, fit_AR_HMM,

    # Causal (forward-only) inference and predictive scoring
    inference_rSLDS, inference_SLDS, inference_HMM, inference_ARHMM,
    filter_states_causal, causal_cpll_SLDS,

    # h-step CPLL and the rSLDS-vs-SLDS state-dependence test (Test 3)
    causal_cpll_h, fit_null_transitions, t3_pair_scores,

    # Evaluation (synthetic + actual data)
    evaluate_regimes_synthetic, evaluate_regimes_synthetic_kreg,
    evaluate_regimes_actual,

    # Bounds and diagnostics
    max_cpll_causal_bound, compute_stability_margin,

    # Parameter utilities
    print_rSLDS_matrices, get_rSLDS_params, get_rSLDS_args,
    compute_required_w, compute_R_r_from_latents, compute_R_r_from_soft_probs,
    infer_params_from_model, extract_params_records,

    # Initialisation
    fit_kmeans,
)
```

## Key contributions over base ssm

- **Uniform fit API**: `fit_rSLDS`, `fit_SLDS`, `fit_HMM`, `fit_AR_HMM` all
  return the same `(xhat, zhat, elbo, q, mdl)` tuple so downstream code is
  model-agnostic.
- **Restricted EM** (`fit_rSLDS_restricted`, `fit_SLDS_restricted`): fits with
  fixed-or-masked `C, d` emission matrices for interpretable,
  identification-constrained models.
- **Sticky transitions** (`StickyRecurrent`, `StickyRecurrentOnly`,
  `StickyStandard` in `fit.py`): a fixed additive offset `kappa` on the
  self-transition logits (Fox et al. sticky HDP-HMM), on top of the `ssm`
  recurrent / standard transition models.
- **Causal filters** (`inference_rSLDS` / `_HMM` / `_ARHMM`): strictly
  forward-only IMM / alpha-recursion filters. No look-ahead. Returns xhat,
  zhat, gamma, cpll, cpll_oos, and a diagonal-Gaussian upper bound max_cpll.
- **h-step CPLL and Test 3** (`causal_cpll_h`, `t3_pair_scores`): out-of-sample
  h-step conditional predictive log-likelihood of a fitted rSLDS and of its
  matched SLDS (same dynamics and emissions, state-independent transitions),
  the per-batch inputs of the state-dependence test.
- **Generic evaluators**: `evaluate_regimes_{synthetic,actual}` return label-
  invariant classification metrics, changepoint detection stats, stability
  margins, ELBO and CPLL diagnostics. No trading or domain assumptions.

## Citation

If you use this code, please cite:

> Mader, C. (2026). *Unsupervised Financial Regime Detection with Recurrent
> Switching Linear Dynamical Systems.* Johns Hopkins University.
> [paper link / SSRN link].

## Related packages

- [`ssm_trading`](https://github.com/chrismader1/ssm_trading)
  — trading overlay (PnL evaluation, rolling-window gridsearch)
- [`ssm_experiments`](https://github.com/chrismader1/ssm_experiments)
  — reference implementation of the experiments in the paper

## Author

Chris Mader, Johns Hopkins University &lt;cmader2@jh.edu&gt;

## License

MIT.
