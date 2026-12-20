# ssm_ext

Regime-model extensions to [lindermanlab/ssm](https://github.com/lindermanlab/ssm).

Provides uniform fit wrappers and causal filters for rSLDS, SLDS, HMM, and
AR-HMM models, restricted EM for the rSLDS (`transition_kind`="recurrent" |
"standard"; the fixed-transition SLDS is "standard"), sticky (persistence-biased) transition models, h-step conditional predictive log-likelihood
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
    causal_cpll_SLDS,

    # h-step CPLL and the rSLDS-vs-SLDS state-dependence test (Test 3)
    causal_cpll_h, fit_null_transitions, t3_pair_scores,

    # Evaluation (synthetic + actual data)
    evaluate_regimes_synthetic, evaluate_regimes_actual,

    # Bounds and diagnostics
    max_cpll_causal_bound, compute_stability_margin,

    # Parameter utilities
    print_rSLDS_matrices, extract_params_records,
)
```

## Key contributions over base ssm

- **Uniform fit API**: `fit_rSLDS`, `fit_SLDS`, `fit_HMM`, `fit_AR_HMM` all
  return the same `(xhat, zhat, elbo, q, mdl)` tuple so downstream code is
  model-agnostic.
- **Restricted fits** with fixed-or-masked `C, d` emission matrices for
  interpretable, identification-constrained models: closed-form
  `fit_rSLDS_restricted` / `fit_SLDS_restricted`, and the EM fitter
  `fit_rSLDS_restricted_em(transition_kind="recurrent" | "standard")`, whose
  `"standard"` setting is the fixed-transition SLDS.
- **Sticky transitions** (`StickyRecurrent`, `StickyRecurrentOnly`,
  `StickyStandard` in `fit.py`): a fixed additive offset `kappa` on the
  self-transition logits (logit analogue of the Fox et al. 2011 sticky prior), on top of the `ssm`
  recurrent / standard transition models.
- **Causal inference**: `inference_rSLDS` / `_SLDS` give out-of-sample labels
  from expanding-window smoothing (the label for day t is the last label of the
  smoother on y[0:t], so no look-ahead); `inference_HMM` / `_ARHMM` use a forward
  filter. One-step CPLL comes from a forward (GPB1) filter. Returns xhat, zhat,
  gamma, cpll, cpll_oos, max_cpll, mdl.
- **h-step CPLL and Test 3** (`causal_cpll_h`, `t3_pair_scores`): out-of-sample
  h-step conditional predictive log-likelihood of a fitted rSLDS and of its
  matched SLDS (same dynamics and emissions, state-independent transitions),
  the per-batch inputs of the state-dependence test.
- **Generic evaluators**: `evaluate_regimes_{synthetic,actual}` return label-
  invariant classification metrics, changepoint detection stats, stability
  margins, ELBO and CPLL diagnostics. No trading or domain assumptions.

## Citation

If you use this code, please cite:

> Mader, C. (2026). *Regime-Switching Dynamics in Financial Markets: A
> Restricted rSLDS Framework with Out-of-Sample Validation.* Johns Hopkins
> University.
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
