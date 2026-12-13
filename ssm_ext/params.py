# params.py

import numpy as np
import json
from scipy.special import logsumexp

from ._utils import effective_log_Ps


def print_rSLDS_matrices(model, restricted=False, dt=None, latent_names=None):

    print("\n========== FITTED MODEL ==========\n")

    def pmat(arr, label, semantic_key):
        # Shape strings for the printed header:
        semantic_shape_str = {
            "Cs": "(K, N, D)",
            "ds": "(K, N)",
            "inv_etas": "(K, N)",
            "As": "(K, D, D)",
            "bs": "(K, D)",
            "sigmasq": "(K, D)",
            "Rs": "(K, D)",
            "r": "(K,)",
            "log_Ps": "(K, K)",
        }[semantic_key]
        print(f"{label}  {semantic_shape_str} = {arr.shape}")
        K = arr.shape[0]
        if arr.ndim == 3:
            rows = arr.shape[1]
            cols = arr.shape[2]
            for r in range(rows):
                line = ""
                for k in range(K):
                    row_str = " ".join(f"{arr[k, r, c]: .4f}" for c in range(cols))
                    line += f"[{row_str}]    "
                print(line)
        elif arr.ndim == 2:
            for k in range(K):
                row_str = " ".join(f"{arr[k, c]: .4f}" for c in range(arr.shape[1]))
                print(f"[{row_str}]", end="    ")
            print()
        elif arr.ndim == 1:
            row_str = " ".join(f"{arr[k]: .4f}" for k in range(K))
            print(f"[{row_str}]")
        print()

    # Matrix dumps
    pmat(model.emissions.Cs, "Cs", "Cs")
    pmat(model.emissions.ds, "ds", "ds")
    pmat(model.emissions.inv_etas, "inv_etas", "inv_etas")
    pmat(model.dynamics.As, "As", "As")
    pmat(model.dynamics.bs, "bs", "bs")
    pmat(model.dynamics.sigmasq, "sigmasq", "sigmasq")
    if hasattr(model.transitions, "Rs"):
        pmat(model.transitions.Rs, "Rs", "Rs")
    if getattr(model.transitions, "r", None) is not None:
        pmat(model.transitions.r, "r", "r")
    if getattr(model.transitions, "log_Ps", None) is not None:
        pmat(model.transitions.log_Ps, "log_Ps", "log_Ps")

    # Regime-type classification
    print("Dynamics: xₜ = a⋅xₜ₋₁ + b + ε")
    print()
    print("Inferred Regime Types:")
    K = model.dynamics.As.shape[0]
    D = model.dynamics.As.shape[1]

    for k in range(K):
        a_vals = np.array([model.dynamics.As[k, d, d] for d in range(D)])
        b_vals = np.array([model.dynamics.bs[k, d] for d in range(D)])

        a_zero = np.allclose(a_vals, 0, atol=1e-2)
        a_one = np.allclose(a_vals, 1.0, atol=1e-2)
        a_ar1 = np.all(np.abs(a_vals) < 1.0)
        b_zero = np.allclose(b_vals, 0.0, atol=1e-4)

        if a_zero and b_zero:
            eqn = "xₜ = ε        (white_noise)"
        elif a_zero and not b_zero:
            eqn = "xₜ = b + ε    (iid_drift)"
        elif a_ar1 and b_zero:
            eqn = "xₜ = a xₜ₋₁ + ε    (ar1)"
        elif a_ar1 and not b_zero:
            eqn = "xₜ = a xₜ₋₁ + b + ε    (ar1_drift)"
        elif a_one and b_zero:
            eqn = "xₜ = xₜ₋₁ + ε    (rw)"
        elif a_one and not b_zero:
            eqn = "xₜ = xₜ₋₁ + b + ε    (rw_drift)"
        else:
            eqn = "Unclassified"

        print(f"Regime {k}:  {eqn}")
    print("\n")

    # Restricted-only extras below.
    if not restricted:
        return

    # Otherwise, add interpretable AR(1) parameters for restricted models.
    As = model.dynamics.As  # (K, D, D), assumed diagonal
    bs = model.dynamics.bs  # (K, D)
    sig2 = model.dynamics.sigmasq  # (K, D)
    K, D, _ = As.shape
    eps = 1e-8

    print()
    print("-------------------------------------------------")
    print("Interpretable AR(1) parameters (restricted=True) ")
    print("-------------------------------------------------")
    if latent_names is None:
        latent_names = [f"latent{d}" for d in range(D)]

    for k in range(K):
        print(f"Regime {k}:")
        for d in range(D):
            rho = As[k, d, d]
            b = bs[k, d]
            mu = (b / (1.0 - rho)) if abs(1.0 - rho) > eps else float("nan")
            s2 = sig2[k, d]
            if rho > 0 and abs(rho) < 1:
                hl_steps = float(np.log(2.0) / abs(np.log(rho)))
            else:
                hl_steps = float("inf")
            if (dt is not None and np.isfinite(hl_steps)):
                hl_years = (hl_steps * dt)
            else:
                hl_years = float("nan")
            var_stat = (s2 / (1.0 - rho**2)) if abs(rho) < 1 else float("nan")
            name = latent_names[d] if d < len(latent_names) else f"latent{d}"
            print(
                f"  {name:>10s}: rho={rho: .4f}, mu={mu: .6f}, sigma2={s2: .6e}, "
                f"half_life_steps={hl_steps: .2f}, half_life_years={hl_years: .4f}, "
                f"var_stat={var_stat: .6e}"
            )
        print()


def extract_params_records(model, model_type, K, D, N, batch_id):
    """
    Extract per-regime fitted parameters from a fitted model into a list of
    dicts (one per regime). Identifier columns (security/config/dates/etc) are
    added by the caller; this function only emits the parameter columns.

    Returns: list of K dicts, each with keys
        regime, model_type,
        rho, A_full, b, mu, sigmasq, Rs, r, Cs, ds, inv_etas,
                                               (rSLDS/SLDS-applicable; HMM/AR-HMM -> None/NaN)
        A_obs, b_obs,                          (AR-HMM-applicable; others -> None)
        transition_self, log_pi0, log_Ps
    Variable-length values are JSON-encoded strings.
    """
    out = []
    log_pi0_full = np.asarray(model.init_state_distn.log_pi0, dtype=float)
    log_pi0_full = log_pi0_full - logsumexp(log_pi0_full)  # normalised

    if model_type in ("rslds", "rslds_restricted"):
        As       = np.asarray(model.dynamics.As,      dtype=float)   # (K, D, D)
        bs       = np.asarray(model.dynamics.bs,      dtype=float)   # (K, D)
        sigmasq  = np.asarray(model.dynamics.sigmasq, dtype=float)   # (K, D)
        # Rs exists only on recurrent transition classes; a restricted fit with
        # transition_kind="standard" (fixed-transition SLDS) has none.
        _Rs_attr = getattr(model.transitions, "Rs", None)
        Rs       = (np.asarray(_Rs_attr, dtype=float) if _Rs_attr is not None
                    else np.full((K, As.shape[1]), np.nan))              # (K, D)
        # transition family: recurrent_only carries r (gate bias); the full
        # recurrent class carries log_Ps (+ kappa). Read both defensively.
        _r_attr  = getattr(model.transitions, "r", None)
        r_vec    = (np.asarray(_r_attr, dtype=float) if _r_attr is not None
                    else np.full(K, np.nan))
        # EFFECTIVE matrix from the class: Sticky*.effective_log_Ps folds the
        # additive kappa into log_Ps; plain ssm classes give normalised log_Ps;
        # recurrent_only gives None.
        lp_eff = effective_log_Ps(model.transitions, K)
        Cs       = np.asarray(model.emissions.Cs,     dtype=float)   # (1,N,D) or (K,N,D)
        ds       = np.asarray(model.emissions.ds,     dtype=float)   # (1,N) or (K,N)
        invE     = np.asarray(model.emissions.inv_etas, dtype=float) # (1,N) or (K,N)
        shared   = (Cs.shape[0] == 1)        # one shared subspace vs K per-regime
        eps = 1e-8
        for k in range(K):
            rho_k = np.diag(As[k])                                   # (D,)
            b_k   = bs[k]                                            # (D,)
            denom = np.where(np.abs(1.0 - rho_k) > eps, 1.0 - rho_k, np.nan)
            mu_k  = b_k / denom                                      # (D,)
            sig_k = sigmasq[k]                                       # (D,)
            Rs_k  = Rs[k]                                            # (D,)
            C_k    = Cs[0]   if shared else Cs[k]
            d_k    = ds[0]   if shared else ds[k]
            invE_k = invE[0] if shared else invE[k]
            out.append({
                "regime":          int(k),
                "model_type":      model_type,
                "rho":             json.dumps(rho_k.tolist()),
                # Full dynamics matrix A_k. `rho` is only the diagonal, which is
                # lossless ONLY for fits that enforce diagonal dynamics (the
                # *_restricted paths). Unrestricted fit_rSLDS / fit_SLDS pass
                # dynamics="diagonal_gaussian", which constrains the process
                # NOISE, not A, so off-diagonals appear after the first M-step;
                # the full matrix is stored so those fits remain
                # reconstructable from this file. D <= 4, so this is cheap.
                "A_full":          json.dumps(As[k].tolist()),
                "b":               json.dumps(b_k.tolist()),
                "mu":              json.dumps(mu_k.tolist()),
                "sigmasq":         json.dumps(sig_k.tolist()),
                "Rs":              json.dumps(Rs_k.tolist()),
                "r":               float(r_vec[k]),
                "Cs":              json.dumps(C_k.tolist()),
                "ds":              json.dumps(d_k.tolist()),
                "inv_etas":        json.dumps(invE_k.tolist()),
                "A_obs":           None,
                "b_obs":           None,
                "transition_self": (float(np.exp(lp_eff[k, k]))
                                    if lp_eff is not None else float("nan")),
                "log_pi0":         float(log_pi0_full[k]),
                "log_Ps":          (json.dumps(lp_eff[k].tolist())
                                    if lp_eff is not None else None),
            })
        return out

    if model_type in ("slds", "slds_restricted"):
        As       = np.asarray(model.dynamics.As,      dtype=float)   # (K, D, D)
        bs       = np.asarray(model.dynamics.bs,      dtype=float)   # (K, D)
        sigmasq  = np.asarray(model.dynamics.sigmasq, dtype=float)   # (K, D)
        log_Ps   = np.asarray(model.transitions.log_Ps, dtype=float) # (K, K)
        log_Ps   = log_Ps - logsumexp(log_Ps, axis=1, keepdims=True)
        Cs       = np.asarray(model.emissions.Cs,     dtype=float)
        ds       = np.asarray(model.emissions.ds,     dtype=float)
        invE     = np.asarray(model.emissions.inv_etas, dtype=float)
        shared   = (Cs.shape[0] == 1)        # one shared subspace vs K per-regime
        eps = 1e-8
        for k in range(K):
            rho_k = np.diag(As[k])
            b_k   = bs[k]
            denom = np.where(np.abs(1.0 - rho_k) > eps, 1.0 - rho_k, np.nan)
            mu_k  = b_k / denom
            sig_k = sigmasq[k]
            C_k    = Cs[0]   if shared else Cs[k]
            d_k    = ds[0]   if shared else ds[k]
            invE_k = invE[0] if shared else invE[k]
            out.append({
                "regime":          int(k),
                "model_type":      model_type,
                "rho":             json.dumps(rho_k.tolist()),
                # Full dynamics matrix A_k. `rho` is only the diagonal, which is
                # lossless ONLY for fits that enforce diagonal dynamics (the
                # *_restricted paths). Unrestricted fit_rSLDS / fit_SLDS pass
                # dynamics="diagonal_gaussian", which constrains the process
                # NOISE, not A, so off-diagonals appear after the first M-step;
                # the full matrix is stored so those fits remain
                # reconstructable from this file. D <= 4, so this is cheap.
                "A_full":          json.dumps(As[k].tolist()),
                "b":               json.dumps(b_k.tolist()),
                "mu":              json.dumps(mu_k.tolist()),
                "sigmasq":         json.dumps(sig_k.tolist()),
                "Rs":              None,
                "r":               float("nan"),
                "Cs":              json.dumps(C_k.tolist()),
                "ds":              json.dumps(d_k.tolist()),
                "inv_etas":        json.dumps(invE_k.tolist()),
                "A_obs":           None,
                "b_obs":           None,
                "transition_self": float(np.exp(log_Ps[k, k])),
                "log_pi0":         float(log_pi0_full[k]),
                "log_Ps":          json.dumps(log_Ps[k].tolist()),
            })
        return out

    if model_type == "hmm":
        mus      = np.asarray(model.observations.mus,     dtype=float)   # (K, N)
        sigmasq  = np.asarray(model.observations.sigmasq, dtype=float)   # (K, N)
        P        = np.asarray(model.transitions.transition_matrix, dtype=float)  # (K, K)
        for k in range(K):
            out.append({
                "regime":          int(k),
                "model_type":      model_type,
                "rho":             None,
                "A_full":          None,
                "b":               None,
                "mu":              json.dumps(mus[k].tolist()),
                "sigmasq":         json.dumps(sigmasq[k].tolist()),
                "Rs":              None,
                "r":               float("nan"),
                "Cs":              None,
                "ds":              None,
                "inv_etas":        None,
                "A_obs":           None,
                "b_obs":           None,
                "transition_self": float(P[k, k]),
                "log_pi0":         float(log_pi0_full[k]),
                "log_Ps":          None,
            })
        return out

    if model_type == "arhmm":
        A_obs    = np.asarray(model.observations.As,      dtype=float)   # (K, N, N)
        b_obs    = np.asarray(model.observations.bs,      dtype=float)   # (K, N)
        sigmasq  = np.asarray(model.observations.sigmasq, dtype=float)   # (K, N)
        P        = np.asarray(model.transitions.transition_matrix, dtype=float)  # (K, K)
        for k in range(K):
            out.append({
                "regime":          int(k),
                "model_type":      model_type,
                "rho":             None,
                "A_full":          None,
                "b":               None,
                "mu":              None,
                "sigmasq":         json.dumps(sigmasq[k].tolist()),
                "Rs":              None,
                "r":               float("nan"),
                "Cs":              None,
                "ds":              None,
                "inv_etas":        None,
                "A_obs":           json.dumps(A_obs[k].tolist()),
                "b_obs":           json.dumps(b_obs[k].tolist()),
                "transition_self": float(P[k, k]),
                "log_pi0":         float(log_pi0_full[k]),
                "log_Ps":          None,
            })
        return out

    raise ValueError(f"extract_params_records: unsupported model_type {model_type!r}")
