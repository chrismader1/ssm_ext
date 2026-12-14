# inference.py

import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from ._utils import _lse, _mvn_logpdf, effective_log_Ps
from .bounds import max_cpll_causal_bound


# ---------------------------------------------------------------
# rSLDS Inference
# ---------------------------------------------------------------

def _transition_kind(mdl):
    """'recurrent' (log_Ps + Rs), 'recurrent_only' (Rs + r) or 'standard'."""
    tr = mdl.transitions
    if hasattr(tr, "Rs") and hasattr(tr, "log_Ps"):
        return "recurrent"
    if hasattr(tr, "Rs") and hasattr(tr, "r"):
        return "recurrent_only"
    return "standard"


def _causal_inference(mdl, y, T_train, cadence, train_states=None):
    """Shared core of inference_rSLDS / inference_SLDS.

    One pass of the causal GPB1 filter (causal_cpll_h, h = 1) gives the CPLL
    and, at every t, the filtered regime probabilities p(z_t | y_0..t) and the
    collapsed filtered latent mean.
      * OOS (t >= T_train): the decision for a block starting at day t uses
        the filtered state at t - 1 (data up to t - 1 only), held for
        `cadence` days. Strictly causal.
      * Training portion (t < T_train): the fit's own posterior when given
        (train_states = (xhat, zhat, gamma) on y[:T_train]); otherwise the
        filtered values at t.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T = y.shape[0]
    T_train = int(T_train)
    cadence = int(cadence)
    assert cadence >= 1, f"cadence must be >= 1, got {cadence}"
    assert 0 <= T_train <= T, f"T_train={T_train} out of range for T={T}"
    K = int(mdl.K)

    kind = _transition_kind(mdl)
    log_Ps = effective_log_Ps(mdl.transitions, K) if kind == "standard" else None
    cpll, cpll_oos, g_f, m_f = causal_cpll_h(
        mdl, y, T_train, h=1, transition_kind=kind, log_Ps=log_Ps,
        return_filter=True)

    xhat = m_f.copy()
    gamma = g_f.copy()
    zhat = np.argmax(g_f, axis=1).astype(int)

    if train_states is not None and T_train > 0:
        x_tr, z_tr, g_tr = train_states
        assert len(z_tr) == T_train, (
            f"train_states length {len(z_tr)} != T_train {T_train}")
        xhat[:T_train] = np.asarray(x_tr, dtype=float)
        zhat[:T_train] = np.asarray(z_tr, dtype=int)
        gamma[:T_train] = np.asarray(g_tr, dtype=float)

    block_start = max(T_train, 1)
    while block_start < T:
        block_end = min(block_start + cadence, T)
        xhat[block_start:block_end] = m_f[block_start - 1]
        gamma[block_start:block_end] = g_f[block_start - 1]
        zhat[block_start:block_end] = int(np.argmax(g_f[block_start - 1]))
        block_start = block_end

    # causal label for EVERY t (training portion included): the filtered regime
    # at t - 1 (data up to t - 1), the same convention as the OOS labels; used
    # for regime statistics consistent with the OOS decision labels
    zhat_causal = np.r_[int(np.argmax(g_f[0])),
                        np.argmax(g_f[:-1], axis=1)].astype(int)

    max_cpll = max_cpll_causal_bound(y, reg_scale=1e-8)
    return {"xhat": xhat, "zhat": zhat, "gamma": gamma,
            "zhat_causal": zhat_causal,
            "cpll": float(cpll), "cpll_oos": float(cpll_oos),
            "max_cpll": float(max_cpll), "mdl": mdl}


def inference_rSLDS(px, mdl, y, T_train, cadence, dt=1/252, display=False,
                    train_states=None):
    """
    OOS inference for a fitted rSLDS: strictly causal and cadence-stepped,
    from the causal GPB1 switching filter (see _causal_inference). The label
    and regime probabilities for an OOS day t are the filtered values given
    data up to t - 1. CPLL: causal one-step predictive log-likelihood of the
    same filter; cpll_oos sums t >= T_train.

    Parameters
    ----------
    mdl : fitted ssm.SLDS
    y : np.ndarray, shape (T, N) or (T,)
    T_train : int, length of the training (in-sample) portion
    cadence : int, OOS days per decision (labels held between decisions)
    train_states : optional (xhat, zhat, gamma) of the fit's posterior on
        y[:T_train], used for the training portion
    px, dt, display : unused; kept for signature parity across inference_*.

    Returns
    -------
    {xhat, zhat, gamma, cpll, cpll_oos, max_cpll, mdl}
    """
    return _causal_inference(mdl, y, T_train, cadence, train_states)


def causal_cpll_rSLDS(mdl, y, T_split):
    """
    Causal one-step predictive log-likelihood of a fitted rSLDS. The full
    recurrent class (log_Ps + Rs + kappa; the study's default) is dispatched to
    causal_cpll_h(h=1); otherwise the body scores the recurrent_only gate
    (Rs, r). Standard-transition models are scored by inference_SLDS
    (causal_cpll_h, standard branch). Look-ahead-free GPB1 switching filter: the
    predictive density of y_t uses only data up to t-1.

    Returns (cpll, cpll_oos), summed over t = 1 .. T-1 and t = T_split .. T-1.
    Same units/scale as inference_HMM / inference_ARHMM cpll (observation-space
    one-step predictive log density of y_t).

    -------------------------------------------------------------------------
    NUMERICS
    -------------------------------------------------------------------------
    1. INIT.  P0 is a BOUNDED, dynamics-based prior — the per-latent stationary
       variance Qd/(1-rho^2) (clipped for |rho|>=1), taken as the median over
       regimes. This is principled (it is the model's own stationary spread)
       and cannot be inflated by a poorly-conditioned emission. The latent mean
       is still seeded from y_0 by least squares, but with an explicit rcond so
       a near-singular C0 cannot send m0 to infinity.

    2. PREDICTIVE DENSITY.  Robust Cholesky with adaptive jitter and a log-det
       from the Cholesky factor — no explicit inverse, no NaN/Inf from a
       singular S. A genuinely huge S still yields a correctly very-negative
       log density (honest: that fit really did predict badly).

    3. KALMAN UPDATE.  Gain via solve(), not inv(); covariances symmetrized.

    4. OVERFLOW GUARD ONLY.  The collapsed P has its eigenvalues capped at a
       large finite ceiling (P_CEIL). This is NOT a fit rescue and NOT result
       flattering: it engages only once the variance is already astronomically
       large (a divergent fit), and merely keeps the score a large-but-finite
       very-negative number instead of Inf/NaN that would poison the sum. A
       model that diverges still scores as badly as it should.

    The guards never engage for well-conditioned fits.
    """
    # Full recurrent transitions (log_Ps + Rs, e.g. StickyRecurrent) are scored
    # by the shared-core h-step scorer at h=1, which carries the regime belief
    # and includes kappa. The body below is the recurrent_only gate.
    _tr = mdl.transitions
    if hasattr(_tr, "log_Ps") and hasattr(_tr, "Rs"):
        return causal_cpll_h(mdl, y, T_split, h=1, transition_kind="recurrent")

    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T, N = y.shape
    K = int(mdl.K)
    D = int(mdl.D)

    As   = np.asarray(mdl.dynamics.As, dtype=float)        # (K, D, D)
    bs   = np.asarray(mdl.dynamics.bs, dtype=float)        # (K, D)
    Qd   = np.clip(np.asarray(mdl.dynamics.sigmasq, dtype=float), 1e-12, None)  # (K, D)
    Rs   = np.asarray(mdl.transitions.Rs, dtype=float)     # (K, D)
    rvec = np.asarray(mdl.transitions.r, dtype=float)      # (K,)
    Cs   = np.asarray(mdl.emissions.Cs, dtype=float)       # (Kc, N, D)
    ds   = np.asarray(mdl.emissions.ds, dtype=float)       # (Kc, N)
    invE = np.asarray(mdl.emissions.inv_etas, dtype=float) # (Ke, N)

    def _erow(arr, k):
        arr = np.asarray(arr)
        if arr.ndim == 1:
            return arr
        return arr[0] if arr.shape[0] == 1 else arr[k]

    # ---- numerical constants ----
    P_CEIL = 1e10          # overflow guard on latent-covariance eigenvalues
    P_FLOOR = 1e-12        # keep covariances strictly PD
    JIT0   = 1e-9          # base jitter for the predictive covariance
    eyeD = np.eye(D)
    eyeN = np.eye(N)
    LOG2PI = np.log(2.0 * np.pi)

    def _safe_mvn_logpdf(x, mean, cov):
        """log N(x | mean, cov) via jittered Cholesky. Honest large-negative
        for a huge/degenerate cov; never NaN/Inf."""
        S = 0.5 * (cov + cov.T)
        scale = max(1.0, np.trace(S) / max(N, 1))
        jit = JIT0 * scale
        L = None
        for _ in range(8):
            try:
                L = np.linalg.cholesky(S + jit * eyeN)
                break
            except np.linalg.LinAlgError:
                jit *= 10.0
        if L is None:
            return -1e12  # fully degenerate; honest floor, finite
        diff = x - mean
        z = np.linalg.solve(L, diff)              # L z = diff  -> z = L^{-1} diff
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        return -0.5 * (N * LOG2PI + logdet + float(z @ z))

    def _cap_cov(P):
        """Symmetrize and cap eigenvalues into [P_FLOOR, P_CEIL]."""
        P = 0.5 * (P + P.T)
        ev, V = np.linalg.eigh(P)
        ev = np.clip(ev, P_FLOOR, P_CEIL)
        return (V * ev) @ V.T

    # ---- bounded, dynamics-based prior over x_0 (NOT pinv(C0)-propagated) ----
    rho_diag = np.stack([np.clip(np.abs(np.diag(As[k])), 0.0, 0.999)
                         for k in range(K)])               # (K, D)
    stat_var = Qd / (1.0 - rho_diag ** 2)                  # (K, D) stationary spread
    P0_diag = np.clip(np.median(stat_var, axis=0), P_FLOOR, P_CEIL)
    P = np.diag(P0_diag)

    C0 = Cs[0]
    d0 = ds[0]
    m, *_ = np.linalg.lstsq(C0, y[0] - d0, rcond=1e-6)     # guarded least-squares seed

    cpll = 0.0
    cpll_oos = 0.0
    for t in range(1, T):
        # gate at the filtered mean (point approximation; gate nonlinear in x)
        log_pz = Rs @ m + rvec
        log_pz = log_pz - logsumexp(log_pz)

        comp_ll = np.empty(K)
        m_upd = np.empty((K, D))
        P_upd = np.empty((K, D, D))
        for k in range(K):
            mpk = As[k] @ m + bs[k]
            Ppk = As[k] @ P @ As[k].T + np.diag(Qd[k])
            Ppk = 0.5 * (Ppk + Ppk.T)
            Ck = _erow(Cs, k)
            dk = _erow(ds, k)
            Rk = np.diag(np.exp(_erow(invE, k)))
            yhat = Ck @ mpk + dk
            S = Ck @ Ppk @ Ck.T + Rk
            comp_ll[k] = _safe_mvn_logpdf(y[t], yhat, S)
            # Kalman gain Kg = Ppk Ck^T S^{-1}, via solve on the symmetrized S
            Ssym = 0.5 * (S + S.T) + 1e-10 * eyeN
            Kg = np.linalg.solve(Ssym, Ck @ Ppk).T          # (D, N)
            m_upd[k] = mpk + Kg @ (y[t] - yhat)
            Pk = (eyeD - Kg @ Ck) @ Ppk
            P_upd[k] = 0.5 * (Pk + Pk.T)

        joint = log_pz + comp_ll
        denom = logsumexp(joint)
        cpll += float(denom)
        if t >= T_split:
            cpll_oos += float(denom)

        w = np.exp(joint - denom)
        m_new = np.sum(w[:, None] * m_upd, axis=0)
        P_new = np.zeros((D, D))
        for k in range(K):
            dmk = (m_upd[k] - m_new)[:, None]
            P_new += w[k] * (P_upd[k] + dmk @ dmk.T)
        P = _cap_cov(P_new)           # symmetrize + overflow guard
        m = m_new

    return cpll, cpll_oos


def inference_HMM(px, mdl, y, T_split, dt=1/252, display=False):
    """
    Causal inference for a fitted diagonal-Gaussian HMM.

    Strictly forward-only filter (alphas normalised per step).
    Uses the learned per-regime means (mus), variances (sigmasq), and
    stationary transition matrix. Initial state distribution pi0 from log_pi0.

    Returns {xhat, zhat, gamma, cpll, cpll_oos, max_cpll, mdl} with xhat == y (identity).
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T, N = y.shape

    # --- learned params ---
    K = int(mdl.K)
    mus    = np.asarray(mdl.observations.mus,     dtype=float)  # (K, N)
    sigma2 = np.clip(np.asarray(mdl.observations.sigmasq, dtype=float), 1e-12, None)  # (K, N)
    P      = np.asarray(mdl.transitions.transition_matrix, dtype=float)  # (K, K)
    log_pi0 = np.asarray(mdl.init_state_distn.log_pi0, dtype=float)
    log_pi0 = log_pi0 - _lse(log_pi0)

    # --- per-timestep emission log-likelihoods log p(y_t | z_t=k) ---
    #     (diagonal Gaussian)
    #     log N(y_t | mus[k], diag(sigma2[k]))
    # shape: (T, K)
    def _log_emit(yt):
        diffs = yt[None, :] - mus                              # (K, N)
        return -0.5 * np.sum(diffs**2 / sigma2 + np.log(2.0 * np.pi * sigma2), axis=1)

    # --- causal forward filter ---
    # gamma[t, k] = p(z_t = k | y[0:t+1])
    # cpll: Σ_{t=1}^{T-1} log p(y_t | y[0:t]) = Σ log Σ_k pred[t, k] * L[t, k]
    gamma = np.zeros((T, K))
    cpll  = 0.0
    cpll_oos = 0.0

    # t = 0
    log_em0 = _log_emit(y[0])
    log_alpha = log_pi0 + log_em0                              # (K,)
    log_Z0 = _lse(log_alpha)
    gamma[0] = np.exp(log_alpha - log_Z0)

    # t = 1 ... T-1
    for t in range(1, T):
        # predictive: pred[k] = Σ_i gamma[t-1, i] * P[i, k]
        pred = gamma[t-1] @ P                                  # (K,)
        log_em = _log_emit(y[t])
        log_w_new = np.log(np.maximum(pred, 1e-300)) + log_em
        log_Z = _lse(log_w_new)
        gamma[t] = np.exp(log_w_new - log_Z)
        cpll += float(log_Z)
        if t >= T_split:
            cpll_oos += float(log_Z)

    zhat = np.argmax(gamma, axis=1).astype(int)
    xhat = y.copy()                                            # identity
    max_cpll = max_cpll_causal_bound(y, reg_scale=1e-8)

    return {"xhat": xhat, "zhat": zhat, "gamma": gamma,
            "cpll": float(cpll), "cpll_oos": float(cpll_oos),
            "max_cpll": float(max_cpll), "mdl": mdl}


def inference_ARHMM(px, mdl, y, T_split, dt=1/252, display=False, cadence=1):
    """
    Causal inference for a fitted diagonal-Gaussian AR-HMM.

    Strictly forward-only filter. Uses per-regime VAR(1) matrices (As),
    intercepts (bs), diagonal innovation variances (sigmasq), and the
    stationary transition matrix.

    At t = 0 there is no y_{t-1}; emission log-lik uses the intercept alone
    (b_k, sigmasq_k).

    OOS labels follow the same decision convention as inference_rSLDS /
    inference_SLDS: the label and posterior for a block starting at day t are
    the filtered values at t-1 (data up to t-1 only), held for `cadence` days.
    Training labels (t < T_split) are the filtered values. CPLL is unaffected.

    Returns {xhat, zhat, gamma, cpll, cpll_oos, max_cpll, mdl} with xhat == y (identity).
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T, N = y.shape

    # --- learned params ---
    K = int(mdl.K)
    As_obs   = np.asarray(mdl.observations.As,      dtype=float)    # (K, N, N)
    bs_obs   = np.asarray(mdl.observations.bs,      dtype=float)    # (K, N)
    sigma2   = np.clip(np.asarray(mdl.observations.sigmasq, dtype=float), 1e-12, None)  # (K, N)
    P        = np.asarray(mdl.transitions.transition_matrix, dtype=float)  # (K, K)
    log_pi0  = np.asarray(mdl.init_state_distn.log_pi0, dtype=float)
    log_pi0  = log_pi0 - _lse(log_pi0)

    # --- t = 0 emission (no y_{t-1}; use intercept b_k) ---
    def _log_emit_t0(y0):
        diffs = y0[None, :] - bs_obs                           # (K, N)
        return -0.5 * np.sum(diffs**2 / sigma2 + np.log(2.0 * np.pi * sigma2), axis=1)

    # --- t >= 1 emission: mu_k(t) = As[k] @ y_{t-1} + bs[k] ---
    def _log_emit(yt, y_prev):
        mu_k = np.einsum('knm,m->kn', As_obs, y_prev) + bs_obs  # (K, N)
        diffs = yt[None, :] - mu_k
        return -0.5 * np.sum(diffs**2 / sigma2 + np.log(2.0 * np.pi * sigma2), axis=1)

    gamma = np.zeros((T, K))
    cpll  = 0.0
    cpll_oos = 0.0

    # t = 0
    log_em0 = _log_emit_t0(y[0])
    log_alpha = log_pi0 + log_em0
    log_Z0 = _lse(log_alpha)
    gamma[0] = np.exp(log_alpha - log_Z0)

    for t in range(1, T):
        pred = gamma[t-1] @ P                                  # (K,)
        log_em = _log_emit(y[t], y[t-1])
        log_w_new = np.log(np.maximum(pred, 1e-300)) + log_em
        log_Z = _lse(log_w_new)
        gamma[t] = np.exp(log_w_new - log_Z)
        cpll += float(log_Z)
        if t >= T_split:
            cpll_oos += float(log_Z)

    # decision convention for OOS days: block starting at t uses the filtered
    # posterior at t-1 (known before day t's return), held for `cadence` days
    gamma_filt = gamma.copy()
    block_start = max(int(T_split), 1)
    while block_start < T:
        block_end = min(block_start + int(cadence), T)
        gamma[block_start:block_end] = gamma_filt[block_start - 1]
        block_start = block_end

    zhat = np.argmax(gamma, axis=1).astype(int)
    xhat = y.copy()                                            # identity
    max_cpll = max_cpll_causal_bound(y, reg_scale=1e-8)

    # causal label for every t: filtered regime at t - 1 (as inference_rSLDS)
    zhat_causal = np.r_[int(np.argmax(gamma_filt[0])),
                        np.argmax(gamma_filt[:-1], axis=1)].astype(int)

    return {"xhat": xhat, "zhat": zhat, "gamma": gamma,
            "zhat_causal": zhat_causal,
            "cpll": float(cpll), "cpll_oos": float(cpll_oos),
            "max_cpll": float(max_cpll), "mdl": mdl}


# ----------------------------------------------------------------------------
# causal_cpll_SLDS — true causal one-step predictive LL for a standard SLDS
#
# Same model as causal_cpll_h(transition_kind="standard", h=1) but with its own
# numerics: P0/m0 from pinv(C0), explicit inverse, no eigenvalue cap. Gate:
# log_bz_pred = logsumexp(log_bz + log_Ps, axis=0) (Markov chain on z).
# Not used for scoring: inference_SLDS calls the shared causal_cpll_h.
# ----------------------------------------------------------------------------

def causal_cpll_SLDS(mdl, y, T_split):
    """
    transitions='standard', dynamics='diagonal_gaussian', emissions='gaussian'.
    Uses the EFFECTIVE transition matrix (kappa included for the sticky
    standard class, via effective_log_Ps).
    Returns (cpll, cpll_oos): cpll = sum_{t=1..T-1} log p(y_t | y_{0:t-1});
    cpll_oos = the same sum restricted to t >= T_split.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T, N = y.shape
    K = int(mdl.K)
    D = int(mdl.D)

    As     = np.asarray(mdl.dynamics.As, dtype=float)          # (K, D, D)
    bs     = np.asarray(mdl.dynamics.bs, dtype=float)          # (K, D)
    Qd     = np.clip(np.asarray(mdl.dynamics.sigmasq, dtype=float), 1e-12, None)
    # the EFFECTIVE transition matrix (normalise(log_Ps + kappa*I) for the sticky
    # standard class); raw log_Ps only for classes without a kappa
    _lp_eff = effective_log_Ps(mdl.transitions, K)
    log_Ps = (np.asarray(_lp_eff, dtype=float) if _lp_eff is not None
              else np.asarray(mdl.transitions.log_Ps, dtype=float))   # (K, K)
    Cs     = np.asarray(mdl.emissions.Cs, dtype=float)
    ds     = np.asarray(mdl.emissions.ds, dtype=float)
    invE   = np.asarray(mdl.emissions.inv_etas, dtype=float)
    log_pi0 = np.asarray(mdl.init_state_distn.log_pi0, dtype=float)
    log_pi0 = log_pi0 - logsumexp(log_pi0)

    def _erow(arr, k):
        return arr[0] if arr.shape[0] == 1 else arr[k]

    # init belief over x_0 from y_0 via the shared/first emission row
    C0 = Cs[0]; d0 = ds[0]
    R0 = np.diag(np.exp(invE[0]))
    Cpinv = np.linalg.pinv(C0)
    m = Cpinv @ (y[0] - d0)
    P = Cpinv @ R0 @ Cpinv.T + 1e-6 * np.eye(D)

    log_bz = log_pi0.copy()   # filtered belief over z_0

    eyeD = np.eye(D)
    cpll = 0.0
    cpll_oos = 0.0
    for t in range(1, T):
        # propagate z-belief through the Markov chain (no x-dependence)
        log_bz_pred = logsumexp(log_bz[:, None] + log_Ps, axis=0)
        log_bz_pred = log_bz_pred - logsumexp(log_bz_pred)

        comp_ll = np.empty(K)
        m_upd = np.empty((K, D))
        P_upd = np.empty((K, D, D))
        for k in range(K):
            mpk = As[k] @ m + bs[k]
            Ppk = As[k] @ P @ As[k].T + np.diag(Qd[k])
            Ck = _erow(Cs, k); dk = _erow(ds, k)
            Rk = np.diag(np.exp(_erow(invE, k)))
            yhat = Ck @ mpk + dk
            S = Ck @ Ppk @ Ck.T + Rk
            comp_ll[k] = _mvn_logpdf(y[t], yhat, S)
            Sinv = np.linalg.inv(0.5 * (S + S.T) + 1e-10 * np.eye(N))
            Kg = Ppk @ Ck.T @ Sinv
            m_upd[k] = mpk + Kg @ (y[t] - yhat)
            P_upd[k] = (eyeD - Kg @ Ck) @ Ppk

        joint = log_bz_pred + comp_ll
        denom = logsumexp(joint)
        cpll += float(denom)
        if t >= T_split:
            cpll_oos += float(denom)
        log_bz = joint - denom   # filtered z-belief at time t

        w = np.exp(log_bz)
        m_new = np.sum(w[:, None] * m_upd, axis=0)
        P_new = np.zeros((D, D))
        for k in range(K):
            dmk = (m_upd[k] - m_new)[:, None]
            P_new += w[k] * (P_upd[k] + dmk @ dmk.T)
        m, P = m_new, P_new

    return cpll, cpll_oos


# ============================================================================
# inference_SLDS — same causal filter as inference_rSLDS (standard branch).
# ============================================================================

def inference_SLDS(px, mdl, y, T_train, cadence, dt=1/252, display=False,
                   train_states=None):
    """
    OOS inference for a fitted standard (fixed-transition) SLDS: identical to
    inference_rSLDS (same causal GPB1 filter, _causal_inference) on the
    standard branch with the effective matrix (kappa included).
    """
    return _causal_inference(mdl, y, T_train, cadence, train_states)


# ============================================================================
# Test 3 (state dependence) — matched-component transition scoring.
#
# The candidate (fitted rSLDS) is compared against a null that shares EVERY
# regime-conditional parameter (dynamics A,b,Q; emissions C,d,S) and differs
# ONLY in the transition mechanism: the recurrent gate (log_Ps + R x + kappa I;
# softmax(R x + r) for the recurrent_only class) is replaced by a fixed
# time-homogeneous K x K matrix, estimated on the same
# training window with all other parameters frozen (best-response null, via
# the same causal filter likelihood used for scoring). The comparison is
# nested (R=0 recovers a fixed matrix), so any predictive difference is
# attributable to the state dependence of the transitions alone, and an
# rSLDS/SLDS fit-collapse asymmetry cannot occur (both models own the same
# regime-conditional densities).
#
# Both are scored with the h-step causal predictive log-likelihood
#     CPLL_h = sum_t log p(y_{t+h} | y_{1:t})
# (GPB1 filter; h-step belief propagation with NO intermediate updates). At
# h = 1 the emission largely re-identifies the regime each step, so the
# transition model barely enters the score; at h > 1 it is the only source
# of regime-forecast information. Numerics are IDENTICAL for both transition
# kinds (bounded dynamics-based P0, guarded lstsq seed, adaptive-jitter
# Cholesky density, eigenvalue cap); at h = 1 the recurrent_only path
# reproduces the causal_cpll_rSLDS body. The gate is evaluated at the collapsed predicted
# latent mean (point-gate approximation, as in the one-step scorer).
# ============================================================================

_T3_P_CEIL = 1e10
_T3_P_FLOOR = 1e-12
_T3_JIT0 = 1e-9


def _t3_safe_mvn_logpdf(x, mean, cov, N, eyeN):
    """log N(x | mean, cov) via jittered Cholesky; finite for degenerate cov."""
    S = 0.5 * (cov + cov.T)
    scale = max(1.0, np.trace(S) / max(N, 1))
    jit = _T3_JIT0 * scale
    L = None
    for _ in range(8):
        try:
            L = np.linalg.cholesky(S + jit * eyeN)
            break
        except np.linalg.LinAlgError:
            jit *= 10.0
    if L is None:
        return -1e12
    diff = x - mean
    z = np.linalg.solve(L, diff)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (N * np.log(2.0 * np.pi) + logdet + float(z @ z))


def _t3_cap_cov(P):
    P = 0.5 * (P + P.T)
    ev, V = np.linalg.eigh(P)
    ev = np.clip(ev, _T3_P_FLOOR, _T3_P_CEIL)
    return (V * ev) @ V.T


def causal_cpll_h(mdl, y, T_split, h=4, transition_kind="recurrent",
                  log_Ps=None, log_pi0=None, return_filter=False):
    """
    h-step causal predictive log-likelihood, summed over all forecast targets
    t' = h .. T-1 (full) and over t' >= T_split (OOS). Each target conditions
    only on y_{1:t'-h}: the filter state at the origin is propagated h steps
    through the dynamics and transition model with no intermediate updates.

    transition_kind = "recurrent_only": gate softmax(Rs @ m + r) at the
        collapsed predicted mean (Linderman rSLDS(ro); memoryless prior).
    transition_kind = "recurrent": full rSLDS(s) -- per-state matrix plus
        shared gate, log p(z'=j|z=i,x) prop log_Ps[i,j] + Rs[j].m + kappa*1[i==j]
        (kappa folded in via mdl.transitions.effective_log_Ps()); the regime belief is
        carried through the filter. At Rs = 0 this branch is EXACTLY the
        "standard" branch with matrix log_Ps + kappa*I (the nesting identity).
    transition_kind = "standard": homogeneous matrix; pass log_Ps (K, K) and
        log_pi0 (K,) explicitly (the matched null), or they are read from
        mdl.transitions / mdl.init_state_distn.

    Returns (cpll_h, cpll_h_oos). For h = 1 the recurrent_only path reproduces
    the causal_cpll_rSLDS body. return_filter=True also returns the filtered
    regime probabilities p(z_t | y_0..t), shape (T, K), and the collapsed
    filtered latent mean, shape (T, D) (row 0: the prior state).
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T, N = y.shape
    K = int(mdl.K)
    D = int(mdl.D)
    h = int(h)
    assert h >= 1, f"h must be >= 1, got {h}"

    As = np.asarray(mdl.dynamics.As, dtype=float)
    bs = np.asarray(mdl.dynamics.bs, dtype=float)
    Qd = np.clip(np.asarray(mdl.dynamics.sigmasq, dtype=float), 1e-12, None)
    Cs = np.asarray(mdl.emissions.Cs, dtype=float)
    ds = np.asarray(mdl.emissions.ds, dtype=float)
    invE = np.asarray(mdl.emissions.inv_etas, dtype=float)

    def _erow(arr, k):
        arr = np.asarray(arr)
        if arr.ndim == 1:
            return arr
        return arr[0] if arr.shape[0] == 1 else arr[k]

    eyeD, eyeN = np.eye(D), np.eye(N)
    rec_only = (transition_kind == "recurrent_only")
    rec_full = (transition_kind == "recurrent")
    if transition_kind not in ("recurrent_only", "recurrent", "standard"):
        raise ValueError("transition_kind must be 'recurrent_only', 'recurrent' or "
                         f"'standard', got {transition_kind!r}")
    if rec_only:
        Rs = np.asarray(mdl.transitions.Rs, dtype=float)
        rvec = np.asarray(mdl.transitions.r, dtype=float)
    elif rec_full:
        # full rSLDS(s): log p(z'=j | z=i, x) prop log_Ps[i,j] + Rs[j].x + kappa*1[i==j]
        Rs = np.asarray(mdl.transitions.Rs, dtype=float)            # (K, D)
        # EFFECTIVE matrix from the class, not rebuilt from .kappa here: the
        # class owns where kappa sits. Row-normalising now is harmless -- the
        # per-row constant cancels in the final normalisation below.
        log_Ps_eff = effective_log_Ps(mdl.transitions, K)            # (K, K)
        if log_pi0 is None:
            log_pi0 = np.asarray(mdl.init_state_distn.log_pi0, dtype=float)
        log_pi0 = log_pi0 - logsumexp(log_pi0)
    else:
        if log_Ps is None:
            log_Ps = np.asarray(mdl.transitions.log_Ps, dtype=float)
        log_Ps = log_Ps - logsumexp(log_Ps, axis=1, keepdims=True)
        if log_pi0 is None:
            log_pi0 = np.asarray(mdl.init_state_distn.log_pi0, dtype=float)
        log_pi0 = log_pi0 - logsumexp(log_pi0)

    Rk_all = [np.diag(np.exp(_erow(invE, k))) for k in range(K)]
    Ck_all = [_erow(Cs, k) for k in range(K)]
    dk_all = [_erow(ds, k) for k in range(K)]

    def _prior(m_cur, log_bz_cur):
        """One-step regime prior given current collapsed mean / belief."""
        if rec_only:
            lp = Rs @ m_cur + rvec
        elif rec_full:
            # row-wise transition logits at x = m_cur, kappa included, rows
            # normalised; then mixed through the carried belief.
            L = log_Ps_eff + (Rs @ m_cur)[None, :]            # (K, K)
            L = L - logsumexp(L, axis=1, keepdims=True)
            lp = logsumexp(log_bz_cur[:, None] + L, axis=0)
        else:
            lp = logsumexp(log_bz_cur[:, None] + log_Ps, axis=0)
        return lp - logsumexp(lp)

    def _forecast(m, P, log_bz, y_tgt):
        """h-step density of y_tgt from the filter state at the origin:
        (h-1) GPB1 propagate-collapse steps, then a mixture one-step
        predictive."""
        m_cur, P_cur, lbz = m, P, log_bz
        for _ in range(h - 1):
            lp = _prior(m_cur, lbz)
            w = np.exp(lp)
            mks = np.empty((K, D))
            Pks = np.empty((K, D, D))
            for k in range(K):
                mks[k] = As[k] @ m_cur + bs[k]
                Pk = As[k] @ P_cur @ As[k].T + np.diag(Qd[k])
                Pks[k] = 0.5 * (Pk + Pk.T)
            m_new = np.sum(w[:, None] * mks, axis=0)
            P_new = np.zeros((D, D))
            for k in range(K):
                dmk = (mks[k] - m_new)[:, None]
                P_new += w[k] * (Pks[k] + dmk @ dmk.T)
            m_cur, P_cur, lbz = m_new, _t3_cap_cov(P_new), lp
        lp = _prior(m_cur, lbz)
        comp = np.empty(K)
        for k in range(K):
            mpk = As[k] @ m_cur + bs[k]
            Ppk = As[k] @ P_cur @ As[k].T + np.diag(Qd[k])
            yhat = Ck_all[k] @ mpk + dk_all[k]
            S = Ck_all[k] @ Ppk @ Ck_all[k].T + Rk_all[k]
            comp[k] = _t3_safe_mvn_logpdf(y_tgt, yhat, S, N, eyeN)
        return logsumexp(lp + comp)

    # bounded, dynamics-based prior over x_0; guarded least-squares seed
    rho_diag = np.stack([np.clip(np.abs(np.diag(As[k])), 0.0, 0.999)
                         for k in range(K)])
    stat_var = Qd / (1.0 - rho_diag ** 2)
    P = np.diag(np.clip(np.median(stat_var, axis=0), _T3_P_FLOOR, _T3_P_CEIL))
    m, *_ = np.linalg.lstsq(Cs[0], y[0] - ds[0], rcond=1e-6)
    log_bz = (np.full(K, -np.log(K)) if rec_only else log_pi0.copy())

    cpll_h = 0.0
    cpll_h_oos = 0.0
    if return_filter:
        filt_g = np.zeros((T, K))
        filt_m = np.zeros((T, D))
        filt_g[0] = np.exp(log_bz - logsumexp(log_bz))
        filt_m[0] = m
    # forecast from the origin t = 0 state (no update yet) for target t = h
    if h <= T - 1:
        val = _forecast(m, P, log_bz, y[h])
        cpll_h += val
        if h >= T_split:
            cpll_h_oos += val

    for t in range(1, T):
        # ---- filter update at time t (identical for both kinds) ----
        lp1 = _prior(m, log_bz)
        comp = np.empty(K)
        m_upd = np.empty((K, D))
        P_upd = np.empty((K, D, D))
        for k in range(K):
            mpk = As[k] @ m + bs[k]
            Ppk = As[k] @ P @ As[k].T + np.diag(Qd[k])
            Ppk = 0.5 * (Ppk + Ppk.T)
            yhat = Ck_all[k] @ mpk + dk_all[k]
            S = Ck_all[k] @ Ppk @ Ck_all[k].T + Rk_all[k]
            comp[k] = _t3_safe_mvn_logpdf(y[t], yhat, S, N, eyeN)
            Ssym = 0.5 * (S + S.T) + 1e-10 * eyeN
            Kg = np.linalg.solve(Ssym, Ck_all[k] @ Ppk).T
            m_upd[k] = mpk + Kg @ (y[t] - yhat)
            Pk = (eyeD - Kg @ Ck_all[k]) @ Ppk
            P_upd[k] = 0.5 * (Pk + Pk.T)
        joint = lp1 + comp
        denom = logsumexp(joint)
        w = np.exp(joint - denom)
        m_new = np.sum(w[:, None] * m_upd, axis=0)
        P_new = np.zeros((D, D))
        for k in range(K):
            dmk = (m_upd[k] - m_new)[:, None]
            P_new += w[k] * (P_upd[k] + dmk @ dmk.T)
        m, P = m_new, _t3_cap_cov(P_new)
        log_bz = joint - denom
        if return_filter:
            filt_g[t] = np.exp(log_bz)
            filt_m[t] = m

        # ---- h-step forecast from the state at origin t ----
        tgt = t + h
        if tgt <= T - 1:
            val = _forecast(m, P, log_bz, y[tgt])
            cpll_h += val
            if tgt >= T_split:
                cpll_h_oos += val

    if return_filter:
        return float(cpll_h), float(cpll_h_oos), filt_g, filt_m
    return float(cpll_h), float(cpll_h_oos)


def fit_null_transitions(mdl_r, y_tr, zhat_tr=None, max_eval=5, n_sweeps=2,
                         sticky_alpha=None, sticky_kappa=None):
    """
    Estimate the matched null's (log_Ps, log_pi0) on the training window with
    all regime-conditional parameters frozen at the fitted rSLDS values, by
    maximizing the same causal filter likelihood used for scoring (h = 1).

    Each transition row is parametrized by ONE number -- its stay-probability
    p_k = P[k->k] -- with the remaining 1-p_k mass split across the other
    states in the proportions of the warm-start counts (the decoded-path
    transition counts, Laplace-smoothed). This reduces the row to a smooth 1-D
    problem on p_k in (0, 1), solved by a bounded Brent search over logit(p_k)
    (logit concentrates accuracy near p = 1, where persistent regimes sit).
    For K = 2 the stay-probability is the single free parameter of each row.
    Rows are optimized coordinate-wise over n_sweeps sweeps (the rows interact
    through the filter, so a single sweep from the warm start can stop short),
    with at most max_eval Brent evaluations per row and sweep -- the same total
    number of filter passes as the former 9-point grid. A row keeps its current
    value if the search does not improve on it.

    init_state distn is the Laplace-smoothed empirical regime frequency of the
    decoded training path.

    sticky_alpha / sticky_kappa: when BOTH are given, the row objective is the
    causal filter likelihood PLUS the same sticky-Dirichlet log-prior the
    candidate carries, pi_k ~ Dir(alpha*1 + kappa*e_k) -- the identical
    functional form ssm's StickyTransitions.log_prior applies to the
    candidate's baseline log_Ps during EM. Without this the null is fitted by
    pure ML while the candidate is shrunk toward the measured dwell, and the
    T3 gap conflates that shrinkage with the recurrent term R.x it is meant to
    isolate. Either being None gives the prior-free ML null; the study's runs
    set no sticky_alpha (additive kappa, no Dirichlet prior), so this is the
    null used there.
    """
    y_tr = np.asarray(y_tr, dtype=float)
    if y_tr.ndim == 1:
        y_tr = y_tr[:, None]
    K = int(mdl_r.K)
    Tw = y_tr.shape[0]

    if zhat_tr is not None and len(np.asarray(zhat_tr)) > 1:
        z = np.asarray(zhat_tr, int)
        cnt = np.ones((K, K))
        for a, b in zip(z[:-1], z[1:]):
            cnt[a, b] += 1.0
        pi_cnt = np.bincount(z, minlength=K).astype(float) + 1.0
    else:
        cnt = np.ones((K, K)) + 9.0 * np.eye(K)
        pi_cnt = np.ones(K)
    P0 = cnt / cnt.sum(axis=1, keepdims=True)        # warm-start matrix
    log_pi0 = np.log(pi_cnt / pi_cnt.sum())

    EPS = 1e-4

    # Sticky-Dirichlet concentration matrix A[k,j] = alpha + kappa*1[j==k].
    # None unless BOTH hyperparameters are supplied -> prior-free ML null.
    _A = None
    if sticky_alpha is not None and sticky_kappa is not None:
        _A = float(sticky_alpha) * np.ones((K, K)) + float(sticky_kappa) * np.eye(K)

    def _log_prior(Pm):
        if _A is None:
            return 0.0
        lp = np.log(np.clip(Pm, 1e-300, None))
        lp = lp - logsumexp(lp, axis=1, keepdims=True)
        return float(np.sum((_A - 1.0) * lp))

    # off-diagonal split proportions per row (from warm-start counts)
    off_share = np.zeros((K, K))
    if K > 1:
        for k in range(K):
            mask = np.ones(K, bool); mask[k] = False
            w = cnt[k, mask].copy()
            w = w / w.sum() if w.sum() > 0 else np.full(K - 1, 1.0 / (K - 1))
            off_share[k, mask] = w

    def _row_from_p(k, p):
        """Build transition row k with stay-prob p, off-diagonals scaled to 1-p."""
        row = (1.0 - p) * off_share[k]
        row[k] = p
        return row

    Pmat = P0.copy()

    def _neg_cpll(Pm):
        log_Ps = np.log(np.clip(Pm, 1e-300, None))
        log_Ps = log_Ps - logsumexp(log_Ps, axis=1, keepdims=True)
        c, _ = causal_cpll_h(mdl_r, y_tr, T_split=Tw, h=1,
                             transition_kind="standard",
                             log_Ps=log_Ps, log_pi0=log_pi0)
        return -c - _log_prior(Pm)

    def _obj_row(k, p):
        trial = Pmat.copy()
        trial[k] = _row_from_p(k, p)
        return _neg_cpll(trial)

    if K == 1:
        return np.zeros((1, 1)), log_pi0    # log P[0->0]=0; no free parameter

    def _expit(u):
        return 1.0 / (1.0 + np.exp(-u))

    u_lo = float(np.log(EPS / (1.0 - EPS)))
    u_hi = -u_lo
    for _sweep in range(int(n_sweeps)):
        for k in range(K):
            p_cur = float(Pmat[k, k])
            f_cur = _obj_row(k, p_cur)
            # bounded Brent on u = logit(p)
            res = minimize_scalar(lambda u: _obj_row(k, float(_expit(u))),
                                  bounds=(u_lo, u_hi), method="bounded",
                                  options={"maxiter": int(max_eval), "xatol": 1e-3})
            p_star = float(_expit(res.x))
            f_star = float(res.fun)
            # keep the better of {current row, Brent optimum}
            _, p_best = min([(f_cur, p_cur), (f_star, p_star)], key=lambda t: t[0])
            Pmat[k] = _row_from_p(k, p_best)

    log_Ps = np.log(np.clip(Pmat, 1e-300, None))
    log_Ps = log_Ps - logsumexp(log_Ps, axis=1, keepdims=True)
    return log_Ps, log_pi0


def t3_pair_scores(mdl_r, y_tr, y_joint, T_split, t3_h, zhat_tr=None,
                   sticky_alpha=None, sticky_kappa=None):
    """
    T3 scoring for one (security, batch): fit the matched null on the
    training window, then score candidate and null on the joint [train, test]
    series at each horizon in t3_h. Returns a flat dict of per-batch
    columns:
        cpll{h}_oos        — rSLDS h-step OOS CPLL
        cpll{h}_null_oos   — matched-null h-step OOS CPLL
        t3_gap_h{h}        — their difference (the T3 per-batch gap)
    """
    # With a Dirichlet stickiness prior (sticky_alpha set) the null inherits it
    # so the gap isolates R.x; without one (the study) it is the ML null.
    # See fit_null_transitions.
    log_Ps, log_pi0 = fit_null_transitions(mdl_r, y_tr, zhat_tr=zhat_tr,
                                           sticky_alpha=sticky_alpha,
                                           sticky_kappa=sticky_kappa)
    # auto-detect the candidate's transition kind from its parameters:
    # Rs + r -> recurrent_only (rSLDS(ro)); Rs + log_Ps -> recurrent (rSLDS(s))
    tr = mdl_r.transitions
    # among rSLDS classes only RecurrentTransitions carries both Rs and log_Ps,
    # so detection cannot be corrupted by an incidental .r attribute.
    if hasattr(tr, "Rs") and hasattr(tr, "log_Ps"):
        cand_kind = "recurrent"
    elif hasattr(tr, "Rs") and hasattr(tr, "r"):
        cand_kind = "recurrent_only"
    else:
        raise ValueError("t3_pair_scores: candidate must be an rSLDS "
                         f"(recurrent transitions), got {type(tr).__name__}")
    out = {}
    for h in t3_h:
        _, oos_r = causal_cpll_h(mdl_r, y_joint, T_split, h=h,
                                 transition_kind=cand_kind)
        _, oos_0 = causal_cpll_h(mdl_r, y_joint, T_split, h=h,
                                 transition_kind="standard",
                                 log_Ps=log_Ps, log_pi0=log_pi0)
        out[f"cpll{h}_oos"] = float(oos_r)
        out[f"cpll{h}_null_oos"] = float(oos_0)
        out[f"t3_gap_h{h}"] = float(oos_r - oos_0)
    return out
