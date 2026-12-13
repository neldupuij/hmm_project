"""Simulation et filtres du notebook HMM_data_&_BPF_APF.ipynb d’Adrien."""

import numpy as np
from numba import njit
from numba.extending import register_jitable


def simulate_sv(n_obs, beta, phi, sigma, seed=0):
    rng = np.random.default_rng(seed)
    h = np.zeros(n_obs)
    h[0] = rng.normal(0, sigma / np.sqrt(1 - phi**2))
    for t in range(1, n_obs):
        h[t] = phi * h[t-1] + sigma * rng.normal()
    y = beta * np.exp(h / 2) * rng.normal(size=n_obs)
    return y, h


@register_jitable
def systematic_resample(W, rng):
    N = len(W)
    positions = (rng.random() + np.arange(N)) / N
    cumsum = np.cumsum(W)
    cumsum[-1] = 1.0  # guard against floating-point rounding below 1
    return np.searchsorted(cumsum, positions)


def bootstrap_pf(y, beta, phi, sigma, N, c=2, seed=None):
    rng = np.random.default_rng(seed)
    h = rng.normal(0, sigma / np.sqrt(1 - phi**2), N)
    log_W = np.full(N, -np.log(N))
    log_L_hat = 0.0
    for t in range(len(y)):
        if t > 0:
            h = phi * h + sigma * rng.normal(size=N)

        log_w = (-0.5 * np.log(2 * np.pi) - np.log(beta) - h / 2
                - y[t]**2 / (2 * beta**2 * np.exp(h)))


        log_Ww = log_w + log_W
        m = log_Ww.max()
        log_p_hat = m + np.log(np.sum(np.exp(log_Ww - m)))
        log_L_hat += log_p_hat


        log_W = log_Ww - log_p_hat
        W = np.exp(log_W)


        N_eff = 1.0 / np.sum(W**2)
        if N_eff < N / c:
            h = h[systematic_resample(W,rng)]
            log_W = np.full(N, -np.log(N))
    return log_L_hat


@register_jitable
def log_obs_density(y_t, h, beta):
    """Log density of y_t | h_t ~ N(0, beta^2 * exp(h_t))"""
    return -0.5 * np.log(2.0 * np.pi) - np.log(beta) - 0.5 * h - 0.5 * (y_t / beta) ** 2 * np.exp(-h)


@register_jitable
def log_normal_pdf(x, mean, std):
    """Log density of N(mean, std^2)"""
    return -0.5 * np.log(2.0 * np.pi) - np.log(std) - 0.5 * ((x - mean) / std) ** 2


def auxiliary_pf(y, beta, phi, sigma, N, c=2.0, seed=None, *, retourner_trajectoire=False):
    """Estimer log L et, sur demande, tirer une trajectoire cachée.

    Malgré son nom, c'est un filtre GUIDÉ : chaque particule est proposée selon
    N(phi*h + décalage, sigma^2), le décalage venant de la linéarisation de
    log p(y_t | h_t) autour de phi*h (proposition de Pitt et Shephard), et le
    poids vaut g * f / q. Il n'y a pas la première étape de rééchantillonnage
    d'un filtre auxiliaire complet. L'estimateur de la vraisemblance reste sans
    biais, ce qui suffit pour que le PMH soit exact.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not len(y) or N < 1:
        raise ValueError("Le filtre nécessite une série non vide et N ≥ 1.")
    log_L_hat, trajectoire = _filtre_guidé(
        y, beta, phi, sigma, N, c, np.random.default_rng(seed), retourner_trajectoire
    )
    if retourner_trajectoire:
        return log_L_hat, trajectoire
    return log_L_hat


@njit(nogil=True)
def _filtre_guidé(y, beta, phi, sigma, N, c, rng, retourner_trajectoire):
    n_obs = len(y)
    etats = np.empty((n_obs if retourner_trajectoire else 0, N))
    # La ligne t relie chaque particule du temps t+1 à son parent au temps t.
    parents = np.empty((n_obs - 1 if retourner_trajectoire else 0, N), dtype=np.int64)
    identite = np.arange(N)

    # Stationary initialization: h_0 ~ N(0, sigma^2 / (1 - phi^2))

    h = rng.normal(0.0, sigma / np.sqrt(1.0 - phi**2), size=N)
    log_W = np.full(N, -np.log(N))
    log_L_hat = 0.0

    for t in range(n_obs):
        if t == 0:
            # M_0 = P_0, so log(p_0 / m_0) = 0
            log_w = log_obs_density(y[0], h, beta)
        else:


            mu = phi * h


            shift = 0.5 * sigma**2 * ((y[t]/beta) ** 2 * np.exp(-mu) - 1.0)
            total_shift=mu+shift
            h_new = total_shift + sigma * rng.standard_normal(N)

            log_g = log_obs_density(y[t], h_new, beta)
            log_f = log_normal_pdf(h_new, mu, sigma)
            log_q = log_normal_pdf(h_new, total_shift, sigma)
            h = h_new

            # Potential w_t(h_{t-1}, h_t) # (A3)
            log_w = log_g + log_f - log_q


        log_Ww = log_W + log_w
        max_log_Ww = np.max(log_Ww)
        if not np.isfinite(max_log_Ww):
            raise FloatingPointError("Poids du filtre non finis.")
        log_p_hat = max_log_Ww + np.log(np.sum(np.exp(log_Ww - max_log_Ww)))
        log_L_hat += log_p_hat


        log_W = log_Ww - log_p_hat
        W = np.exp(log_W)

        if retourner_trajectoire:

            etats[t] = h

        # Adaptive resampling
        if t < n_obs - 1:
            if retourner_trajectoire:
                parents[t] = identite
            N_eff = 1.0 / np.sum(W**2)
            if N_eff < N / c:
                ancestors = systematic_resample(W, rng)
                if retourner_trajectoire:
                    parents[t] = ancestors
                h = h[ancestors]
                log_W = np.full(N, -np.log(N))

    trajectoire = np.empty(n_obs if retourner_trajectoire else 0)
    if retourner_trajectoire:
        if not np.isfinite(log_L_hat):
            raise FloatingPointError("La log-vraisemblance du filtre doit être finie.")
        # Tirer une particule finale puis remonter sa généalogie.
        cumul = np.cumsum(W / W.sum())
        cumul[-1] = 1.0
        indice = np.searchsorted(cumul, rng.random(), side="right")
        trajectoire[-1] = etats[-1, indice]
        for t in range(n_obs - 2, -1, -1):
            indice = parents[t, indice]
            trajectoire[t] = etats[t, indice]
    return log_L_hat, trajectoire


# Nom exact du filtre, à utiliser de préférence (même fonction).
guided_pf = auxiliary_pf
