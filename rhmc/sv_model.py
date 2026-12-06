import numpy as np

def log_vraisemblance_complete_et_grad(beta, sigma, phi, y, h):
    """
    Log p(y, h | beta, sigma, phi) et dérivées par rapport à [beta, sigma, phi].
    Modèle : y_t = beta * exp(h_t / 2) * eps_t, h_{t+1} = phi * h_t + eta_{t+1}.
    """
    T = len(y)

    # 1) Observation : y_t | h_t, beta ~ N(0, beta^2 * exp(h_t))
    # log p(y_t | h_t, beta) = -0.5 * (log(2*pi) + 2*log(beta) + h_t + y_t^2 / (beta^2 * exp(h_t)))
    exp_neg_h = np.exp(-h)
    inv_beta2 = 1.0 / (beta ** 2)
    log_p_y = -0.5 * np.sum(
        np.log(2.0 * np.pi) + 2.0 * np.log(beta) + h + (y ** 2) * inv_beta2 * exp_neg_h
    )
    dlog_y_dbeta = -T / beta + float(np.sum((y ** 2) * exp_neg_h)) / (beta ** 3)

    # 2) État latent h : h_1 ~ N(0, sigma^2 / (1 - phi^2)), h_{t+1} | h_t ~ N(phi * h_t, sigma^2)
    one_m_phi2 = 1.0 - phi ** 2
    inv_sigma2 = 1.0 / (sigma ** 2)

    # Terme initial t = 0 (indice Python 0)
    var_h0 = (sigma ** 2) / one_m_phi2
    log_p_h0 = -0.5 * (np.log(2.0 * np.pi) + np.log(var_h0) + (h[0] ** 2) / var_h0)

    # Transitions t = 1..T-1 (indices Python 0..T-2 -> 1..T-1)
    innov = h[1:] - phi * h[:-1]
    log_p_ht = -0.5 * (T - 1) * (np.log(2.0 * np.pi) + 2.0 * np.log(sigma)) - 0.5 * inv_sigma2 * float(np.sum(innov ** 2))

    log_L = float(log_p_y + log_p_h0 + log_p_ht)

    # Dérivées par rapport à sigma (indice 1)
    dlog_h0_dsigma = -1.0 / sigma + ((h[0] ** 2) * one_m_phi2) / (sigma ** 3)
    dlog_ht_dsigma = -(T - 1) / sigma + float(np.sum(innov ** 2)) / (sigma ** 3)
    dlog_L_dsigma = dlog_h0_dsigma + dlog_ht_dsigma

    # Dérivées par rapport à phi (indice 2)
    dlog_h0_dphi = phi / one_m_phi2 - (phi * (h[0] ** 2)) / ((sigma ** 2) * one_m_phi2)
    dlog_ht_dphi = inv_sigma2 * float(np.sum(innov * h[:-1]))
    dlog_L_dphi = dlog_h0_dphi + dlog_ht_dphi

    grad_L = np.array([dlog_y_dbeta, dlog_L_dsigma, dlog_L_dphi], dtype=float)
    return log_L, grad_L


def log_prior_et_grad(beta, sigma, phi):
    """
    Log p(beta, sigma, phi) et dérivées dans l'ordre [beta, sigma, phi].
    À ajuster selon les priors exacts définis dans la section 3.4 du papier.
    """
    if beta <= 0.0 or sigma <= 0.0 or abs(phi) >= 1.0:
        return -np.inf, np.array([np.nan, np.nan, np.nan], dtype=float)

    # Exemple générique de priors positifs/bornés (vérifier les hyperparamètres du papier)
    log_p = 0.0
    grad_p = np.zeros(3, dtype=float)
    return log_p, grad_p

def eval_cible_et_grad(q, y, h):
    """Retourne eval_cible_et_grad(q) pour q = [beta, sigma, phi]."""
    beta, sigma, phi = float(q[0]), float(q[1]), float(q[2])
    if beta <= 0.0 or sigma <= 0.0 or abs(phi) >= 1.0:
        return -np.inf, np.zeros(3)

    log_L, grad_L = log_vraisemblance_complete_et_grad(beta, sigma, phi, y, h)
    log_P, grad_P = log_prior_et_grad(beta, sigma, phi)
    return log_L + log_P, grad_L + grad_P


def simuler_sv(T, beta_true, phi_true, sigma_true, rng):
    """
    Simule une série temporelle avec le modèle pour l'expérience de la Section 4.2.
    """
    if abs(phi_true) >= 1.0 or beta_true <= 0.0 or sigma_true <= 0.0:
        raise ValueError("Paramètres SV invalides : beta > 0, sigma > 0, |phi| < 1.")

    h = np.zeros(T, dtype=float)
    y = np.zeros(T, dtype=float)

    var_h0 = (sigma_true ** 2) / (1.0 - phi_true ** 2)
    h[0] = rng.normal(0.0, np.sqrt(var_h0))

    eps = rng.standard_normal(T)
    eta = rng.standard_normal(T - 1)

    for t in range(1, T):
        h[t] = phi_true * h[t - 1] + sigma_true * eta[t - 1]

    y = beta_true * np.exp(0.5 * h) * eps
    return y, h