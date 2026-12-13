"""
Formules du modèles SV : 

Modèle : y_t = beta exp(h_t/2) eps_t, 
h_0 ~ N(0, sigma^2/(1-phi^2)), 
h_t = phi h_{t-1} + sigma eta_t.

Priors (éq. 52) : p(beta) ∝ exp(beta), (phi+1)/2 ~ Beta(20, 1.5), sigma^2 ~ Inv-chi2(10, 0.05).

theta = (beta, phi, sigma)

Log-cible conjointe log pi(q) = log p(y, h, theta) + log|J|, et son gradient en q.

q = [h_0..h_{T-1}, u_beta, u_phi, u_sigma], u = (log beta, atanh phi, log sigma).

"""

import numpy as np
from RMHMC.code.sv_geometry import depuis_espace_libre, log_jacobien_et_grad
from RMHMC.code.sv_geometry import vers_espace_libre

LOG2PI = np.log(2 * np.pi)
A_PHI, B_PHI = 20, 1.5
NU, S2 = 10, 0.05

def construire_etat_initial(T, rng, beta_init=0.9, phi_init=0.95, sigma_init=0.24):
    """
    Tire h depuis la loi du modèle SV aux paramètres initiaux :
    h_1 ~ N(0, sigma^2 / (1 - phi^2)),  h_t = phi h_{t-1} + sigma eta_t.
    """
    h = np.empty(T)
    h[0] = rng.normal(0.0, sigma_init / np.sqrt(1.0 - phi_init ** 2))
    eta = sigma_init * rng.standard_normal(T - 1)
    for t in range(1, T):
        h[t] = phi_init * h[t - 1] + eta[t - 1]
    u0 = vers_espace_libre(beta_init, phi_init, sigma_init)
    return np.concatenate([h, u0]).astype(float)


def log_observation_et_grad(h, beta, y):
    """
    Terme d'observation : log p(y | h, beta)
    Retourne sa valeur et ses gradients.
    """
    z = y * y * np.exp(-h) / beta ** 2
    valeur = -0.5 * np.sum(LOG2PI + 2 * np.log(beta) + h + z)
    grad_h = -0.5 + 0.5 * z
    grad_beta = (np.sum(z) - len(y)) / beta
    return valeur, grad_h, grad_beta


def log_latent_et_grad(h, phi, sigma):
    """
    Terme latent : log p(h | phi, sigma)
    Retourne sa valeur et ses gradients.
    """
    T = len(h)
    s2 = sigma ** 2
    v0 = s2 / (1 - phi ** 2)
    innov = h[1:] - phi * h[:-1]
    ss = innov @ innov

    valeur = (-0.5 * (LOG2PI + np.log(v0) + h[0] ** 2 / v0)
              - 0.5 * (T - 1) * (LOG2PI + 2 * np.log(sigma))
              - 0.5 * ss / s2)

    grad_h = np.zeros(T)
    grad_h[0] = -h[0] / v0
    grad_h[:-1] += phi * innov / s2
    grad_h[1:] += -innov / s2

    grad_phi = (-phi / (1 - phi ** 2)
                + phi * h[0] ** 2 / s2
                + (innov @ h[:-1]) / s2)
    grad_sigma = -T / sigma + (h[0] ** 2 * (1 - phi ** 2) + ss) / sigma ** 3
    return valeur, grad_h, grad_phi, grad_sigma


def log_prior_et_grad(beta, phi, sigma):
    """
    Terme du prior log p(beta, phi, sigma) selon l'éq. (52), constantes omises.
    Retourne sa valeur et son gradient en [beta, phi, sigma].
    """
    valeur = (beta
              + (A_PHI - 1) * np.log((1 + phi) / 2.0)
              + (B_PHI - 1) * np.log((1 - phi) / 2.0)
              - (NU + 1.0) * np.log(sigma) - 0.5 * NU * S2 / sigma ** 2)
    grad = np.array([
        1.0,
        (A_PHI - 1.0) / (1.0 + phi) - (B_PHI - 1.0) / (1.0 - phi),
        -(NU + 1.0) / sigma + NU * S2 / sigma ** 3,
    ])
    return valeur, grad


def log_cible_et_grad(q, y):
    """
    Assemble observation, latent, prior et le jacobien.
    Retourne la valeur de la log_cible et son gradient avec grad de taille T + 3, en coordonnées libres.
    """
    T = len(y)
    h, u = q[:T], q[T:]
    beta, phi, sigma, jac = depuis_espace_libre(u)

    v_obs, gh_obs, gbeta_obs = log_observation_et_grad(h, beta, y)
    v_lat, gh_lat, gphi_lat, gsigma_lat = log_latent_et_grad(h, phi, sigma)
    v_pri, gtheta_pri = log_prior_et_grad(beta, phi, sigma)
    # Ajout du jacobien pour compenser la transformation dans l'espace libre
    v_jac, gu_jac = log_jacobien_et_grad(u)

    # Gradient en theta, puis passage en u par dtheta/du = jac
    gtheta = np.array([gbeta_obs, gphi_lat, gsigma_lat]) + gtheta_pri
    gu = gtheta * jac + gu_jac

    grad = np.concatenate([gh_obs + gh_lat, gu])
    valeur = v_obs + v_lat + v_pri + v_jac
    return valeur, grad

