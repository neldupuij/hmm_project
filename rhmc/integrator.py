import numpy as np
from sv_model import eval_cible_et_grad
from sv_geometry import metrique_et_derivees_sv, dans_domaine_valide


def energie_hamiltonienne(q, p, log_cible_q, G):
    """
    Définition de l'Hamiltonien H(q, p) (éq. 42).
    - Énergie potentielle : -log pi(q)
    - Terme de volume (normalisation de p | q ~ N(0, G(q))) pour avoir la bonne cible : 0.5 * log((2*pi)^n * |G(q)|)
    - Énergie cinétique : 0.5 * p^T G(q)^(-1) p
    """
    if not np.isfinite(log_cible_q):
        return np.inf

    sign, logdet_G = np.linalg.slogdet(G)
    if sign <= 0 or not np.isfinite(logdet_G):
        return np.inf

    n_dim = len(q)
    G_inv_p = np.linalg.solve(G, p)

    potentiel = -log_cible_q
    volume = 0.5 * (n_dim * np.log(2.0 * np.pi) + logdet_G)
    cinetique = 0.5 * float(p @ G_inv_p)
    return potentiel + volume + cinetique



def gradients_hamiltonien(q, p, grad_log_cible_q, G, dG_list):
    """
    Calcul des gradients de l'hamiltonien grad_q H(q, p) et grad_p H(q, p).
    - grad_p H = G(q)^(-1) p
    - grad_q H = -grad_q log pi(q) + 0.5 * tr(G^(-1) dG/dq_i) - 0.5 * p^T G^(-1) (dG/dq_i) G^(-1) p
    """
    G_inv = np.linalg.inv(G)
    grad_p_H  = G_inv @ p

    grad_q_H = np.zeros_like(q, dtype=float)
    for i, dG_i in enumerate(dG_list):
        grad_volume = 0.5 * np.trace(G_inv @ dG_i)
        grad_cinetique = -0.5 * (grad_p_H @ dG_i @ grad_p_H) # = p.T @ G_inv @ dG_i @ G_inv @ p
        grad_q_H[i] = -grad_log_cible_q[i] + grad_volume + grad_cinetique

    return grad_q_H, grad_p_H


def pas_leapfrog_implicite(q, p, eps, y, h, n_fp=5):
    """
    Étape 4 : Un pas complet d'intégration RMHMC (éq. 44-46) résolu par point fixe.
    `eval_cible_et_grad(q)` doit renvoyer `(log_cible_q, grad_log_cible_q)`.
    Implicite car les deux gradients dépendent de p et de q donc pas séparable, on utilise
    l'arg n_fp pour s'approcher de la solution exacte.
    """
    T = len(y)

    log_cible_q, grad_cible_q = eval_cible_et_grad(q, y, h)
    if not np.isfinite(log_cible_q):
        return None, None, False

    G_q, dG_q = metrique_et_derivees_sv(q[2], q[1], q[0], T)

    # Demi-pas implicite en impulsion (éq. 44)
    p_demi = p.copy()
    for _ in range(n_fp):
        grad_q_H, _ = gradients_hamiltonien(q, p_demi, grad_cible_q, G_q, dG_q)
        p_demi = p - 0.5 * eps * grad_q_H

    # Vitesse au point de départ avec p_demi
    _, grad_p_H_q = gradients_hamiltonien(q, p_demi, grad_cible_q, G_q, dG_q)

    # Pas complet implicite en position (éq. 45)
    q_suiv = q.copy()
    for _ in range(n_fp):
        if not dans_domaine_valide(q_suiv):
            return None, None, False
        G_suiv, _ = metrique_et_derivees_sv(q_suiv[2], q_suiv[1], q_suiv[0], T)
        grad_p_H_q_suiv = np.linalg.solve(G_suiv, p_demi)
        q_suiv = q + 0.5 * eps * (grad_p_H_q + grad_p_H_q_suiv)

    if not dans_domaine_valide(q_suiv):
        return None, None, False

    # Second demi-pas en impulsion (éq. 46)
    log_cible_suiv, grad_cible_suiv = eval_cible_et_grad(q_suiv, y, h)
    if not np.isfinite(log_cible_suiv):
        return None, None, False

    G_suiv, dG_suiv = metrique_et_derivees_sv(q_suiv[2], q_suiv[1], q_suiv[0], T)
    grad_q_H_suiv, _ = gradients_hamiltonien(q_suiv, p_demi, grad_cible_suiv, G_suiv, dG_suiv)
    p_suiv = p_demi - 0.5 * eps * grad_q_H_suiv

    return q_suiv, p_suiv, True

