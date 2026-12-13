"""
Intégrateur RMHMC : leapfrog implicite (éq. 44-46) résolu par points fixes, énergie (éq. 42).
On utilise la factorisation de Cholesky bande (O(T)) pour améliorer le temps de calcul.
"""
from collections import Counter
from typing import NamedTuple

import numpy as np
from numpy.linalg import LinAlgError
from scipy.linalg import cho_solve, cho_solve_banded, cholesky_banded

from RMHMC.code.sv_geometry import dans_domaine_valide, metrique_et_derivees_sv, metrique_sv
from RMHMC.code.sv_model import log_cible_et_grad

LOG2PI = np.log(2.0 * np.pi)
DIAG = Counter()  # causes de rejet, pour le diagnostic de la stabilité de l'algorithme


class Factorisation(NamedTuple):
    G: tuple        # (d, e, G_u)
    cb: np.ndarray  # Cholesky bande supérieure de G_h, shape (2, T)
    Lu: np.ndarray  # Cholesky 3x3 de G_u
    logdet: float   # log|G|


class Etat(NamedTuple):
    q: np.ndarray        # position
    log_c: float         # log-cible
    F: Factorisation     # factorisation de G(q)
    dG: list             # dérivées de G
    base: np.ndarray     # -grad log pi + 1/2 tr(G^{-1} dG), indépendant de p


def factoriser(G):
    """Cholesky de G = (d, e, G_u). Lève LinAlgError si G n'est pas définie positive."""
    d, e, G_u = G
    T = len(d)
    ab = np.zeros((2, T))
    ab[0, 1:] = e
    ab[1] = d
    cb = cholesky_banded(ab, lower=False)
    Lu = np.linalg.cholesky(G_u)
    logdet = 2.0 * (np.sum(np.log(cb[1])) + np.sum(np.log(np.diag(Lu))))
    return Factorisation(G, cb, Lu, float(logdet))


def vitesse(F, p):
    """grad_p H = G(q)^{-1} p."""
    T = len(F.G[0])
    return np.concatenate([
        cho_solve_banded((F.cb, False), p[:T]),
        cho_solve((F.Lu, True), p[T:]),
    ])


def energie_hamiltonienne(log_c, F, p):
    """H(q, p) = -log pi(q) + 1/2 ((T+3) log 2pi + log|G|) + 1/2 p^T G^{-1} p (éq. 42)."""
    T = len(F.G[0])
    return -log_c + 0.5 * ((T + 3) * LOG2PI + F.logdet) + 0.5 * float(p @ vitesse(F, p))


def diag_et_surdiag_inverse(F):
    """
    Diagonale (T,) et sur-diagonale (T-1,) de G_h^{-1} en O(T) (récurrence de
    Takahashi), sans inverser G_h en entier, pour calculer les traces Tr(G_h^{-1} dG_h).
    """
    e = F.G[1]
    piv = F.cb[1] ** 2
    T = len(piv)
    zd = np.empty(T)
    ze = np.empty(T - 1)
    zd[-1] = 1.0 / piv[-1]
    for i in range(T - 2, -1, -1):
        r = e[i] / piv[i]
        ze[i] = -r * zd[i + 1]
        zd[i] = 1.0 / piv[i] + r * r * zd[i + 1]
    return zd, ze


def gradient_base(F, grad_c, dG):
    """Partie de grad_q H indépendante de p : -grad log pi + 1/2 tr(G^{-1} dG/du_k)."""
    T = len(F.G[0])
    zd, ze = diag_et_surdiag_inverse(F)
    G_u_inv = np.linalg.inv(F.G[2])

    base = -grad_c.copy()
    for k, (dd, de, dGu) in enumerate(dG):
        trace = zd @ dd + 2.0 * (ze @ de) + np.sum(G_u_inv * dGu.T)
        base[T + k] += 0.5 * trace
    return base


def grad_q(F, p, base, dG):
    """grad_q H = base - 1/2 p^T G^{-1} dG G^{-1} p."""
    T = len(F.G[0])
    v = vitesse(F, p)
    vh, vu = v[:T], v[T:]
    g = base.copy()
    for k, (dd, de, dGu) in enumerate(dG):
        quad = dd @ (vh * vh) + 2.0 * (de @ (vh[:-1] * vh[1:])) + vu @ dGu @ vu
        g[T + k] -= 0.5 * quad
    return g


def etat_geometrique(q, y):
    """
    Calcule une fois tout ce qui dépend de q : cible, factorisation, termes du gradient.
    Renvoie None si q est invalide.
    """
    if not dans_domaine_valide(q):
        DIAG["hors_domaine"] += 1
        return None
    log_c, grad_c = log_cible_et_grad(q, y)
    if not (np.isfinite(log_c) and np.all(np.isfinite(grad_c))):
        DIAG["cible_non_finie"] += 1
        return None
    G, dG = metrique_et_derivees_sv(q, len(y))
    try:
        F = factoriser(G)
    except LinAlgError:
        DIAG["G_non_pd"] += 1
        return None
    base = gradient_base(F, grad_c, dG)
    return Etat(np.array(q, dtype=float), log_c, F, dG, base)


def point_fixe_impulsion(e, p, eps, n_fp, tol):
    """Éq. (44) : p_demi = p - eps/2 grad_q H(q, p_demi), q fixé à q(t)."""
    p_demi = p
    for _ in range(n_fp):
        g = grad_q(e.F, p_demi, e.base, e.dG)
        if not np.all(np.isfinite(g)):
            break
        p_new = p - 0.5 * eps * g
        if np.max(np.abs(p_new - p_demi)) < tol:
            return p_new
        p_demi = p_new
    DIAG["echec_point_fixe_p"] += 1
    return None


def point_fixe_position(e, p_demi, v0, eps, T, n_fp, tol):
    """Éq. (45) : q_suiv = q + eps/2 (v0 + G(q_suiv)^{-1} p_demi), résolu par point fixe."""
    q_s, F_s = e.q, e.F
    for _ in range(n_fp):
        q_new = e.q + 0.5 * eps * (v0 + vitesse(F_s, p_demi))
        if not dans_domaine_valide(q_new):
            break
        if np.max(np.abs(q_new - q_s)) < tol:
            return q_new
        q_s = q_new
        F_s = factoriser(metrique_sv(q_s, T))
    DIAG["echec_point_fixe_q"] += 1
    return None


def pas_leapfrog(e, p, eps, y, n_fp=12, tol=1e-7):
    """
    Un pas de leapfrog implicite (éq. 44-46). Renvoie (etat_suivant, p_suivant) ou None.
    Un point fixe non convergé rejette le pas.
    """
    T = len(y)
    try:
        p_demi = point_fixe_impulsion(e, p, eps, n_fp, tol)
        if p_demi is None:
            return None
        v0 = vitesse(e.F, p_demi)
        q_suiv = point_fixe_position(e, p_demi, v0, eps, T, n_fp, tol)
        if q_suiv is None:
            return None
        e_suiv = etat_geometrique(q_suiv, y)
        if e_suiv is None:
            return None
        # Éq. (46) : second demi-pas en impulsion, gradient évalué en q(t+eps)
        p_suiv = p_demi - 0.5 * eps * grad_q(e_suiv.F, p_demi, e_suiv.base, e_suiv.dG)
    except LinAlgError:
        DIAG["echec_algebre"] += 1
        return None
    if not np.all(np.isfinite(p_suiv)):
        DIAG["p_non_fini"] += 1
        return None
    return e_suiv, p_suiv