"""
Création de la Chaîne RMHMC sur q = [h, u_beta, u_phi, u_sigma].
L'état géométrique de chaque point est calculé une seule fois : la fin d'un pas
sert de début au pas suivant.
"""
import numpy as np

from RMHMC.code.integrator import DIAG, energie_hamiltonienne, etat_geometrique, pas_leapfrog
from RMHMC.code.sv_geometry import depuis_espace_libre


def echantillonner_impulsion(F, rng):
    """
    p ~ N(0, G(q)) sans matrice dense.
    Bloc latent : p_h = U^T z, où U est le facteur bande supérieur (U^T U = G_h).
    Bloc paramètres : p_u = L_u z, où L_u L_u^T = G_u.
    """
    cb = F.cb
    z = rng.standard_normal(cb.shape[1])
    p_h = cb[1] * z
    p_h[1:] += cb[0, 1:] * z[:-1]
    return np.concatenate([p_h, F.Lu @ rng.standard_normal(3)])


def iteration(e, eps, nb_pas, y, rng, n_fp, tol):
    """Une itération de l'algo RMHMC : 
    1) Tirage aléatoire d'une impulsion
    2) nb_pas pas de taille eps de leapfrog
    3) Metropolis Hasting avec l'acceptation/rejet du sample . 
    Renvoie (etat, accepte)."""
    p0 = echantillonner_impulsion(e.F, rng)
    H0 = energie_hamiltonienne(e.log_c, e.F, p0)

    e_prop, p = e, p0
    for _ in range(nb_pas):
        r = pas_leapfrog(e_prop, p, eps, y, n_fp, tol)
        if r is None:
            return e, False
        e_prop, p = r

    H1 = energie_hamiltonienne(e_prop.log_c, e_prop.F, p)

    if not np.isfinite(H1):
        DIAG["H_non_fini"] += 1
        return e, False

    if rng.random() < min(1.0, float(np.exp(min(0.0, H0 - H1)))):
        return e_prop, True
    return e, False


def rmhmc(rendements, etat_initial, eps, nb_pas, nombre_iterations, n_fp=12, tol=1e-7, graine=None, afficher=True):
    """
    Retourne :
      chaine_params : (N+1, 3), ordre [beta, phi, sigma]
      trajectoires  : (N+1, T), états latents h
      log_cibles    : (N+1,)
      acceptations  : (N,) booléen
    """
    rng = np.random.default_rng(graine)
    y = np.asarray(rendements, dtype=float)
    T = len(y)
    q0 = np.asarray(etat_initial, dtype=float)
    if q0.shape != (T + 3,):
        raise ValueError(f"L'etat_initial doit avoir la forme ({T + 3},), reçu {q0.shape}.")

    e = etat_geometrique(q0, y)
    if e is None:
        raise ValueError("L'état initial est hors domaine, non défini positif, ou sa log-cible n'est pas finie.")

    DIAG.clear()
    n = nombre_iterations
    chaine = np.empty((n + 1, 3))
    trajectoires = np.empty((n + 1, T))
    log_cibles = np.empty(n + 1)
    acceptations = np.zeros(n, dtype=bool)

    def enregistrer(i, etat):
        beta, phi, sigma, _ = depuis_espace_libre(etat.q[T:])
        chaine[i] = (beta, phi, sigma)
        trajectoires[i] = etat.q[:T]
        log_cibles[i] = etat.log_c

    enregistrer(0, e)
    for i in range(1, n + 1):
        e, accepte = iteration(e, eps, nb_pas, y, rng, n_fp, tol)
        acceptations[i - 1] = accepte
        enregistrer(i, e)
        if afficher and (i == 1 or i == n or i % 100 == 0):
            b, f, s = chaine[i]
            print(f"Itération {i} | accepté = {accepte} | [beta, phi, sigma] = [{b:.5f}, {f:.5f}, {s:.5f}]",
                  flush=True)

    if afficher:
        print(f"Taux d'acceptation : {acceptations.mean():.1%}", flush=True)
        print(f"Causes de rejet : {dict(DIAG)}", flush=True)

    return chaine, trajectoires, log_cibles, acceptations