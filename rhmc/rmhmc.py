import numpy as np

from integrator import energie_hamiltonienne, pas_leapfrog_implicite
from sv_geometry import metrique_et_derivees_sv
from sv_model import eval_cible_et_grad


def iteration_rmhmc(q_courant, eps, nb_pas, y, h, rng, n_fp=5):
    """
    Une itération complète RMHMC.
    Retourne (q_suivant, accepte).
    """
    T = len(y)

    log_cible_0, _ = eval_cible_et_grad(q_courant, y, h)
    G_0, _ = metrique_et_derivees_sv(q_courant[2], q_courant[1], q_courant[0], T)

    L_chol = np.linalg.cholesky(G_0)
    p_0 = L_chol @ rng.standard_normal(len(q_courant))

    H_0 = energie_hamiltonienne(q_courant, p_0, log_cible_0, G_0)

    q_prop = q_courant.copy()
    p_prop = p_0.copy()

    for _ in range(nb_pas):
        q_prop, p_prop, ok = pas_leapfrog_implicite(q_prop, p_prop, eps, y, h, n_fp=n_fp)
        if not ok:
            return q_courant.copy(), False

    log_cible_prop, _ = eval_cible_et_grad(q_prop, y, h)
    G_prop, _ = metrique_et_derivees_sv(q_prop[2], q_prop[1], q_prop[0], T)
    H_prop = energie_hamiltonienne(q_prop, p_prop, log_cible_prop, G_prop)

    if not np.isfinite(H_prop):
        return q_courant.copy(), False

    log_alpha = min(0.0, -(H_prop - H_0))
    if np.log(rng.random()) < log_alpha:
        return q_prop, True

    return q_courant.copy(), False


def rmhmc(rendements, trajectoire_h, parametres_initiaux, eps, nb_pas, nombre_iterations, n_fp=5, graine=None, afficher=True):
    """Exécute la chaîne RMHMC et renvoie (chaine, trajectoires, log_cibles, acceptations)."""
    rng = np.random.default_rng(graine)
    y = np.asarray(rendements, dtype=float)
    h = np.asarray(trajectoire_h, dtype=float)
    T = len(y)

    q_courant = np.array(parametres_initiaux, dtype=float)
    log_cible_courante, _ = eval_cible_et_grad(q_courant, y, h)
    if not np.isfinite(log_cible_courante):
        raise ValueError("Les paramètres initiaux doivent être dans le domaine valide.")

    chaine = np.empty((nombre_iterations + 1, 3), dtype=float)
    trajectoires = np.empty((nombre_iterations + 1, T), dtype=float)
    log_cibles = np.empty(nombre_iterations + 1, dtype=float)
    acceptations = np.zeros(nombre_iterations, dtype=bool)

    chaine[0] = q_courant
    trajectoires[0] = h
    log_cibles[0] = log_cible_courante

    for iteration in range(1, nombre_iterations + 1):
        q_suivant, accepte = iteration_rmhmc(
            q_courant=q_courant,
            eps=eps,
            nb_pas=nb_pas,
            y=y,
            h=h,
            rng=rng,
            n_fp=n_fp,
        )
        log_cible_suivante, _ = eval_cible_et_grad(q_suivant, y, h)

        q_courant = q_suivant
        log_cible_courante = log_cible_suivante
        acceptations[iteration - 1] = accepte

        chaine[iteration] = q_courant
        trajectoires[iteration] = h
        log_cibles[iteration] = log_cible_courante

        if afficher and ((iteration) % 1000 == 0 or iteration == 1 or iteration == nombre_iterations):
            print(f"Itération {iteration} | accepté = {accepte} | q = {q_courant}", flush=True)
            
    return chaine, trajectoires, log_cibles, acceptations