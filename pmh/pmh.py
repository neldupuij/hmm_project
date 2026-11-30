import numpy as np

from filtres_adrien import auxiliary_pf, simulate_sv


def calculer_log_prior(parametres):
    beta, phi, sigma = parametres
    if not (beta > 0 and -1 < phi < 1 and sigma > 0):
        return -np.inf

    proportion_phi = (phi + 1) / 2

    log_prior_beta = -np.log(beta)
    log_prior_phi = 19 * np.log(proportion_phi) + 0.5 * np.log1p(-proportion_phi)
    log_prior_sigma = -11 * np.log(sigma) - 0.25 / sigma**2

    return log_prior_beta + log_prior_phi + log_prior_sigma

def pmh(
    rendements,
    parametres_initiaux,
    tailles_de_pas,
    nombre_particules,
    nombre_iterations,
    graine=None,
    afficher=True,
):
    """Renvoyer les paramètres, les trajectoires, les log-vraisemblances et les décisions."""
    rng = np.random.default_rng(graine)

    # Ligne 1. Initialiser le triplet θ⁽⁰⁾.
    parametres_courants = np.array(parametres_initiaux, dtype=float)
    log_prior_courant = calculer_log_prior(parametres_courants)

    if not np.isfinite(log_prior_courant):
        raise ValueError("Le triplet initial doit appartenir au domaine du prior.")

    # Ligne 2. Tirer h₁:ₜ et estimer la vraisemblance pour ce triplet.
    graine_filtre = int(rng.integers(0, 2**63))
    log_vraisemblance_courante, trajectoire_courante = auxiliary_pf(
        rendements,
        *parametres_courants,
        N=nombre_particules,
        seed=graine_filtre,
        retourner_trajectoire=True,
    )

    chaine = np.empty((nombre_iterations + 1, 3))
    trajectoires = np.empty((nombre_iterations + 1, len(rendements)))
    log_vraisemblances = np.empty(nombre_iterations + 1)
    chaine[0] = parametres_courants
    trajectoires[0] = trajectoire_courante
    log_vraisemblances[0] = log_vraisemblance_courante
    acceptations = np.zeros(nombre_iterations, dtype=bool)

    # Ligne 3. La boucle extérieure parcourt les itérations du PMH.
    for iteration in range(1, nombre_iterations + 1):

        # Ligne 4. La marche gaussienne propose les trois paramètres.
        # Chaque taille de pas règle le déplacement de son paramètre.
        bruit = rng.standard_normal(3)
        parametres_candidats = parametres_courants + tailles_de_pas * bruit
        log_prior_candidat = calculer_log_prior(parametres_candidats)

        if np.isfinite(log_prior_candidat):
            # Ligne 5. Le filtre évalue le candidat déjà tiré,
            # sur les mêmes rendements, avec de nouveaux tirages de particules.
            graine_filtre = int(rng.integers(0, 2**63))
            log_vraisemblance_candidate, trajectoire_candidate = auxiliary_pf(
                rendements,
                *parametres_candidats,
                N=nombre_particules,
                seed=graine_filtre,
                retourner_trajectoire=True,
            )

            # Ligne 6. Calculer alpha.
            # En logarithme, prior × vraisemblance devient une somme.
            score_courant = log_prior_courant + log_vraisemblance_courante
            score_candidat = log_prior_candidat + log_vraisemblance_candidate

            # La marche gaussienne est symétrique. Le ratio des q vaut 1.
            # exp(min(0, différence)) équivaut à min(1, exp(différence)).
            difference_log_scores = score_candidat - score_courant
            alpha = np.exp(min(0.0, difference_log_scores))
        else:
            # Hors du domaine, la probabilité d'accepter est zéro.
            # On saute l'appel au filtre.
            alpha = 0.0

        # Tirer U uniformément entre 0 et 1, puis le comparer à alpha.
        uniforme = rng.random()

        if uniforme < alpha:
            # Ligne 7. Accepter ensemble le triplet, le chemin et son estimation.
            parametres_suivants = parametres_candidats
            log_prior_suivant = log_prior_candidat
            log_vraisemblance_suivante = log_vraisemblance_candidate
            trajectoire_suivante = trajectoire_candidate
            acceptations[iteration - 1] = True
        else:
            # Ligne 8. Conserver tout l'état courant après un rejet.
            parametres_suivants = parametres_courants
            log_prior_suivant = log_prior_courant
            log_vraisemblance_suivante = log_vraisemblance_courante
            trajectoire_suivante = trajectoire_courante

        # Ligne 9. Enregistrer l'état retenu avant le prochain tour.
        parametres_courants = parametres_suivants
        log_prior_courant = log_prior_suivant
        log_vraisemblance_courante = log_vraisemblance_suivante
        trajectoire_courante = trajectoire_suivante
        chaine[iteration] = parametres_courants
        trajectoires[iteration] = trajectoire_courante
        log_vraisemblances[iteration] = log_vraisemblance_courante
        if afficher:
            print(
                "Itération {:2d} | alpha = {:.3f} | U = {:.3f} | accepté = {}".format(
                    iteration, alpha, uniforme, acceptations[iteration - 1]
                )
            )

    return chaine, trajectoires, log_vraisemblances, acceptations


if __name__ == "__main__":
    rendements, _ = simulate_sv(25, beta=0.9, phi=0.95, sigma=0.2, seed=1)

    chaine, trajectoires, log_vraisemblances, acceptations = pmh(
        rendements=rendements,
        parametres_initiaux=[0.90, 0.95, 0.24],
        tailles_de_pas=np.array([0.03, 0.01, 0.02]),
        nombre_particules=128,
        nombre_iterations=20,
        graine=7,
    )

    print("Taux d'acceptation : {:.1%}".format(acceptations.mean()))
    print("Triplets enregistrés : {}".format(chaine.shape))
    print("Trajectoires enregistrées : {}".format(trajectoires.shape))
    print("Dernière log-vraisemblance : {:.3f}".format(log_vraisemblances[-1]))
