import argparse
import time
from pathlib import Path

import numpy as np

from donnees import preparer_donnees
from eval_fig7 import tracer_densites_rmhmc_audusd
from eval_table8 import afficher_et_sauvegarder_ess_rmhmc, calculer_ess_rmhmc
from integrator import etat_geometrique
from rmhmc import rmhmc

PARAMS_INIT = (0.90, 0.95, 0.24)  # ordre (beta, phi, sigma), identique à donnees.py


def parser_arguments():
    parser = argparse.ArgumentParser(
        description="RMHMC conjoint (h + paramètres) sur AUD/USD (Section 4.5)"
    )
    parser.add_argument("--test", action="store_true", help="Test rapide (100 itérations, burn-in 5)")
    parser.add_argument("--iters", type=int, default=10000, help="Nombre d'itérations")
    parser.add_argument("--burn-in", type=int, default=1000, help="Itérations écartées")
    parser.add_argument("--graine", type=int, default=0)
    parser.add_argument("--eps", type=float, default=0.1, help="Pas leapfrog")
    parser.add_argument("--nb-pas", type=int, default=40, help="Pas leapfrog par itération")
    parser.add_argument("--n-fp", type=int, default=12, help="Itérations max de point fixe")
    parser.add_argument("--tol", type=float, default=1e-7, help="Tolérance des points fixes")
    parser.add_argument("--chemin-audusd", type=str, default=None)
    parser.add_argument("--mode-graphe", choices=["kde", "hist"], default="hist")
    return parser.parse_args()


def main():
    args = parser_arguments()
    n, burn_in = (100, 5) if args.test else (args.iters, args.burn_in)
    if not 0 <= burn_in < n:
        raise ValueError("Il faut 0 <= burn_in < nombre_iterations.")
    if args.eps <= 0 or args.nb_pas < 1 or args.n_fp < 1 or args.tol <= 0:
        raise ValueError("eps, nb_pas, n_fp et tol doivent être strictement positifs.")

    y, etat_initial, _, etiquette = preparer_donnees(
        graine_init=args.graine,
        chemin_audusd=args.chemin_audusd,
        params_init=PARAMS_INIT,
    )
    y = np.asarray(y, dtype=float)
    etat_initial = np.asarray(etat_initial, dtype=float)
    T = len(y)

    # Contrôle de l'état initial avant de lancer la chaîne
    print(f"Init : écart-type de h_0 = {etat_initial[:T].std():.3f}", flush=True)
    if etat_geometrique(etat_initial, y) is None:
        raise RuntimeError("État initial non exploitable (hors domaine, matrice G non Positive Définie ou cible non finie).")

    print(f"Mode [{etiquette}] : T={T} | dim={T + 3} | iters={n}, burn_in={burn_in} | "
          f"eps={args.eps}, nb_pas={args.nb_pas}, n_fp={args.n_fp}, tol={args.tol:.1e}", flush=True)

    t0 = time.perf_counter()
    chaine, trajectoires, log_cibles, acceptations = rmhmc(
        rendements=y,
        etat_initial=etat_initial,
        eps=args.eps,
        nb_pas=args.nb_pas,
        nombre_iterations=n,
        n_fp=args.n_fp,
        tol=args.tol,
        graine=args.graine,
        afficher=True,
    )
    duree = time.perf_counter() - t0

    dossier = Path(__file__).resolve().parent / "resultats"
    dossier.mkdir(parents=True, exist_ok=True)
    prefixe = f"v2_{etiquette}_iter{n}"
    fichier = dossier / f"{prefixe}.npz"
    np.savez(fichier, chaine=chaine, trajectoires=trajectoires, log_cibles=log_cibles,
             acceptations=acceptations, etat_initial=etat_initial, duree_secondes=duree,
             eps=args.eps, nb_pas=args.nb_pas, n_fp=args.n_fp, tol=args.tol, burn_in=burn_in)

    # chaine[i] est l'état après i itérations ; acceptations[i-1] correspond à l'itération i.
    echantillons = chaine[burn_in + 1:]

    print("-" * 55)
    print(f"Sauvegardé dans : {fichier}")
    print(f"Durée exécution : {duree:.2f} s")
    print(f"Acceptation (post burn-in) : {acceptations[burn_in:].mean():.3f}")
    print(f"Moyenne [beta, phi, sigma] : {echantillons.mean(axis=0)}")
    print(f"Écart-type [beta, phi, sigma] : {echantillons.std(axis=0, ddof=1)}")

    lignes_ess = calculer_ess_rmhmc(echantillons)
    afficher_et_sauvegarder_ess_rmhmc(
        lignes=lignes_ess,
        dossier_sortie=dossier,
        prefixe=f"ess_{prefixe}",
        titre="ESS RMHMC - AUD/USD (v2 joint)",
    )

    chemin_fig = tracer_densites_rmhmc_audusd(
        echantillons_rmhmc=echantillons,
        dossier_sortie=dossier,
        nom_fichier=f"densites_{prefixe}.png",
        mode=args.mode_graphe,
    )
    print(f"Densités sauvegardées dans : {chemin_fig}")


if __name__ == "__main__":
    main()