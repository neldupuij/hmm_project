import argparse
import time
from pathlib import Path

import numpy as np

from donnees import preparer_donnees
from eval import afficher_et_sauvegarder_tableau, calculer_lignes_tableau
from rmhmc import rmhmc


def parser_arguments():
    parser = argparse.ArgumentParser(
        description="Exécution RMHMC v1 (h fixe) sur série simulée ou AUD/USD"
    )
    parser.add_argument(
        "--mode",
        choices=["sim", "audusd"],
        default="sim",
        help="'sim' (protocole section 4.2 avec paramètres vrais) ou 'audusd' (données réelles)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Lance un test rapide (100 itérations, burn-in 5) au lieu de 20 000 / 1 000",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=20000,
        help="Nombre d'itérations en mode complet (défaut : 20000, section 4.2)",
    )
    parser.add_argument(
        "--burn-in",
        type=int,
        default=1000,
        help="Nombre d'échantillons écartés en burn-in en mode complet (défaut : 1000, section 4.2)",
    )
    parser.add_argument(
        "--graine",
        type=int,
        default=0,
        help="Graine aléatoire pour RMHMC",
    )
    return parser.parse_args()


def main():
    args = parser_arguments()

    if args.test:
        nombre_iterations = 100
        burn_in = 5
    else:
        nombre_iterations = args.iters
        burn_in = args.burn_in

    if not (0 <= burn_in < nombre_iterations):
        raise ValueError("Il faut 0 <= burn_in < nombre_iterations.")

    y, h_fixe, valeurs_vraies, etiquette = preparer_donnees(
        mode=args.mode,
        graine_init=args.graine,
    )
    T = len(y)
    print(
        f"Mode [{etiquette}] : {T} observations | iters={nombre_iterations}, burn_in={burn_in}",
        flush=True,
    )

    # Ordre strict : q = [beta, sigma, phi]
    q_depart = np.array([0.90, 0.24, 0.95], dtype=float)

    # Début du chrono pour calculer ESS/s
    t_debut = time.perf_counter()
    chaine, trajectoires, log_cibles, acceptations = rmhmc(
        rendements=y,
        trajectoire_h=h_fixe,
        parametres_initiaux=q_depart,
        eps=0.05,
        nb_pas=5,
        nombre_iterations=nombre_iterations,
        n_fp=5,
        graine=args.graine,
        afficher=True,
    )
    duree_secondes = time.perf_counter() - t_debut

    dossier_resultats = Path(__file__).resolve().parent / "resultats"
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    prefixe_base = f"v1_{etiquette}_iter{nombre_iterations}"
    fichier_sortie = dossier_resultats / f"{prefixe_base}.npz"

    np.savez(
        fichier_sortie,
        chaine=chaine,
        trajectoires=trajectoires,
        log_cibles=log_cibles,
        acceptations=acceptations,
        q_depart=q_depart,
        h_fixe=h_fixe,
        duree_secondes=duree_secondes,
        valeurs_vraies=(
            np.array([valeurs_vraies["b"], valeurs_vraies["sh"], valeurs_vraies["f"]])
            if valeurs_vraies is not None
            else None
        ),
    )

    echantillons = chaine[burn_in:]
    print("-" * 50)
    print(f"Sauvegardé dans : {fichier_sortie}")
    print(f"Durée exécution : {duree_secondes:.2f} s")
    print(f"Acceptation (post burn-in) : {acceptations[burn_in:].mean():.3f}", flush=True)
    print(f"Moyenne [beta, sigma, phi] : {echantillons.mean(axis=0)}", flush=True)
    print(f"Écart-type [beta, sigma, phi] : {echantillons.std(axis=0, ddof=1)}", flush=True)

    lignes = calculer_lignes_tableau(
        echantillons=echantillons,
        duree_secondes=duree_secondes,
        valeurs_vraies=valeurs_vraies,
    )
    afficher_et_sauvegarder_tableau(
        lignes=lignes,
        dossier_sortie=dossier_resultats,
        prefixe=f"tableau_{prefixe_base}",
        titre=f"Experiment ({etiquette.upper()}, v1 h-fixed): Posterior Moments",
    )


if __name__ == "__main__":
    main()