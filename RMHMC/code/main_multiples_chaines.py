"""Lancer les dix chaînes finales RMHMC et vérifier leur convergence."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from RMHMC.code.donnees import preparer_donnees
from RMHMC.code.eval_fig import PRIORS, SYMBOLES, densite_normalisee
from RMHMC.code.eval_table import calculer_ess_mono
from RMHMC.code.integrator import etat_geometrique
from RMHMC.code.rmhmc import rmhmc


PARAMETRES = ("beta", "phi", "sigma")
DEPARTS_GRILLE = np.linspace([0.84, 0.83, 0.30], [1.06, 0.98, 0.18], 10)


def calculer_rhat_classique(tirages):
    """Statistique de Gelman-Rubin standard sur les chaînes brutes."""
    n = tirages.shape[1]
    variance_intra = tirages.var(axis=1, ddof=1).mean()
    variance_inter = n * tirages.mean(axis=1).var(ddof=1)
    variance_totale = ((n - 1) / n) * variance_intra + (1 / n) * variance_inter
    if variance_intra == 0:
        return np.inf
    return float(np.sqrt(variance_totale / variance_intra))


def lancer_chaine_rmhmc(
    indice,
    iterations,
    eps,
    nb_pas,
    n_fp,
    tol,
    chemin_audusd=None,
):
    graine = 600 + indice
    params_init = tuple(float(v) for v in DEPARTS_GRILLE[indice])
    y, etat_initial, _, _ = preparer_donnees(
        graine_init=graine,
        chemin_audusd=chemin_audusd,
        params_init=params_init,
    )
    y = np.asarray(y, dtype=float)
    etat_initial = np.asarray(etat_initial, dtype=float)

    if etat_geometrique(etat_initial, y) is None:
        raise RuntimeError(f"État initial non exploitable, chaîne {indice + 1}.")

    debut = perf_counter()
    chaine, trajectoires, log_cibles, acceptations = rmhmc(
        rendements=y,
        etat_initial=etat_initial,
        eps=eps,
        nb_pas=nb_pas,
        nombre_iterations=iterations,
        n_fp=n_fp,
        tol=tol,
        graine=graine,
        afficher=True,
    )
    duree = perf_counter() - debut

    rejets = ~acceptations
    for historique in (chaine, trajectoires, log_cibles):
        if not np.isfinite(historique).all():
            raise RuntimeError(f"Valeur non finie, chaîne {indice + 1}.")
        if not np.array_equal(historique[1:][rejets], historique[:-1][rejets]):
            raise RuntimeError(f"État modifié après rejet, chaîne {indice + 1}.")

    print(f"Chaîne RMHMC {indice + 1}/10 terminée ({duree:.1f} s)", flush=True)
    return chaine, acceptations, duree, y


def resumer_les_chaines(chaines, acceptations, temps, chauffe):
    """Comparer les moyennes des chaînes et calculer R-hat et l'ESS mono-chaîne."""
    tirages = chaines[:, chauffe + 1:]
    moyennes = tirages.mean(axis=1)

    par_chaine = pd.DataFrame(moyennes, columns=PARAMETRES)
    par_chaine.insert(0, "graine", np.arange(600, 610))
    par_chaine["acceptation"] = acceptations[:, chauffe:].mean(axis=1)
    par_chaine["secondes"] = temps

    synthese = []
    nb_chaines = tirages.shape[0]
    for indice, nom in enumerate(PARAMETRES):
        valeurs = tirages[:, :, indice]
        rhat = calculer_rhat_classique(valeurs)

        ess_chaines = [calculer_ess_mono(valeurs[c]) for c in range(nb_chaines)]
        par_chaine[f"ess_{nom}"] = ess_chaines

        bas, haut = np.quantile(valeurs, [0.025, 0.975])
        synthese.append([
            nom,
            valeurs.mean(),
            bas,
            haut,
            valeurs.std(ddof=1),
            moyennes[:, indice].std(ddof=1),
            rhat,
            float(np.mean(ess_chaines)),
            float(np.sum(ess_chaines)),
        ])

    colonnes = [
        "parametre",
        "moyenne",
        "q025",
        "q975",
        "sd_posterieure",
        "sd_moyennes_chaines",
        "rhat",
        "ess_moyen_par_chaine",
        "ess_total",
    ]
    return tirages, par_chaine, pd.DataFrame(synthese, columns=colonnes)


def tracer(sortie, tirages):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    for indice in range(len(SYMBOLES)):
        axe = axes[indice]
        symbole = SYMBOLES[indice]
        x = tirages[:, :, indice].ravel()
        axe.hist(x, bins=40, density=True, color="yellow", alpha=0.6, label="Posterior")

        grille = np.linspace(x.min(), x.max(), 400)
        if indice == 2:
            grille = grille[grille > 0]
        prior = densite_normalisee(PRIORS[indice], grille)
        axe.plot(grille, prior, linestyle="--", color="#203e52", linewidth=1.5, label="Prior")

        axe.set_xlabel(symbole)
        axe.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Densité a posteriori")
    axes[0].legend(frameon=False)
    fig.suptitle("AUD/USD · Distributions a posteriori du RMHMC (10 chaînes)")
    fig.savefig(sortie / "Figure_RMHMC_AUD_USD.png", dpi=220)
    plt.close(fig)


def tracer_variabilite(sortie, par_chaine):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    indices = np.arange(1, len(par_chaine) + 1)
    for indice, nom in enumerate(PARAMETRES):
        axe = axes[indice]
        symbole = SYMBOLES[indice]
        valeurs = par_chaine[nom]
        moyenne = valeurs.mean()
        ecart_type = valeurs.std(ddof=1)
        axe.scatter(indices, valeurs, color="#a83968", zorder=3)
        axe.axhline(moyenne, color="#203e52", linestyle="--", label="Moyenne globale")
        axe.set(
            title=f"{symbole} · Écart-type = {ecart_type:.4f}".replace(".", ","),
            xlabel="Chaîne",
            xticks=indices,
        )
        axe.grid(axis="y", alpha=0.25)
        axe.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Moyenne après chauffe")
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("AUD/USD · Variabilité Monte Carlo RMHMC entre dix chaînes")
    fig.savefig(sortie / "Variabilite_Monte_Carlo_RMHMC.png", dpi=220)
    plt.close(fig)


def tracer_chaines(sortie, chaines, chauffe):
    """Trace les trajectoires complètes des dix chaînes pour chaque paramètre."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, layout="constrained")
    iterations_axe = np.arange(chaines.shape[1])
    for indice, symbole in enumerate(SYMBOLES):
        axe = axes[indice]
        for c in range(chaines.shape[0]):
            axe.plot(iterations_axe, chaines[c, :, indice], linewidth=0.8, alpha=0.75)
        axe.axvline(chauffe, color="#203e52", linestyle="--", linewidth=1.2, label="Fin chauffe")
        axe.set_ylabel(symbole)
        axe.grid(axis="y", alpha=0.25)
        axe.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="best")
    axes[-1].set_xlabel("Itération")
    fig.suptitle("AUD/USD · Trajectoires des dix chaînes RMHMC")
    fig.savefig(sortie / "Trace_chaines_RMHMC.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5000) # On fait moins d'itérations que dans l'article pour éviter un trop long temps de calcul
    parser.add_argument("--chauffe", type=int, default=1000)
    parser.add_argument("--travailleurs", type=int, default=os.cpu_count()) # On met le max de coeurs en parallèles pour aller plus vite
    parser.add_argument("--eps", type=float, default=0.3, help="Pas leapfrog")
    parser.add_argument("--nb-pas", type=int, default=10, help="Pas leapfrog par itération")
    parser.add_argument("--n-fp", type=int, default=20, help="Itérations max de point fixe")
    parser.add_argument("--tol", type=float, default=1e-7, help="Tolérance des points fixes")
    parser.add_argument("--chemin-audusd", type=str, default=None)
    parser.add_argument("--processus", action="store_true", help="Utiliser ProcessPoolExecutor au lieu de threads")
    parser.add_argument("--sortie", type=Path, default=Path(__file__).resolve().parent / "resultats" / "multiples_rmhmc")
    parser.add_argument("--depuis-sauvegarde", action="store_true")
    args = parser.parse_args()

    if args.chauffe < 0 or args.iterations - args.chauffe < 8 or args.travailleurs < 1:
        parser.error("Il faut au moins huit itérations après chauffe et un travailleur.")
    if args.eps <= 0 or args.nb_pas < 1 or args.n_fp < 1 or args.tol <= 0:
        parser.error("eps, nb_pas, n_fp et tol doivent être strictement positifs.")

    sortie = args.sortie
    sortie.mkdir(parents=True, exist_ok=True)
    archive = sortie / "tirages_parametres_rmhmc.npz"

    if args.depuis_sauvegarde and archive.exists():
        donnees = np.load(archive)
        chaines = donnees["chaines"]
        acceptations = donnees["acceptations"]
        chauffe = int(donnees["chauffe"])
        ancien_diag = sortie / "diagnostics_par_chaine.csv"
        if ancien_diag.exists():
            temps = pd.read_csv(ancien_diag)["secondes"].to_numpy()
        else:
            temps = np.full(chaines.shape[0], np.nan)
    else:
        chauffe = args.chauffe
        nb_total = len(DEPARTS_GRILLE)
        resultats_par_indice = {}
        Pool = ProcessPoolExecutor if args.processus else ThreadPoolExecutor

        with Pool(max_workers=args.travailleurs) as pool:
            futurs = {
                pool.submit(
                    lancer_chaine_rmhmc,
                    i,
                    args.iterations,
                    args.eps,
                    args.nb_pas,
                    args.n_fp,
                    args.tol,
                    args.chemin_audusd,
                ): i
                for i in range(nb_total)
            }
            for futur in as_completed(futurs):
                idx = futurs[futur]
                resultats_par_indice[idx] = futur.result()
                print(
                    f"Progression : {len(resultats_par_indice)}/{nb_total} chaînes terminées.",
                    flush=True,
                )

        resultats = [resultats_par_indice[i] for i in range(nb_total)]
        chaines = np.array([res[0] for res in resultats])
        acceptations = np.array([res[1] for res in resultats])
        temps = np.array([res[2] for res in resultats])
        y = resultats[0][3]

        np.savez_compressed(
            archive,
            chaines=chaines,
            acceptations=acceptations,
            chauffe=chauffe,
            rendements=y,
            eps=args.eps,
            nb_pas=args.nb_pas,
            n_fp=args.n_fp,
            tol=args.tol,
            graines=np.arange(600, 610),
        )

    tirages, par_chaine, synthese = resumer_les_chaines(chaines, acceptations, temps, chauffe)
    par_chaine.to_csv(sortie / "diagnostics_par_chaine.csv", index=False)
    synthese.to_csv(sortie / "synthese.csv", index=False)
    tracer(sortie, tirages)
    tracer_variabilite(sortie, par_chaine)
    tracer_chaines(sortie, chaines, chauffe)
    print(synthese.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()