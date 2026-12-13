"""Lancer les dix chaînes finales et vérifier leur convergence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from essai_nombre_particules import charger_rendements
from pmh import pmh


PARAMETRES = ("beta", "phi", "sigma")
SYMBOLES = ("β", "φ", "σ_η")
N = 256
PAS = np.array([0.09, 0.03, 0.06])


def calculer_rhat_classique(tirages):
    """Statistique de Gelman-Rubin standard sur les chaînes brutes."""
    n = tirages.shape[1]
    variance_intra = tirages.var(axis=1, ddof=1).mean()
    variance_inter = n * tirages.mean(axis=1).var(ddof=1)
    variance_totale = ((n - 1) / n) * variance_intra + (1 / n) * variance_inter
    if variance_intra == 0:
        return np.inf
    return float(np.sqrt(variance_totale / variance_intra))


def calculer_ess_mono(chaine_1d):
    """ESS classique sur une seule chaîne (autocorrélations arrêtées au 1er terme <= 0)."""
    n = len(chaine_1d)
    x = chaine_1d - chaine_1d.mean()
    variance = np.dot(x, x) / n
    if variance == 0:
        return 0.0

    autocov = np.correlate(x, x, mode="full")[n - 1:] / n
    rho = autocov / variance

    somme_rho = 0.0
    for k in range(1, n):
        if rho[k] <= 0:
            break
        somme_rho += rho[k]

    tau = 1.0 + 2.0 * somme_rho
    return float(n / tau)


def lancer_chaine(y, indice, iterations):
    depart = np.linspace([0.84, 0.83, 0.30], [1.06, 0.98, 0.18], 10)[indice]
    debut = perf_counter()
    chaine, chemins, log_l, acceptations = pmh(
        y, depart, PAS, N, iterations, graine=600 + indice, afficher=False
    )
    rejets = ~acceptations
    for historique in (chaine, chemins, log_l):
        if not np.isfinite(historique).all():
            raise RuntimeError("Valeur non finie, chaîne {}.".format(indice + 1))
        if not np.array_equal(historique[1:][rejets], historique[:-1][rejets]):
            raise RuntimeError("État modifié après rejet, chaîne {}.".format(indice + 1))
    print("Chaîne {}/10 terminée".format(indice + 1), flush=True)
    return chaine, acceptations, perf_counter() - debut


def resumer_les_chaines(chaines, acceptations, temps, chauffe):
    """Comparer les moyennes des chaînes et calculer l'ESS mono-chaîne."""
    tirages = chaines[:, chauffe + 1:]
    moyennes = tirages.mean(axis=1)

    par_chaine = pd.DataFrame(moyennes, columns=PARAMETRES)
    par_chaine.insert(0, "graine", np.arange(600, 610))
    par_chaine["acceptation"] = acceptations[:, chauffe:].mean(axis=1)
    par_chaine["secondes"] = temps

    synthese = []
    nb_chaines = tirages.shape[0]
    for indice in range(len(PARAMETRES)):
        nom = PARAMETRES[indice]
        valeurs = tirages[:, :, indice]
        rhat = calculer_rhat_classique(valeurs)

        ess_chaines = []
        for c in range(nb_chaines):
            ess_chaines.append(calculer_ess_mono(valeurs[c]))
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
        axe.hist(tirages[:, :, indice].ravel(), bins=40, density=True, color="#cc66a8")
        axe.set_xlabel(symbole)
        axe.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Densité a posteriori")
    fig.suptitle("AUD/USD · Distributions a posteriori du PMH")
    fig.savefig(sortie / "Figure_7_PMH_AUD_USD.png", dpi=220)
    plt.close(fig)


def tracer_variabilite(sortie, par_chaine):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    indices = np.arange(1, len(par_chaine) + 1)
    for indice in range(len(PARAMETRES)):
        axe = axes[indice]
        nom = PARAMETRES[indice]
        symbole = SYMBOLES[indice]
        valeurs = par_chaine[nom]
        moyenne = valeurs.mean()
        ecart_type = valeurs.std(ddof=1)
        axe.scatter(indices, valeurs, color="#a83968", zorder=3)
        axe.axhline(moyenne, color="#203e52", linestyle="--", label="Moyenne globale")
        axe.set(
            title="{} · Écart-type = {:.4f}".format(symbole, ecart_type).replace(".", ","),
            xlabel="Chaîne",
            xticks=indices,
        )
        axe.grid(axis="y", alpha=0.25)
        axe.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Moyenne après chauffe")
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("AUD/USD · Variabilité Monte Carlo entre dix chaînes")
    fig.savefig(sortie / "Variabilite_Monte_Carlo.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--chauffe", type=int, default=1000)
    parser.add_argument("--travailleurs", type=int, default=4)
    parser.add_argument("--sortie", type=Path, default=Path(__file__).with_name("mesures_finales"))
    parser.add_argument("--depuis-sauvegarde", action="store_true")
    args = parser.parse_args()
    if args.chauffe < 0 or args.iterations - args.chauffe < 8 or args.travailleurs < 1:
        parser.error("Il faut au moins huit itérations après chauffe et un travailleur.")

    sortie = args.sortie
    sortie.mkdir(parents=True, exist_ok=True)
    graphiques = Path(__file__).resolve().parents[1] / "graphique"
    graphiques.mkdir(exist_ok=True)
    archive = sortie / "tirages_parametres.npz"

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
        y = charger_rendements()
        with ThreadPoolExecutor(max_workers=args.travailleurs) as pool:
            futures = [pool.submit(lancer_chaine, y, i, args.iterations) for i in range(10)]
            resultats = [future.result() for future in futures]
        chaines = np.array([res[0] for res in resultats])
        acceptations = np.array([res[1] for res in resultats])
        temps = np.array([res[2] for res in resultats])
        np.savez_compressed(
            archive,
            chaines=chaines,
            acceptations=acceptations,
            chauffe=chauffe,
            rendements=y,
            particules=N,
            pas=PAS,
            graines=np.arange(600, 610),
        )

    tirages, par_chaine, synthese = resumer_les_chaines(chaines, acceptations, temps, chauffe)
    # Fichiers à part : ne pas écraser ceux de verifier_monte_carlo.py (autres définitions de R-hat et d'ESS).
    par_chaine.to_csv(sortie / "diagnostics_par_chaine_ess_classique.csv", index=False)
    synthese.to_csv(sortie / "synthese_ess_classique.csv", index=False)
    tracer(graphiques, tirages)
    tracer_variabilite(graphiques, par_chaine)
    print(synthese.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()