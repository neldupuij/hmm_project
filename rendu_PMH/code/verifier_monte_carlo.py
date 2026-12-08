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
from scipy.stats import norm, rankdata

from essai_nombre_particules import charger_rendements
from pmh import pmh


PARAMETRES = ("beta", "phi", "sigma")
SYMBOLES = ("β", "φ", "σ_η")
N = 256
PAS = np.array([0.09, 0.03, 0.06])


def normaliser_rangs(tirages):
    rangs = rankdata(tirages).reshape(tirages.shape)
    return norm.ppf((rangs - 3/8) / (tirages.size + 1/4))


def variance_interne_et_totale(tirages):
    n = tirages.shape[1]
    intra = tirages.var(axis=1, ddof=1).mean()
    totale = (n - 1) / n * intra + tirages.mean(axis=1).var(ddof=1)
    return intra, totale


def ess(tirages):
    """ESS multi-chaînes, par paires d'autocorrélations positives puis monotones."""
    n = tirages.shape[1]
    intra, totale = variance_interne_et_totale(tirages)
    if totale == 0 or intra == 0:
        return 0.0
    centres = tirages - tirages.mean(axis=1, keepdims=True)
    spectre = np.fft.rfft(centres, n=2*n, axis=1)
    autocov = np.fft.irfft(abs(spectre)**2, n=2*n, axis=1)[:, :n].mean(axis=0) / n
    rho = 1 - (intra - autocov) / totale
    rho[0] = 1
    paires = rho[:2*(n//2)].reshape(-1, 2).sum(axis=1)
    coupures = np.flatnonzero(paires <= 0)
    paires = paires[:coupures[0]] if coupures.size else paires
    tau = max(1.0, -1 + 2 * np.minimum.accumulate(paires).sum())
    return tirages.size / tau


def diagnostics_convergence(tirages):
    """R-hat scindé normalisé par rangs, ESS central et ESS de queue."""
    demi = tirages.shape[1] // 2
    scindes = np.concatenate((tirages[:, :demi], tirages[:, -demi:]))
    rangs = normaliser_rangs(scindes)
    replies = normaliser_rangs(abs(scindes - np.median(scindes)))

    valeurs_rhat = []
    for representation in (rangs, replies):
        intra, totale = variance_interne_et_totale(representation)
        valeurs_rhat.append(np.sqrt(totale / intra) if intra > 0 else np.inf)
    bas, haut = np.quantile(scindes, [0.05, 0.95])
    return max(valeurs_rhat), ess(rangs), min(ess(scindes <= bas), ess(scindes >= haut))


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
    print("Chaîne {}/10 terminée".format(indice+1), flush=True)
    return chaine, acceptations, perf_counter() - debut


def resumer_les_chaines(chaines, acceptations, temps, chauffe):
    """Comparer les moyennes des chaînes et l'incertitude de la postérieure."""
    tirages = chaines[:, chauffe + 1:]
    moyennes = tirages.mean(axis=1)
    par_chaine = pd.DataFrame(moyennes, columns=PARAMETRES)
    par_chaine.insert(0, "graine", np.arange(600, 610))
    par_chaine["acceptation"] = acceptations[:, chauffe:].mean(axis=1)
    par_chaine["secondes"] = temps
    synthese = []
    for indice, nom in enumerate(PARAMETRES):
        valeurs = tirages[:, :, indice]
        rhat, ess_central, ess_queue = diagnostics_convergence(valeurs)
        bas, haut = np.quantile(valeurs, [0.025, 0.975])
        synthese.append([nom, valeurs.mean(), bas, haut, valeurs.std(ddof=1),
                         moyennes[:, indice].std(ddof=1), rhat, ess_central, ess_queue])
    return tirages, par_chaine, pd.DataFrame(
        synthese, columns=["parametre", "moyenne", "q025", "q975", "sd_posterieure",
                           "sd_moyennes_chaines", "rhat", "ess_central", "ess_queue"]
    )


def tracer(sortie, tirages):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    for indice, (axe, symbole) in enumerate(zip(axes, SYMBOLES)):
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
    for axe, nom, symbole in zip(axes, PARAMETRES, SYMBOLES):
        valeurs = par_chaine[nom]
        moyenne = valeurs.mean()
        ecart_type = valeurs.std(ddof=1)
        axe.scatter(indices, valeurs, color="#a83968", zorder=3)
        axe.axhline(moyenne, color="#203e52", linestyle="--", label="Moyenne globale")
        axe.set(title="{} · Écart-type = {:.4f}".format(symbole, ecart_type).replace(".", ","),
                xlabel="Chaîne", xticks=indices)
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
    args = parser.parse_args()
    if args.chauffe < 0 or args.iterations - args.chauffe < 8 or args.travailleurs < 1:
        parser.error("Il faut au moins huit itérations après chauffe et un travailleur.")
    sortie = args.sortie
    sortie.mkdir(parents=True, exist_ok=True)
    graphiques = Path(__file__).resolve().parents[1] / "graphique"
    graphiques.mkdir(exist_ok=True)
    y = charger_rendements()
    with ThreadPoolExecutor(max_workers=args.travailleurs) as pool:
        futures = [pool.submit(lancer_chaine, y, i, args.iterations) for i in range(10)]
        resultats = [future.result() for future in futures]
    chaines, acceptations, temps = map(np.array, zip(*resultats))
    np.savez_compressed(
        sortie / "tirages_parametres.npz", chaines=chaines,
        acceptations=acceptations, chauffe=args.chauffe,
        rendements=y,
        particules=N, pas=PAS, graines=np.arange(600, 610),
    )
    tirages, par_chaine, synthese = resumer_les_chaines(chaines, acceptations, temps, args.chauffe)
    par_chaine.to_csv(sortie / "diagnostics_par_chaine.csv", index=False)
    synthese.to_csv(sortie / "synthese.csv", index=False)
    tracer(graphiques, tirages)
    tracer_variabilite(graphiques, par_chaine)
    print(synthese.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
