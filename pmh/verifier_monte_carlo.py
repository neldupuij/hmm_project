"""Contrôler le bruit du filtre, puis la reproductibilité des chaînes PMH."""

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

from calibrer_pmh import charger_aud_usd
from filtres_adrien import auxiliary_pf
from pmh import pmh


PARAMETRES = ("beta", "phi", "sigma")
SYMBOLES = ("β", "φ", "σ_η")
GRILLE_N = (64, 128, 256, 512, 1024)
N = 256
PAS = np.array([0.06, 0.02, 0.04])
SEUIL_VARIANCE = 0.30


def controler_filtre(y):
    """Les rendements et θ restent fixes. Seule la graine du filtre varie."""
    pilote, _, _, _ = pmh(y, [0.90, 0.95, 0.24], PAS / 2, 300, 1500, 101, False)
    pilote = pilote[501:]
    ordre = np.argsort(pilote[:, 2])
    points = pilote[ordre[[100, 500, 900]]]
    mesures = []
    for n in GRILLE_N:
        for point, theta in enumerate(points, start=1):
            debut = perf_counter()
            estimations = [
                auxiliary_pf(y, *theta, N=n, seed=1000 + 100*(point - 1) + repetition)
                for repetition in range(100)
            ]
            if not np.isfinite(estimations).all():
                raise RuntimeError("Log-vraisemblance non finie au point {}, N={}.".format(point, n))
            mesures.append([n, point, *theta, np.var(estimations, ddof=1),
                            10 * (perf_counter() - debut)])
    return pd.DataFrame(mesures, columns=["N", "point", *PARAMETRES,
                                          "variance_log_L", "ms_par_filtre"])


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
    return chaine, chemins, log_l, acceptations, perf_counter() - debut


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


def tracer(sortie, bruit, tirages):
    fig, ax = plt.subplots(figsize=(7.2, 4), layout="constrained")
    for point, valeurs in bruit.groupby("point"):
        ax.loglog(valeurs.N, valeurs.variance_log_L, "o-", label="Triplet {}".format(point))
    ax.axhline(SEUIL_VARIANCE, ls="--", color="gray", label="Seuil choisi 0,30")
    ax.set(xlabel="Nombre de particules", ylabel="Variance de la log-vraisemblance estimée")
    ax.legend()
    fig.savefig(sortie / "bruit_filtre.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(11, 7), layout="constrained")
    for i, symbole in enumerate(SYMBOLES):
        for valeurs in tirages[:, :, i]:
            axes[i, 0].plot(valeurs, lw=.45, alpha=.55)
        axes[i, 0].set(ylabel=symbole, xlabel="Itération après chauffe")
        axes[i, 1].hist(tirages[:, :, i].ravel(), bins=40, density=True, color="#a83968")
        axes[i, 1].set(xlabel=symbole, ylabel="Densité")
        axes[i, 2].scatter(np.arange(1, 11), tirages[:, :, i].mean(axis=1), color="#13776e")
        axes[i, 2].set(xlabel="Chaîne", ylabel="Moyenne de {}".format(symbole))
    fig.savefig(sortie / "chaines_et_posterieures.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--chauffe", type=int, default=1000)
    parser.add_argument("--travailleurs", type=int, default=4)
    parser.add_argument("--sortie", type=Path, default=Path(__file__).with_name("mesures"))
    args = parser.parse_args()
    if args.chauffe < 0 or args.iterations - args.chauffe < 8 or args.travailleurs < 1:
        parser.error("Il faut au moins huit itérations après chauffe et un travailleur.")
    sortie = args.sortie
    sortie.mkdir(parents=True, exist_ok=True)
    serie = charger_aud_usd()
    y = serie.to_numpy()
    bruit = controler_filtre(y)
    bruit.to_csv(sortie / "bruit_filtre.csv", index=False)
    maxima = bruit.groupby("N").variance_log_L.max()
    print("Variance maximale par N :", flush=True)
    print(maxima, flush=True)
    # Le filtre compilé libère le verrou Python pendant la boucle des semaines.
    with ThreadPoolExecutor(max_workers=args.travailleurs) as pool:
        futures = [pool.submit(lancer_chaine, y, i, args.iterations) for i in range(10)]
        resultats = [future.result() for future in futures]
    chaines, chemins, log_l, acceptations, temps = map(np.array, zip(*resultats))
    np.savez_compressed(
        sortie / "tirages.npz", chaines=chaines, trajectoires=chemins,
        log_vraisemblances=log_l, acceptations=acceptations, chauffe=args.chauffe,
        rendements=y, dates=serie.index.to_numpy(dtype="datetime64[D]"),
        particules=N, pas=PAS, graines=np.arange(600, 610),
    )
    tirages, par_chaine, synthese = resumer_les_chaines(chaines, acceptations, temps, args.chauffe)
    par_chaine.to_csv(sortie / "diagnostics_par_chaine.csv", index=False)
    synthese.to_csv(sortie / "synthese.csv", index=False)
    tracer(sortie, bruit, tirages)
    print(synthese.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
