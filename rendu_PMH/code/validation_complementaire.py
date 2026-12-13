"""Vérifications complémentaires du PMH sur l'AUD/USD.

À lancer APRÈS verifier_monte_carlo.py (lit mesures_finales/tirages_parametres.npz).

1. Traces et autocorrélations des 10 chaînes.
2. Prior contre posterior : ce que les données apprennent.
3. ESS, ESS par seconde, et comparaison avec le tableau 8 du papier.
4. Variance de log L̂ au point a posteriori (contrôle du choix N = 256).
5. Volatilité estimée β·exp(h_t/2) au cours du temps.
6. Données simulées : le PMH retrouve-t-il des paramètres connus ?

Sorties : graphiques dans ../graphique/ (préfixe Validation_), tableaux dans validation/.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from essai_nombre_particules import charger_rendements
from filtres_adrien import guided_pf, simulate_sv
from pmh import pmh
from verifier_monte_carlo import N, PAS, PARAMETRES, SYMBOLES, diagnostics_convergence

ICI = Path(__file__).resolve().parent
GRAPHIQUES = ICI.parent / "graphique"
SORTIE = ICI / "validation"
COULEUR = "#a83968"

# Tableau 8 du papier (Shapovalova, 2021) : ESS du PMH sur l'AUD/USD.
ESS_PAPIER = {"beta": 3373.9, "phi": 1546.4, "sigma": 2439.0}


def dates_des_rendements():
    """Mêmes données que charger_rendements(), avec les dates (mardi de chaque semaine)."""
    fichier = ICI.parents[1] / "rhmc" / "aud_usd_fred.csv"
    taux = pd.read_csv(fichier, index_col=0, parse_dates=True)["DEXUSAL"]
    taux = pd.to_numeric(taux, errors="coerce").dropna().loc["1994":"2003"]
    return taux.resample("W-TUE").last().dropna().index[1:]


def densite_prior(nom, x):
    """Densités a priori du papier, normalisées numériquement sur la grille."""
    if nom == "phi":
        d = stats.beta(20, 1.5).pdf((x + 1) / 2) / 2
    elif nom == "sigma":
        # sigma^2 ~ IG(5 ; 0,25), donc p(sigma) = p_IG(sigma^2) * 2 sigma
        d = stats.invgamma(5, scale=0.25).pdf(x**2) * 2 * x
    else:
        # p(beta) ∝ 1/beta : impropre, tracée à une constante près sur la grille
        d = 1 / x
    integrer = getattr(np, "trapezoid", None) or np.trapz
    return d / integrer(d, x)


def autocorrelation(x, retards):
    x = x - x.mean()
    n = len(x)
    var = np.dot(x, x) / n
    return np.array([np.dot(x[: n - k], x[k:]) / n / var for k in retards])


def figure_traces(tirages):
    retards = np.arange(0, 101)
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.5), layout="constrained",
                             gridspec_kw={"width_ratios": [3, 1]})
    for i, symbole in enumerate(SYMBOLES):
        for c in range(tirages.shape[0]):
            axes[i, 0].plot(tirages[c, :, i], lw=0.4, alpha=0.6)
        axes[i, 0].set_ylabel(symbole)
        acf = np.mean([autocorrelation(tirages[c, :, i], retards) for c in range(tirages.shape[0])], axis=0)
        axes[i, 1].bar(retards, acf, width=1.0, color=COULEUR)
        axes[i, 1].set_ylim(-0.1, 1)
        axes[i, 1].set_title("Autocorrélation moyenne", fontsize=9)
    axes[-1, 0].set_xlabel("Itération après chauffe")
    axes[-1, 1].set_xlabel("Retard")
    fig.suptitle("AUD/USD · Traces des 10 chaînes du PMH (N = 256)")
    fig.savefig(GRAPHIQUES / "Validation_traces_autocorrelations.png", dpi=200)
    plt.close(fig)


def figure_prior_posterior(tirages):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for i, (nom, symbole) in enumerate(zip(PARAMETRES, SYMBOLES)):
        x = tirages[:, :, i].ravel()
        bas, haut = np.quantile(x, [0.001, 0.999])
        ecart = haut - bas
        grille = np.linspace(max(1e-3, bas - ecart), haut + ecart, 400)
        if nom == "phi":
            grille = np.linspace(0.6, 0.999, 400)
        if nom == "sigma":
            grille = np.linspace(0.05, 0.5, 400)
        axes[i].hist(x, bins=50, density=True, color=COULEUR, alpha=0.75, label="a posteriori")
        if nom == "beta":
            # Prior impropre p(β) ∝ 1/β (plate sur log β) : pas de densité à tracer.
            axes[i].text(0.03, 0.95, "a priori : p(β) ∝ 1/β\n(impropre, plate en log β)",
                         transform=axes[i].transAxes, va="top", fontsize=8)
        else:
            axes[i].plot(grille, densite_prior(nom, grille), "k--", lw=1.2, label="a priori")
        axes[i].set_xlabel(symbole)
        axes[i].spines[["top", "right"]].set_visible(False)
        axes[i].legend(frameon=False, fontsize=8)
    fig.suptitle("AUD/USD · Loi a priori du papier contre loi a posteriori du PMH")
    fig.savefig(GRAPHIQUES / "Validation_prior_posterior.png", dpi=200)
    plt.close(fig)


def tableau_ess(tirages, secondes, acceptation):
    lignes = []
    temps_total = float(np.sum(secondes))
    for i, nom in enumerate(PARAMETRES):
        rhat, ess_central, ess_queue = diagnostics_convergence(tirages[:, :, i])
        lignes.append({
            "parametre": nom,
            "moyenne": tirages[:, :, i].mean(),
            "rhat": rhat,
            "ess_central": ess_central,
            "ess_queue": ess_queue,
            "ess_pour_1000_tirages": 1000 * ess_central / tirages[:, :, i].size,
            "ess_par_seconde": ess_central / temps_total,
            "ess_papier_tableau_8": ESS_PAPIER[nom],
        })
    tableau = pd.DataFrame(lignes)
    tableau.attrs["temps_total_s"] = temps_total
    tableau.attrs["acceptation"] = acceptation
    return tableau


def variance_au_point_posterieur(y, theta, repetitions=200, graine=11):
    rng = np.random.default_rng(graine)
    lignes = []
    for n in (64, 128, 256, 512, 1024):
        valeurs = [guided_pf(y, *theta, N=n, seed=int(s)) for s in rng.integers(0, 2**62, repetitions)]
        lignes.append({"N": n, "var_log_L": np.var(valeurs, ddof=1)})
    return pd.DataFrame(lignes)


def figure_volatilite(y, dates, tirages, nb_tirages=400, graine=5):
    """Pour des θ tirés dans la posterior, une trajectoire h tirée dans le filtre."""
    rng = np.random.default_rng(graine)
    tous = tirages.reshape(-1, 3)
    choix = tous[rng.choice(len(tous), nb_tirages, replace=False)]
    vols = np.empty((nb_tirages, len(y)))
    for k, (beta, phi, sigma) in enumerate(choix):
        _, h = guided_pf(y, beta, phi, sigma, N=N, seed=int(rng.integers(0, 2**62)),
                         retourner_trajectoire=True)
        vols[k] = beta * np.exp(h / 2)
    q05, q50, q95 = np.quantile(vols, [0.05, 0.5, 0.95], axis=0)
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    ax.plot(dates, np.abs(y), color="0.7", lw=0.6, label="|rendement standardisé|")
    ax.fill_between(dates, q05, q95, color=COULEUR, alpha=0.25, label="intervalle à 90 %")
    ax.plot(dates, q50, color=COULEUR, lw=1.4, label="volatilité β·exp(h_t/2), médiane")
    ax.set_ylabel("écart-type des rendements")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("AUD/USD · Volatilité estimée par le PMH (lissage, incertitude sur θ comprise)")
    fig.savefig(GRAPHIQUES / "Validation_volatilite.png", dpi=200)
    plt.close(fig)
    return pd.DataFrame({"date": dates, "q05": q05, "mediane": q50, "q95": q95})


def chaine_simulee(args):
    y_sim, depart, iterations, graine = args
    chaine, _, _, acc = pmh(y_sim, depart, PAS, N, iterations, graine=graine, afficher=False)
    return chaine, acc


def etude_simulee(theta_vrai, nb_series, nb_chaines, iterations, chauffe, travailleurs, T):
    departs = np.linspace([0.84, 0.88, 0.26], [1.04, 0.97, 0.15], nb_chaines)
    lignes, toutes = [], []
    for s in range(nb_series):
        y_sim, _ = simulate_sv(T, *theta_vrai, seed=1000 + s)
        y_sim = y_sim - y_sim.mean()      # même centrage que les vraies données
        taches = [(y_sim, departs[c], iterations, 7000 + 100 * s + c) for c in range(nb_chaines)]
        with ThreadPoolExecutor(max_workers=travailleurs) as pool:
            res = list(pool.map(chaine_simulee, taches))
        tirages = np.array([r[0] for r in res])[:, chauffe + 1:]
        toutes.append(tirages)
        for i, nom in enumerate(PARAMETRES):
            v = tirages[:, :, i]
            bas, haut = np.quantile(v, [0.025, 0.975])
            lignes.append({"serie": s + 1, "parametre": nom, "vraie_valeur": theta_vrai[i],
                           "moyenne": v.mean(), "q025": bas, "q975": haut,
                           "dans_IC95": bool(bas <= theta_vrai[i] <= haut),
                           "rhat": diagnostics_convergence(v)[0]})
        print("Série simulée {}/{} terminée".format(s + 1, nb_series), flush=True)
    tableau = pd.DataFrame(lignes)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for i, (nom, symbole) in enumerate(zip(PARAMETRES, SYMBOLES)):
        sous = tableau[tableau.parametre == nom]
        axes[i].errorbar(sous.serie, sous.moyenne,
                         yerr=[sous.moyenne - sous.q025, sous.q975 - sous.moyenne],
                         fmt="o", color=COULEUR, capsize=4, label="moyenne et IC à 95 %")
        axes[i].axhline(theta_vrai[i], color="k", ls="--", lw=1, label="vraie valeur")
        axes[i].set(title=symbole, xlabel="Série simulée", xticks=sous.serie)
        axes[i].spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Données simulées (T = {}) : le PMH retrouve-t-il les vrais paramètres ?".format(T))
    fig.savefig(GRAPHIQUES / "Validation_donnees_simulees.png", dpi=200)
    plt.close(fig)
    return tableau


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--chaines", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--chauffe", type=int, default=500)
    parser.add_argument("--travailleurs", type=int, default=4)
    args = parser.parse_args()
    SORTIE.mkdir(exist_ok=True)
    GRAPHIQUES.mkdir(exist_ok=True)

    archive = np.load(ICI / "mesures_finales" / "tirages_parametres.npz")
    chauffe = int(archive["chauffe"])
    tirages = archive["chaines"][:, chauffe + 1:]
    acceptation = float(archive["acceptations"][:, chauffe:].mean())
    secondes = pd.read_csv(ICI / "mesures_finales" / "diagnostics_par_chaine.csv")["secondes"].to_numpy()
    y = charger_rendements()
    dates = dates_des_rendements()
    assert len(dates) == len(y) and np.allclose(archive["rendements"], y)

    figure_traces(tirages)
    figure_prior_posterior(tirages)

    ess = tableau_ess(tirages, secondes, acceptation)
    ess.to_csv(SORTIE / "ess.csv", index=False)
    print("\nESS (temps total {:.0f} s, acceptation {:.1%})".format(ess.attrs["temps_total_s"], acceptation))
    print(ess.round(3).to_string(index=False))

    theta_post = tirages.reshape(-1, 3).mean(axis=0)
    t0 = perf_counter()
    var = variance_au_point_posterieur(y, theta_post)
    var.to_csv(SORTIE / "variance_log_vraisemblance_point_posterieur.csv", index=False)
    print("\nVariance de log L au point a posteriori {} ({:.0f} s)".format(theta_post.round(3), perf_counter() - t0))
    print(var.round(3).to_string(index=False))

    vol = figure_volatilite(y, dates, tirages)
    vol.to_csv(SORTIE / "volatilite.csv", index=False)

    t0 = perf_counter()
    simu = etude_simulee(theta_post, args.series, args.chaines, args.iterations, args.chauffe,
                         args.travailleurs, len(y))
    simu.to_csv(SORTIE / "donnees_simulees.csv", index=False)
    print("\nDonnées simulées ({:.0f} s)".format(perf_counter() - t0))
    print(simu.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
