import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from filtres_adrien import auxiliary_pf
from pmh import pmh


def charger_rendements():
    # Copie des données FRED (DEXUSAL) déjà présente dans le dépôt, dossier rhmc/ ;
    # téléchargement direct depuis FRED seulement si le fichier est absent.
    fichier = Path(__file__).resolve().parents[2] / "rhmc" / "aud_usd_fred.csv"
    if not fichier.is_file():
        fichier = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSAL&cosd=1994-01-01&coed=2003-12-31"
    taux = pd.read_csv(fichier, index_col=0, parse_dates=True)["DEXUSAL"]
    taux = pd.to_numeric(taux, errors="coerce").dropna().loc["1994":"2003"]
    taux_hebdomadaire = taux.resample("W-TUE").last().dropna()
    rendements = np.log(taux_hebdomadaire).diff().dropna()
    return ((rendements - rendements.mean()) / rendements.std()).to_numpy()


def tirer_triplets(rendements):
    chaine, _, _, acceptations = pmh(
        rendements,
        parametres_initiaux=[0.90, 0.95, 0.24],
        tailles_de_pas=np.array([0.03, 0.01, 0.02]),
        nombre_particules=300,
        nombre_iterations=1500,
        graine=101,
        afficher=False,
    )
    apres_chauffe = chaine[501:]
    rng = np.random.default_rng(77)
    indices = np.sort(rng.choice(len(apres_chauffe), size=10, replace=False))
    print("Pilote : {:.1%} d’acceptation après chauffe.".format(acceptations[500:].mean()))
    return pd.DataFrame({
        "triplet": np.arange(1, len(indices) + 1),
        "iteration": indices + 501,
        "beta": apres_chauffe[indices, 0],
        "phi": apres_chauffe[indices, 1],
        "sigma": apres_chauffe[indices, 2],
    })


def repeter_filtre(rendements, triplets, grille, repetitions, dossier):
    colonnes = ["N", "triplet", "repetition", "graine", "log_L"]
    fichier = dossier / "log_vraisemblances.csv"
    mesures = pd.read_csv(fichier) if fichier.exists() else pd.DataFrame(columns=colonnes)
    essais_termines = set(zip(mesures["N"], mesures["triplet"]))
    graines = np.random.default_rng(202).integers(
        0, 2**63, size=(len(grille), len(triplets), repetitions)
    )
    for i, n in enumerate(grille):
        debut = perf_counter()
        appels = 0
        for j, point in enumerate(triplets.itertuples(index=False)):
            if (n, point.triplet) in essais_termines:
                continue
            sorties = []
            for repetition, graine in enumerate(graines[i, j], start=1):
                log_l = auxiliary_pf(
                    rendements, point.beta, point.phi, point.sigma,
                    N=n, seed=int(graine),
                )
                if not np.isfinite(log_l):
                    raise FloatingPointError("Log-vraisemblance non finie : N={}, triplet {}.".format(n, point.triplet))
                sorties.append((n, point.triplet, repetition, int(graine), log_l))
            bloc = pd.DataFrame(sorties, columns=colonnes)
            mesures = bloc if mesures.empty else pd.concat([mesures, bloc], ignore_index=True)
            temporaire = fichier.with_suffix(".tmp")
            mesures.to_csv(temporaire, index=False)
            temporaire.replace(fichier)
            appels += repetitions
        if appels:
            temps = (perf_counter() - debut) / appels
            print("N = {:4d} | {:.1f} ms par appel au filtre".format(n, 1000 * temps), flush=True)
        else:
            print("N = {:4d} | résultats relus".format(n), flush=True)
    return mesures


def tracer(mesures, variances, seuil, dossier):
    grille = sorted(mesures["N"].unique())
    fig, axes = plt.subplots(2, 5, figsize=(14, 6), layout="constrained")
    for axe, (triplet, donnees) in zip(axes.flat, mesures.groupby("triplet")):
        distributions = [donnees.loc[donnees.N == n, "log_L"] for n in grille]
        axe.boxplot(distributions)
        axe.set_xticks(range(1, len(grille) + 1), grille, rotation=40)
        axe.set_title("Triplet {}".format(triplet))
    fig.suptitle("Log-vraisemblances estimées pour dix triplets du pilote")
    fig.supxlabel("Nombre de particules")
    fig.supylabel("Log-vraisemblance estimée")
    fig.savefig(dossier / "log_vraisemblances.png", dpi=160)
    plt.close(fig)

    fig, axe = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for triplet in variances.columns:
        axe.plot(variances.index, variances[triplet], "o-", alpha=.35)
    axe.plot(variances.index, variances.max(axis=1), "ko-", label="Maximum sur les dix triplets")
    axe.axhline(seuil, linestyle="--", color="tab:red", label="Seuil choisi : {:.2f}".format(seuil))
    axe.set(xscale="log", yscale="log", xlabel="Nombre de particules",
            ylabel="Variance des log-vraisemblances estimées")
    axe.set_xticks(grille, grille)
    axe.legend()
    fig.savefig(dossier / "variance_log_vraisemblance.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rapide", action="store_true", help="Faire 20 répétitions par réglage.")
    args = parser.parse_args()
    base = Path(__file__).with_name("essai_calibration_N")
    base.mkdir(exist_ok=True)
    dossier = base / "rapide" if args.rapide else base
    dossier.mkdir(exist_ok=True)
    rendements = charger_rendements()
    fichier_triplets = base / "triplets_du_pilote.csv"
    if fichier_triplets.exists():
        triplets = pd.read_csv(fichier_triplets)
        print("{} rendements AUD/USD. Triplets du pilote relus.".format(len(rendements)), flush=True)
    else:
        print("{} rendements AUD/USD. Lancement du pilote…".format(len(rendements)), flush=True)
        triplets = tirer_triplets(rendements)
        triplets.to_csv(fichier_triplets, index=False)
    print(triplets.round(4).to_string(index=False), flush=True)

    grille = (16, 32, 64, 128, 256, 512, 1024)
    seuil = 0.30
    repetitions = 20 if args.rapide else 100
    mesures = repeter_filtre(rendements, triplets, grille, repetitions, dossier)
    variances = mesures.groupby(["N", "triplet"])["log_L"].var(ddof=1).unstack()
    maximums = variances.max(axis=1)
    tableau = variances.assign(maximum=maximums)
    tableau.to_csv(dossier / "variances.csv")
    tracer(mesures, variances, seuil, dossier)
    print(tableau.round(3).to_string())

    admissibles = maximums[maximums <= seuil]
    if admissibles.empty:
        print("Aucun N testé ne donne une variance ≤ {:.2f} aux dix triplets.".format(seuil))
    else:
        n = admissibles.index[0]
        libelle = "N provisoire" if args.rapide else "N retenu"
        print("{} : {} | variance maximale : {:.3f}".format(libelle, n, admissibles.iloc[0]))


if __name__ == "__main__":
    main()
