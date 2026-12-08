import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from essai_nombre_particules import charger_rendements, tirer_triplets
from pmh import pmh


FACTEURS = (1, 1.5, 2, 3, 4)
GRAINES = (201, 202, 203)
PAS_DE_BASE = np.array([0.03, 0.01, 0.02])
N = 256


def tracer(resultats, meilleur, dossier):
    mesures = [
        ("msjd", "MSJD standardisé", "Calibration_pas_MSJD.png"),
    ]
    for colonne, axe_y, fichier in mesures:
        valeurs = resultats.pivot(index="facteur", columns="graine", values=colonne)
        moyennes = valeurs.mean(axis=1)

        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for indice, graine in enumerate(valeurs):
            ax.scatter(valeurs.index + (indice - 1) * 0.055, valeurs[graine],
                       color="#7494a5", alpha=0.85, zorder=3,
                       label="Une exécution" if indice == 0 else None)
        ax.plot(moyennes.index, moyennes, "o-", color="#183c51",
                linewidth=2, label="Moyenne des 3 exécutions", zorder=4)
        ax.axvline(meilleur, color="#168579", linestyle="--", alpha=0.7,
                   label="Facteur retenu par le MSJD")
        ax.set(title="Calibration du PMH sur AUD/USD · N = 256",
               xlabel="Multiplicateur des trois tailles de pas", ylabel=axe_y,
               xticks=FACTEURS)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="best")
        fig.savefig(dossier / fichier, dpi=220)
        plt.close(fig)


def main():
    dossier_defaut = Path(__file__).with_name("essai_calibration_pas")
    parser = argparse.ArgumentParser(description="Comparer les tailles de pas du PMH.")
    parser.add_argument("--sortie", type=Path, default=dossier_defaut)
    args = parser.parse_args()

    fichier_pilote = Path(__file__).with_name("essai_calibration_N") / "triplets_du_pilote.csv"
    y = charger_rendements()
    triplets = pd.read_csv(fichier_pilote) if fichier_pilote.exists() else tirer_triplets(y)
    pilote = triplets[["beta", "phi", "sigma"]].to_numpy()
    depart = pilote[5]
    echelles = pilote.std(axis=0, ddof=1)
    if not np.all(np.isfinite(echelles) & (echelles > 0)):
        raise ValueError("Il faut une échelle positive et finie par paramètre.")

    iterations, chauffe = 1000, 300
    print("{} rendements, N = {}, départ = {}".format(len(y), N, depart), flush=True)
    lignes = []
    for facteur in FACTEURS:
        pas = facteur * PAS_DE_BASE
        for graine in GRAINES:
            print("Facteur {}, graine {}".format(facteur, graine), flush=True)
            chaine, _, _, acceptations = pmh(
                y, depart, pas, N, iterations, graine=graine, afficher=False
            )
            # Même standardisation par le pilote pour les trois paramètres et tous les essais.
            deplacements = np.diff(chaine[chauffe:], axis=0) / echelles
            msjd = np.mean(np.sum(deplacements**2, axis=1))
            taux = acceptations[chauffe:].mean()
            lignes.append((facteur, graine, *pas, taux, msjd))
            print("  MSJD {:.3f}, acceptation {:.1%}".format(msjd, taux), flush=True)

    resultats = pd.DataFrame(lignes, columns=[
        "facteur", "graine", "pas_beta", "pas_phi", "pas_sigma", "acceptation", "msjd"
    ])
    synthese = resultats.groupby("facteur").agg(
        msjd_moyen=("msjd", "mean"),
        msjd_ecart_type=("msjd", "std"),
        acceptation_moyenne=("acceptation", "mean"),
    )
    meilleur = synthese["msjd_moyen"].idxmax()
    args.sortie.mkdir(parents=True, exist_ok=True)
    resultats.to_csv(args.sortie / "calibration_pas_par_chaine.csv", index=False)
    synthese.to_csv(args.sortie / "calibration_pas_synthese.csv")
    tracer(resultats, meilleur, args.sortie)
    print(synthese.round(4).to_string())
    print("Facteur retenu : {} | pas : {}".format(meilleur, meilleur * PAS_DE_BASE))


if __name__ == "__main__":
    main()
