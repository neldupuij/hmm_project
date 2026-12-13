"""
Fonctions d'affichage pour la création de la figure 7 de la section 4.5 de l'article.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as loi_beta

NU, S2 = 10.0, 0.05
A_PHI, B_PHI = 20.0, 1.5  
SYMBOLES = ("β", "φ", "σ")


def prior_beta(x):
    return np.exp(x)


def prior_phi(x):
    return loi_beta.pdf((x + 1) / 2, A_PHI, B_PHI) / 2 


def prior_sigma(x):
    v = x ** 2
    return v ** (-(NU / 2 + 1)) * np.exp(-NU * S2 / (2 * v)) * 2 * x


PRIORS = (prior_beta, prior_phi, prior_sigma)


def densite_normalisee(f, grille):
    """Évalue f sur la grille et la normalise à l'aire 1 (règle des trapèzes)."""
    d = f(grille)
    aire = np.sum((d[1:] + d[:-1]) * np.diff(grille)) / 2
    return d / aire


def tracer_densites(echantillons, dossier_sortie=None, nom_fichier="densites_rmhmc.png"):
    """
    Histogramme de chaque paramètre (une chaîne), prior en pointillés.
    """
    ech = np.asarray(echantillons, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")

    for col, ax in enumerate(axes):
        x = ech[:, col]
        ax.hist(x, bins=40, density=True, color="yellow", alpha=0.6, label="Posterior")

        grille = np.linspace(x.min(), x.max(), 400)
        if col == 2:
            grille = grille[grille > 0]
        prior = densite_normalisee(PRIORS[col], grille)
        ax.plot(grille, prior, linestyle="--", color="grey", linewidth=1.5, label="Prior")

        ax.set_xlabel(SYMBOLES[col])
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Densité")
    axes[0].legend(frameon=False)
    fig.suptitle("RMHMC Posterior vs paper's prior on AUD/USD")

    chemin = None
    if dossier_sortie is not None:
        dossier = Path(dossier_sortie)
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / nom_fichier
        fig.savefig(chemin, dpi=220)
    plt.close(fig)
    return chemin