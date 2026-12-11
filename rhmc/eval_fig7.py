from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def _densite_1d_grille(echantillons_1d, nb_points=250, marge=0.12):
    """Estime la densité marginale 1D par noyau gaussien (règle de Silverman)."""
    x = np.asarray(echantillons_1d, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.array([]), np.array([])

    std = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    iqr = float(np.percentile(x, 75) - np.percentile(x, 25)) if len(x) > 3 else std
    echelle = min(std, iqr / 1.34) if (std > 0 and iqr > 0) else max(std, 1e-4)
    bw = max(0.9 * echelle * (len(x) ** (-0.2)), 1e-4)

    x_min, x_max = float(np.min(x)), float(np.max(x))
    etendue = max(x_max - x_min, 1e-4)
    grille = np.linspace(x_min - marge * etendue, x_max + marge * etendue, nb_points)

    densite = np.zeros_like(grille)
    taille_bloc = 500
    norm = 1.0 / (len(x) * bw * np.sqrt(2.0 * np.pi))
    for i in range(0, len(x), taille_bloc):
        z = (grille[:, None] - x[None, i : i + taille_bloc]) / bw
        densite += np.sum(np.exp(-0.5 * z * z), axis=1)
    densite *= norm
    return grille, densite


def _tracer_densite_axe(ax, valeurs_1d, mode="kde", bins=40, couleur=None):
    """Trace soit une courbe KDE lissée, soit un histogramme pour RMHMC."""
    if mode == "hist":
        ax.hist(
            valeurs_1d,
            bins=bins,
            density=True,
            alpha=0.45,
            color=couleur,
            edgecolor=couleur,
            label="RMHMC",
        )
    else:
        g, d = _densite_1d_grille(valeurs_1d)
        ax.plot(g, d, color=couleur, linewidth=2.0, label="RMHMC")


def tracer_densites_rmhmc_audusd(
    echantillons_rmhmc,
    dossier_sortie=None,
    nom_fichier="densites_rmhmc_aud_usd.png",
    mode="kde",
    couleur=None,
):
    """
    Trace les densités marginales a posteriori RMHMC (AUD/USD) en 3 sous-figures
    (a: beta, b: phi, c: sigma).
    `echantillons_rmhmc` : array de forme (N, 3) dans l'ordre [beta, phi, sigma].
    """
    arr = np.asarray(echantillons_rmhmc, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    specs = [(0, "b", "(a)"), (1, "f", "(b)"), (2, "sh", "(c)")]

    for ax, (col, etiquette_param, lettre) in zip(axes, specs):
        _tracer_densite_axe(ax, arr[:, col], mode=mode, couleur=couleur)
        ax.set_xlabel(f"{etiquette_param}  {lettre}")
        ax.set_ylabel("Posterior density")
        ax.grid(alpha=0.25)

    axes[0].legend(loc="best", frameon=True)
    fig.suptitle("Posterior densities (RMHMC) on AUD/USD weekly log-returns")

    chemin = None
    if dossier_sortie is not None:
        dossier = Path(dossier_sortie)
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / nom_fichier
        fig.savefig(chemin, dpi=220)
    plt.close(fig)
    return chemin