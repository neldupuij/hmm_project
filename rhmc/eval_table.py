"""
Fonctions d'evaluation de l'ESS pour la création de la figure 8 de la section 4.5 de l'article.
"""

import csv
from pathlib import Path
import numpy as np


def calculer_ess_mono(chaine_1d):
    """ESS classique sur une seule chaîne (autocorrélations arrêtées au 1er terme <= 0)."""
    x_raw = np.asarray(chaine_1d, dtype=float)
    n = len(x_raw)
    if n == 0:
        return 0.0

    x = x_raw - x_raw.mean()
    variance = np.dot(x, x) / n
    if variance == 0:
        return 0.0

    autocov = np.correlate(x, x, mode="full")[n - 1 :] / n
    rho = autocov / variance

    somme_rho = 0.0
    for k in range(1, n):
        if rho[k] <= 0:
            break
        somme_rho += rho[k]

    tau = 1.0 + 2.0 * somme_rho
    return float(n / tau)


def calculer_table(echantillons_rmhmc):
    """ESS mono-chaîne par paramètre, colonnes [beta, phi, sigma] de la chaîne RMHMC."""
    ech = np.asarray(echantillons_rmhmc, dtype=float)
    return [
        {"param": nom, "ESS RMHMC": round(calculer_ess_mono(ech[:, col]), 1)}
        for nom, col in [("b", 0), ("p", 1), ("s", 2)]
    ]


def afficher_et_sauvegarder_ess_rmhmc(
    lignes,
    dossier_sortie=None,
    prefixe="table_rmhmc",
    titre="ESS - RMHMC (AUD/USD)",
):
    """Affiche l'évaluation de l'ESS et, si un dossier est donné, l'écrit en .csv et .md."""
    colonnes = ["param", "ESS RMHMC"]

    print("\n" + titre)
    print(f"{'param':6s} {'ESS RMHMC':>12s}")
    for r in lignes:
        print(f"{r['param']:6s} {r['ESS RMHMC']:>12.1f}")

    if dossier_sortie is None:
        return

    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)

    with (dossier / f"{prefixe}.csv").open("w", newline="", encoding="utf-8-sig") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(lignes)

    lignes_md = [
        "| " + " | ".join(colonnes) + " |",
        "| " + " | ".join(["---"] * len(colonnes)) + " |",
        *("| " + " | ".join(str(r[c]) for c in colonnes) + " |" for r in lignes),
    ]
    (dossier / f"{prefixe}.md").write_text("\n".join(lignes_md) + "\n", encoding="utf-8")