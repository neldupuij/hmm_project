import csv
from pathlib import Path
import numpy as np


def estimer_ess(echantillons_1d, max_lag=None):
    """
    Estime la taille d'échantillon effectif (ESS) via la somme des autocorrélations
    positives (somme tronquée par FFT).
    """
    x = np.asarray(echantillons_1d, dtype=float)
    n = len(x)
    if n < 4:
        return float(n)

    x_centre = x - np.mean(x)
    var = float(np.dot(x_centre, x_centre) / n)
    if var <= 1e-15:
        return float(n)

    if max_lag is None:
        max_lag = min(n - 1, int(10 * np.log10(n)) * 5)
    max_lag = max(1, min(max_lag, n - 1))

    taille_fft = 1 << (2 * n - 1).bit_length()
    f_x = np.fft.rfft(x_centre, n=taille_fft)
    acf = np.fft.irfft(f_x * np.conjugate(f_x), n=taille_fft)[:n]
    acf = acf / acf[0]

    somme_rho = 0.0
    for lag in range(1, max_lag + 1):
        if acf[lag] <= 0.0:
            break
        somme_rho += acf[lag]

    tau_int = 1.0 + 2.0 * somme_rho
    return float(max(1.0, min(n, n / tau_int)))


def calculer_ess_rmhmc(echantillons_rmhmc):
    """
    Calcule l'ESS RMHMC pour les paramètres dans l'ordre [beta (b), phi (p), sigma (s)]
    (colonnes 0, 1, 2).
    """
    ech = np.asarray(echantillons_rmhmc, dtype=float)
    return [
        {"param": nom, "ESS RMHMC": round(estimer_ess(ech[:, col]), 1)}
        for nom, col in [("b", 0), ("p", 1), ("s", 2)]
    ]


def afficher_et_sauvegarder_ess_rmhmc(
    lignes,
    dossier_sortie=None,
    prefixe="ess_rmhmc_audusd",
    titre="Efficient Sample Size (ESS) - RMHMC (AUD/USD)",
):
    """Affiche et sauvegarde l'ESS RMHMC en .csv et .md."""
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