import csv
from pathlib import Path
import numpy as np

def intervalle_hpd(echantillons_1d, credibilite=0.95):
    """Calcule l'intervalle de plus haute densité a posteriori (95% HPD)."""
    x = np.sort(np.asarray(echantillons_1d, dtype=float))
    n = len(x)
    if n == 0:
        return np.nan, np.nan
    k = max(1, int(np.floor(credibilite * n)))
    if k >= n:
        return float(x[0]), float(x[-1])
    largeurs = x[k:] - x[: n - k]
    idx_min = int(np.argmin(largeurs))
    return float(x[idx_min]), float(x[idx_min + k])


def estimer_mode_1d(echantillons_1d, nb_bins=40):
    """Estime le mode marginal via l'histogramme le plus dense (simple et sans dépendance lourde)."""
    x = np.asarray(echantillons_1d, dtype=float)
    if len(x) == 0:
        return np.nan
    if np.allclose(x, x[0]):
        return float(x[0])
    counts, edges = np.histogram(x, bins=nb_bins)
    idx_max = int(np.argmax(counts))
    return float(0.5 * (edges[idx_max] + edges[idx_max + 1]))


def estimer_ess(echantillons_1d, max_lag=None):
    """
    Estime la taille d'échantillon effectif (ESS) via la somme des autocorrélations
    positives (méthode de Geyer / somme tronquée).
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

    # Autocorrélation via FFT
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

import csv
from pathlib import Path
import numpy as np


def calculer_lignes_tableau(echantillons, duree_secondes, valeurs_vraies=None):
    """Calcule les lignes [b, f, sh] à partir de echantillons (N_post, 3)."""
    valeurs_vraies = valeurs_vraies or {}
    lignes = []

    for nom, col in [("b", 0), ("f", 2), ("sh", 1)]:
        serie = echantillons[:, col]
        hpd_l, hpd_u = intervalle_hpd(serie, credibilite=0.95)
        ess_val = estimer_ess(serie)
        vrai = valeurs_vraies.get(nom, None)

        lignes.append({
            "param": nom,
            "Mean": round(float(np.mean(serie)), 4),
            "Mode": round(estimer_mode_1d(serie), 4),
            "95% HPDl": round(hpd_l, 4),
            "95% HPDu": round(hpd_u, 4),
            "True": round(float(vrai), 4) if vrai is not None else "N/A",
            "ESS": round(ess_val, 1),
            "ESS/s": round(ess_val / max(duree_secondes, 1e-9), 4),
        })
    return lignes


def afficher_et_sauvegarder_tableau(
    lignes, dossier_sortie=None, prefixe="rmhmc_tableau", titre="Resultats RMHMC"
):
    """Affiche le tableau et l'enregistre en .csv et .md si dossier_sortie est donné."""
    colonnes = ["param", "Mean", "Mode", "95% HPDl", "95% HPDu", "True", "ESS", "ESS/s"]

    print("\n" + titre)
    print(
        f"{'param':6s} {'Mean':>8s} {'Mode':>8s} {'95% HPDl':>9s} {'95% HPDu':>9s} "
        f"{'True':>8s} {'ESS':>8s} {'ESS/s':>8s}"
    )
    for r in lignes:
        print(
            f"{r['param']:6s} {r['Mean']:8.4f} {r['Mode']:8.4f} "
            f"{r['95% HPDl']:9.4f} {r['95% HPDu']:9.4f} "
            f"{str(r['True']):>8s} {r['ESS']:8.1f} {r['ESS/s']:8.4f}"
        )

    if dossier_sortie is None:
        return

    dossier = Path(dossier_sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_csv = dossier / f"{prefixe}.csv"
    chemin_md = dossier / f"{prefixe}.md"

    with chemin_csv.open("w", newline="", encoding="utf-8-sig") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(lignes)

    lignes_md = [
        "| " + " | ".join(colonnes) + " |",
        "| " + " | ".join(["---"] * len(colonnes)) + " |",
        *( "| " + " | ".join(str(r[c]) for c in colonnes) + " |" for r in lignes ),
    ]
    chemin_md.write_text("\n".join(lignes_md) + "\n", encoding="utf-8")