import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter


def main():
    dossier = Path(__file__).resolve().parent
    donnees = dossier / "essai_calibration_N" / "variances.csv"
    with donnees.open(newline="", encoding="utf-8") as fichier:
        lignes = sorted(csv.DictReader(fichier), key=lambda ligne: int(ligne["N"]))

    tailles = [int(ligne["N"]) for ligne in lignes]
    variances = [[float(ligne[str(i)]) for i in range(1, 11)] for ligne in lignes]
    maximums = [max(valeurs) for valeurs in variances]
    seuil = 0.30
    retenu = next((i for i, maximum in enumerate(maximums) if maximum <= seuil), None)

    fig, axe = plt.subplots(figsize=(10.5, 5.5), layout="constrained")
    positions = range(len(tailles))
    decalages = (-.19, .12, -.04, .20, -.12, .05, -.15, .16, -.08, .08)
    if retenu is not None:
        axe.axvspan(retenu - .34, retenu + .34, color="#e2f1e9")

    for i, valeurs in enumerate(variances):
        axe.scatter(
            [i + decalage for decalage in decalages], valeurs,
            s=27, color="#087e78" if i == retenu else "#8296a0", alpha=.85,
            label="Variance at one pilot triplet" if i == 0 else None, zorder=3,
        )

    axe.plot(positions, maximums, "D-", color="#183345", markersize=5,
             linewidth=1.6, label="Maximum over 10 triplets", zorder=4)
    axe.axhline(seuil, color="#a44046", linestyle="--", linewidth=1.4,
                label="Chosen threshold ({:.2f})".format(seuil))

    if retenu is not None:
        indices = [retenu - 1, retenu] if retenu else [retenu]
        for i in indices:
            axe.annotate(
                "{:.3f}".format(maximums[i]), (i, maximums[i]),
                xytext=(0, -39) if i == retenu else (0, 10),
                textcoords="offset points", ha="center",
                color="#087e78" if i == retenu else "#183345",
                fontsize=11, weight="bold",
            )

    axe.set(yscale="log", xlabel="Number of particles (N)",
            ylabel="Variance of log-likelihood estimates",
            xlim=(-.48, len(tailles) - .52))
    axe.set_xticks(list(positions), tailles)
    axe.yaxis.set_major_locator(FixedLocator([.03, .10, .30, 1, 3]))
    axe.yaxis.set_major_formatter(FormatStrFormatter("%.2g"))
    axe.minorticks_off()
    axe.grid(axis="y", alpha=.2)
    axe.set_axisbelow(True)
    axe.spines[["top", "right"]].set_visible(False)
    axe.legend(loc="upper right", frameon=False)
    titre = ("Particle filter calibration · N = {} selected".format(tailles[retenu])
             if retenu is not None else "Particle filter calibration")
    axe.set_title(titre)

    sortie = dossier / "Calibration_N_courbe.png"
    fig.savefig(sortie, dpi=220)
    plt.close(fig)
    print(sortie)


if __name__ == "__main__":
    main()
