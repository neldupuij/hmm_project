from pathlib import Path

import numpy as np
import pandas as pd

from essai_nombre_particules import charger_rendements
from pmh import pmh


def comparer_pas(rendements, depart, echelles, iterations=1000, chauffe=300):
    pas_de_base = np.array([0.03, 0.01, 0.02])
    resultats = []

    for facteur, graine in ((1, 201), (2, 202)):
        pas = facteur * pas_de_base
        print("Essai facteur {} · pas {}".format(facteur, pas), flush=True)
        chaine, _, _, acceptations = pmh(
            rendements, depart, pas, 256, iterations, graine=graine, afficher=False
        )

        deplacements = np.diff(chaine[chauffe:], axis=0) / echelles
        msjd = np.mean(np.sum(deplacements**2, axis=1))
        taux = acceptations[chauffe:].mean()
        print("Acceptation : {:.1%} | MSJD : {:.3f}".format(taux, msjd), flush=True)
        resultats.append((facteur, *pas, graine, taux, msjd))

    return pd.DataFrame(
        resultats,
        columns=["facteur", "pas_beta", "pas_phi", "pas_sigma",
                 "graine", "acceptation", "msjd"],
    )


def main():
    dossier = Path(__file__).with_name("essai_calibration_N")
    triplets = pd.read_csv(dossier / "triplets_du_pilote.csv")
    valeurs = triplets[["beta", "phi", "sigma"]].to_numpy()
    depart = valeurs[5]
    echelles = valeurs.std(axis=0, ddof=1)
    if np.any(echelles <= 0):
        raise ValueError("Il faut une échelle positive pour chaque paramètre.")

    y = charger_rendements()
    print("{} rendements · N = 256 · départ : {}".format(len(y), depart.round(4)), flush=True)
    resultats = comparer_pas(y, depart, echelles)
    resultats.to_csv(dossier / "essai_taille_des_pas.csv", index=False)
    print(resultats.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
