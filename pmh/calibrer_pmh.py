"""Calibrer le PMH du brouillon avec le filtre guidé d'Adrien."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from filtres_adrien import auxiliary_pf
from pmh import pmh


def charger_aud_usd():
    fichier = Path(__file__).with_name("aud_usd_fred.csv")
    taux = pd.read_csv(fichier, index_col=0, parse_dates=True)["DEXUSAL"]
    taux = pd.to_numeric(taux, errors="coerce").dropna().loc["1994":"2003"]
    rendements = np.log(taux.resample("W-TUE").last().dropna()).diff().dropna()
    return (rendements - rendements.mean()) / rendements.std()


def main():
    y = charger_aud_usd().to_numpy()
    print("AUD/USD : {} rendements".format(len(y)), flush=True)

    depart = [0.90, 0.95, 0.24]
    pas = np.array([0.03, 0.01, 0.02])
    pilote, _, _, acceptations = pmh(y, depart, pas, 300, 1500, graine=101, afficher=False)
    pilote = pilote[501:]
    centre = pilote.mean(axis=0)
    echelles = pilote.std(axis=0, ddof=1)
    if np.any(echelles <= 0):
        raise RuntimeError("Le pilote doit explorer chaque paramètre.")
    print("Pilote : acceptation={:.3f}, centre={}".format(acceptations[500:].mean(), centre), flush=True)

    # Trois triplets effectivement visités, de sigma faible à sigma élevé.
    ordre = np.argsort(pilote[:, 2])
    points = pilote[ordre[[len(ordre)//10, len(ordre)//2, 9*len(ordre)//10]]]
    print("Points du pilote :", flush=True)
    print(points, flush=True)

    # Seuil pratique choisi ici pour donner un sens opérationnel à « bien sous 1 ».
    cible_variance = 0.3
    nombre_particules = None
    tailles_test = (64, 128, 256, 512, 1024)
    for n in tailles_test:
        debut = perf_counter()
        variances = []
        for indice, theta in enumerate(points):
            estimations = [
                auxiliary_pf(y, *theta, N=n, seed=1000 + 100*indice + repetition)
                for repetition in range(100)
            ]
            variances.append(np.var(estimations, ddof=1))
        if not np.isfinite(variances).all():
            raise RuntimeError("Estimation non finie à N={}.".format(n))
        temps_ms = (perf_counter() - debut) / 300 * 1000
        print("N={:4d} : {}, {:.1f} ms/filtre".format(n, np.round(variances, 3), temps_ms), flush=True)
        if nombre_particules is None and max(variances) <= cible_variance:
            nombre_particules = n
    if nombre_particules is None:
        raise RuntimeError("La grille de N ne permet pas d'atteindre la cible.")
    print("N retenu : {}".format(nombre_particules), flush=True)

    # Comparer deux répétitions par multiplicateur. Le rejet contribue zéro à la MSJD.
    resultats = []
    for facteur in (1.0, 2.0, 3.0, 4.0):
        msjd = []
        taux_acceptation = []
        for graine in (201, 202):
            chaine, _, _, accepte = pmh(
                y, points[1], facteur * pas, nombre_particules, 1000,
                graine=graine, afficher=False,
            )
            deplacements = np.diff(chaine[301:], axis=0) / echelles
            msjd.append(np.mean(np.sum(deplacements**2, axis=1)))
            taux_acceptation.append(accepte[301:].mean())
        resultats.append((np.mean(msjd), facteur, np.mean(taux_acceptation)))
        print("Facteur", facteur, "| Acceptation", np.round(taux_acceptation, 3),
              "| MSJD", np.round(msjd, 3), flush=True)
    _, facteur_msjd, _ = max(resultats)
    print("Facteur de MSJD maximale dans la grille : {:g}".format(facteur_msjd))
    # Pour le réglage de travail, privilégier la plage de l'article
    # si le meilleur essai dans cette plage reste proche du maximum.
    meilleurs = [essai for essai in resultats
                 if 0.20 <= essai[2] <= 0.40 and essai[0] >= 0.95 * max(resultats)[0]]
    _, facteur_retenu, _ = max(meilleurs or resultats)
    print("Pas retenus : {}".format(facteur_retenu * pas), flush=True)


if __name__ == "__main__":
    main()
