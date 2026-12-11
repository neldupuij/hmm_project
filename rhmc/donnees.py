from pathlib import Path

import numpy as np
import pandas as pd

from sv_geometry import vers_espace_libre

# E[log eps^2] pour eps ~ N(0, 1) : -(gamma + log 2) ≈ -1.2704
ESPERANCE_LOG_CHI2 = -1.2704


def charger_aud_usd(chemin_fichier=None):
    """Charge et normalise les rendements hebdomadaires AUD/USD (1994-2003)."""
    fichier = (
        Path(chemin_fichier)
        if chemin_fichier is not None
        else Path(__file__).with_name("aud_usd_fred.csv")
    )
    taux = pd.read_csv(fichier, index_col=0, parse_dates=True)["DEXUSAL"]
    taux = pd.to_numeric(taux, errors="coerce").dropna().loc["1994":"2003"]
    rendements = np.log(taux.resample("W-TUE").last().dropna()).diff().dropna()
    return (rendements - rendements.mean()) / rendements.std()


def _construire_etat_initial(y, rng, beta_init=0.9, phi_init=0.95, sigma_init=0.24):
    """
    Construit q0 = [h_0..h_{T-1}, log beta, atanh phi, log sigma] (taille T + 3).

    h est estimé à partir de log(y^2) = 2 log beta + h + log eps^2 :
      - on retire 2 log beta et on compense E[log eps^2] ;
      - on lisse sur une fenêtre de 5 pour réduire le bruit de log chi2(1) ;
      - on centre et on recale l'écart-type sur la loi stationnaire du prior latent,
        sigma / sqrt(1 - phi^2).
    Heuristique d'initialisation : ce n'est pas une formule de l'article.
    """
    T = len(y)

    obs = np.log(np.maximum(y ** 2, 1e-8)) - 2.0 * np.log(beta_init) - ESPERANCE_LOG_CHI2

    k = 5
    padded = np.pad(obs, k // 2, mode="edge")
    lisse = np.convolve(padded, np.ones(k) / k, mode="valid")
    lisse = lisse - lisse.mean()

    sd_stat = sigma_init / np.sqrt(1.0 - phi_init ** 2)
    ecart = lisse.std()
    if ecart > 0:
        lisse = lisse * (sd_stat / ecart)

    h0 = lisse + 0.01 * rng.standard_normal(T)
    u0 = vers_espace_libre(beta_init, phi_init, sigma_init)
    return np.concatenate([h0, u0]).astype(float)


def preparer_donnees(
    graine_init=0,
    chemin_audusd=None,
    params_init=(0.90, 0.95, 0.24),
):
    """
    Prépare les rendements AUD/USD et l'état initial conjoint (taille T + 3)
    pour l'expérience de la Section 4.5.
    """
    beta_0, phi_0, sigma_0 = params_init
    y = charger_aud_usd(chemin_audusd).to_numpy()
    rng_init = np.random.default_rng(graine_init)
    etat_initial = _construire_etat_initial(
        y, rng_init, beta_init=beta_0, phi_init=phi_0, sigma_init=sigma_0
    )
    return y, etat_initial, None, "audusd"