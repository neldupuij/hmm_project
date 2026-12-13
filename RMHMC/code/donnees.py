from pathlib import Path
import numpy as np
import pandas as pd
from sv_model import construire_etat_initial

def charger_aud_usd(chemin_fichier):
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

def preparer_donnees(graine_init, chemin_audusd, params_init):
    """
    Prépare les rendements AUD/USD et l'état initial conjoint
    """
    beta_0, phi_0, sigma_0 = params_init
    y = charger_aud_usd(chemin_audusd).to_numpy()
    rng_init = np.random.default_rng(graine_init)
    etat_initial = construire_etat_initial(
        len(y), rng_init, beta_init=beta_0, phi_init=phi_0, sigma_init=sigma_0
    )
    return y, etat_initial, None, "audusd"