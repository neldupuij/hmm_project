from pathlib import Path
import numpy as np
import pandas as pd
from sv_model import simuler_sv


def charger_aud_usd(chemin_fichier=None):
    """Charge et normalise les rendements hebdomadaires AUD/USD (1994-2003)."""
    fichier = Path(chemin_fichier) if chemin_fichier is not None else Path(__file__).with_name("aud_usd_fred.csv")
    taux = pd.read_csv(fichier, index_col=0, parse_dates=True)["DEXUSAL"]
    taux = pd.to_numeric(taux, errors="coerce").dropna().loc["1994":"2003"]
    rendements = np.log(taux.resample("W-TUE").last().dropna()).diff().dropna()
    return (rendements - rendements.mean()) / rendements.std()


def preparer_donnees(mode="sim", T_sim=1000, graine_sim=42, graine_init=0):
    """
    [PROTOCOLE SECTION 4.2 / CHOIX v1]
    - mode='sim'    : série SV simulée avec paramètres vrais connus (colonne True).
    - mode='audusd' : rendements réels AUD/USD (valeurs vraies inconnues -> None).
    """
    if mode == "sim":
        # Exemple de paramètres vrais (à ajuster selon la série TS de la Table 2)
        beta_true = 1.189
        phi_true = 0.959
        sigma_true = 0.089

        rng_sim = np.random.default_rng(graine_sim)
        y, h_true = simuler_sv(
            T=T_sim,
            beta_true=beta_true,
            phi_true=phi_true,
            sigma_true=sigma_true,
            rng=rng_sim,
        )
        # [HORS ARTICLE / CHOIX v1] : h reste fixe pendant l'échantillonnage en v1
        h_fixe = h_true.copy()
        valeurs_vraies = {"b": beta_true, "f": phi_true, "sh": sigma_true}
        return y, h_fixe, valeurs_vraies, "sim"

    if mode == "audusd":
        y = charger_aud_usd().to_numpy()
        T = len(y)
        rng = np.random.default_rng(graine_init)
        h_init = np.log(np.maximum(y**2, 1e-6))
        h_init = h_init - np.mean(h_init) + 0.05 * rng.standard_normal(T)
        return y, h_init, None, "audusd"

    raise ValueError(f"Mode inconnu : {mode!r}. Utiliser 'sim' ou 'audusd'.")