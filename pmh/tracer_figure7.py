from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

dossier = Path(__file__).resolve().parent
fichier = dossier / "mesures" / "tirages_parametres.npz"
with np.load(fichier) as resultats:
    chauffe = int(resultats["chauffe"])
    tirages = resultats["chaines"][:, chauffe + 1:, :].reshape(-1, 3)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
for axe, valeurs, nom in zip(axes, tirages.T, ["Beta", "Phi", "Sigma"]):
    axe.hist(valeurs, bins=40, density=True, color="tab:pink")
    axe.set_xlabel(nom)
    print("{}: {:.3f}".format(nom, valeurs.mean()))

axes[0].set_ylabel("Posterior density")
fig.suptitle("PMH results for AUD/USD")
fig.savefig(dossier / "Figure_7_PMH_AUD_USD.png", dpi=220)
plt.close(fig)
