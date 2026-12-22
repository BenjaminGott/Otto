"""Graphiques des progrès et des épreuves.

    python -m bipedarium.graphiques
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BLEU, ORANGE, VERT = "#257de0", "#f47230", "#00b894"
ENCRE, GRIS, GRILLE = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "text.color": ENCRE,
    "axes.edgecolor": GRILLE, "axes.labelcolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRILLE, "grid.linewidth": .8,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 13,
})
FR = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def _lire(journal):
    with open(journal) as f:
        lignes = list(csv.DictReader(f))
    return {k: [float(x[k]) for x in lignes] for k in lignes[0]}


PHASES = ["tenir debout", "avancer", "encaisser", "allonger le pas", "ralentir", "marcher",
          "plier les genoux", "se redresser", "adoucir", "réussir ses départs", "tendre l'appui",
          "résister"]


def progres(journal, sortie, phases=()):
    j = _lire(journal)
    x = [p / 1e6 for p in j["pas"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for ax, cle, titre in zip(axes, ("distance", "temps_debout", "recompense"),
                              ("Distance parcourue (m)", "Temps debout (s)", "Récompense (points)")):
        ax.plot(x, j[cle], color=BLEU, lw=2, solid_capstyle="round")
        ax.set_title(titre, pad=22)
        ax.set_xlabel("Millions de décisions prises")
        ax.set_ylim(min(0, min(j[cle])), None)
        ax.set_xlim(0, x[-1])
        ax.xaxis.set_major_formatter(FR)
        ax.yaxis.set_major_formatter(FR)
        bornes = [0, *(p / 1e6 for p in phases), x[-1]]
        for i, (d, f) in enumerate(zip(bornes, bornes[1:]), 1):
            if i > 1:
                ax.axvline(d, color="#bdbdbd", lw=.8, ls=(0, (3, 3)), zorder=0)
            if phases:
                ax.text((d + f) / 2, 1.01, str(i), transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", color=GRIS, fontsize=9)
    if phases:
        noms = [f"{i} {n}" for i, n in enumerate(PHASES[:len(phases) + 1], 1)]
        lignes = [noms[i:i + 6] for i in range(0, len(noms), 6)]
        fig.supxlabel("Phases : " + "\n".join("   ".join(x) for x in lignes),
                      fontsize=10, color=GRIS)
    fig.savefig(sortie, dpi=160)
    plt.close(fig)


def epreuves(chemin, sortie):
    e = json.loads(Path(chemin).read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained", sharey=True)
    ax = axes[0]
    for (nom, y), c in zip(e["poussees"]["survie"].items(), (BLEU, ORANGE, VERT)):
        ax.plot(e["poussees"]["forces"], [100 * v for v in y], color=c, lw=2, marker="o", ms=8,
                mec="white", mew=1.5, label=nom, clip_on=False)
    ax.legend(frameon=False, loc="best", title="Poussé…", alignment="left")
    ax.set_title("Une poussée de 0,2 s", pad=12)
    ax.set_xlabel("Force (newtons)")
    ax.set_ylabel("Essais restés debout (%)")
    ax = axes[1]
    ax.plot(e["pente"]["valeurs"], [100 * v for v in e["pente"]["survie"]], color=BLEU, lw=2,
            marker="o", ms=8, mec="white", mew=1.5, clip_on=False)
    ax.set_title("Un sol en pente", pad=12)
    ax.set_xlabel("Descente  ←  degrés  →  montée")
    ax = axes[2]
    ax.plot([100 * v for v in e["bosses"]["valeurs"]], [100 * v for v in e["bosses"]["survie"]],
            color=BLEU, lw=2, marker="o", ms=8, mec="white", mew=1.5, clip_on=False)
    ax.set_title("Un sol bosselé", pad=12)
    ax.set_xlabel("Hauteur des bosses (cm)")
    for ax in axes:
        ax.set_ylim(0, 100)
        ax.xaxis.set_major_formatter(FR)
    fig.savefig(sortie, dpi=160)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--journal", default="resultats/journal.csv")
    a.add_argument("--epreuves", default="resultats/epreuves.json")
    a.add_argument("--phases", default="resultats/phases.json")
    a.add_argument("--sortie", default="medias")
    a = a.parse_args()
    Path(a.sortie).mkdir(exist_ok=True)
    phases = json.loads(Path(a.phases).read_text()) if Path(a.phases).exists() else []
    progres(a.journal, f"{a.sortie}/progres.png", phases)
    if Path(a.epreuves).exists():
        epreuves(a.epreuves, f"{a.sortie}/epreuves.png")


if __name__ == "__main__":
    main()
