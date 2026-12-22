"""Le film des progrès et le GIF principal.

    python -m bipedarium.film

Les étapes montrées sont listées dans config/film.yaml.
"""

import argparse
from pathlib import Path

import yaml
from stable_baselines3 import PPO

from .rendu import IPS, Plan, en_gif, enregistrer, tourner


def heures(pas, cfg):
    """Temps passé à s'exercer, vécu par l'ensemble des robots."""
    h = pas * cfg["simulation"]["pas_par_action"] * 0.005 / 3600
    return f"{h:.0f} h d'essais" if h >= 1 else "Premier essai"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--config", default="config/marche.yaml")
    a.add_argument("--film", default="config/film.yaml")
    a.add_argument("--sortie", default="medias")
    a.add_argument("--seulement", choices=["gif", "film"])
    a.add_argument("--hauteur", type=int, default=1080)
    a = a.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    film = yaml.safe_load(Path(a.film).read_text())
    sortie = Path(a.sortie)
    charge = {}

    def cerveau(chemin):
        if chemin not in charge:
            charge[chemin] = PPO.load(chemin, device="cpu")
        return charge[chemin]

    def prise(e, duree):
        return enregistrer(cerveau(e["modele"]), cfg, duree, graine=e.get("graine", 0),
                           terrain=e.get("terrain"), valeur=e.get("valeur", 0.0),
                           poussees=[tuple(p) for p in e.get("poussees", [])])

    if a.seulement != "film":
        g = film["gif"]
        etapes = [e for e in film["etapes"] if e["nom"] in g["etapes"]]
        n = round(g["duree"] * IPS)
        plan = Plan([prise(e, g["duree"]) for e in etapes],
                    [heures(e["pas"], cfg) for e in etapes], [e["nom"] for e in etapes], n,
                    camera=dict(distance=g.get("recul", 3.6)))
        video = tourner([plan], sortie / "etapes.mp4", taille=(g["largeur"], g["hauteur"]), pas=2)
        en_gif(video, sortie / "etapes.gif", largeur=g["largeur"])

    if a.seulement != "gif":
        plans = []
        for e in film["etapes"] + film.get("epreuves", []):
            p = prise(e, e["duree"])
            titre = heures(e["pas"], cfg) if "pas" in e else e["nom"]
            plans.append(Plan([p], [titre], [e["nom"] if "pas" in e else e.get("detail", "")],
                              round(e["duree"] * IPS), camera=e.get("camera", {})))
        H = a.hauteur
        tourner(plans, sortie / "evolution.mp4", taille=(H * 16 // 9, H))


if __name__ == "__main__":
    main()
