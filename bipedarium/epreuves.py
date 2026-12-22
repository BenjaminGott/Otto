"""Mises à l'épreuve : on le pousse, on incline le sol, on le bosselle.

    python -m bipedarium.epreuves modeles/marche.zip --sortie resultats/epreuves.json

Le robot n'a connu que le sol plat pendant l'entraînement, sauf mention contraire.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from .envs import RobotsParalleles
from .evaluer import evaluer
from .look import construire

DIRECTIONS = {"dans le dos": (1, 0), "de face": (-1, 0), "de côté": (0, 1)}
FORCES = [50, 100, 150, 200, 250, 300, 400, 500]      # newtons, pendant 0,2 s
PENTES = [-12, -9, -6, -4, -2, 0, 2, 4, 6, 9, 12]     # degrés, + = montée
BOSSES = [0, .02, .04, .06, .08, .10, .12]            # dénivelé maximal, mètres
DUREE_POUSSEE = 0.2


def poussees(ppo, cfg, n):
    res = {}
    for nom, (dx, dy) in DIRECTIONS.items():
        survie = []
        for force in FORCES:
            rng = np.random.default_rng(force)
            # à des instants différents, pour tomber sur toutes les phases du pas
            instants = rng.uniform(4, 6, n)
            f = np.tile([dx * force, dy * force, 0.0], (n, 1))
            if dy:
                f[::2, 1] *= -1               # moitié à gauche, moitié à droite
            r = evaluer(ppo, cfg, n, seed=force, duree_s=11,
                        poussee=(instants, DUREE_POUSSEE, f))
            marchait = r["temps"] > instants
            survie.append(float(r["debout"][marchait].mean()) if marchait.any() else None)
        res[nom] = survie
    return {"forces": FORCES, "duree": DUREE_POUSSEE, "survie": res}


def terrain(ppo, cfg, genre, valeurs, n, terrains=4):
    survie, distance = [], []
    for v in valeurs:
        debout, dist = [], []
        for g in range(terrains if genre == "bosses" and v else 1):
            nb = n // terrains if genre == "bosses" and v else n
            modele, hauteur = construire(genre if v else None, v, graine=g, habille=False)
            env = RobotsParalleles(cfg, nb, seed=100 + g, modele=modele, hauteur_sol=hauteur)
            r = evaluer(ppo, cfg, env=env)
            debout += list(r["debout"])
            dist += list(r["distance"])
            env.close()
        survie.append(float(np.mean(debout)))
        distance.append(float(np.mean(dist)))
    return {"valeurs": valeurs, "survie": survie, "distance": distance}


def endurance(ppo, cfg, n, duree_s=60):
    r = evaluer(ppo, cfg, n, seed=5, duree_s=duree_s)
    c = r["contacts"]                          # (temps, robot, pied)
    g, d = c[80:, :, 0], c[80:, :, 1]
    ok = np.isfinite(g)
    traj = r["trajectoire"]
    allure = r["allure"][80:]                  # une fois lancé
    genoux, sol = allure[..., 2:], c[80:] == 1
    return {
        "duree": duree_s, "robots": n,
        "survie": float(r["debout"].mean()),
        "distance_moyenne": float(r["distance"].mean()),
        "distance_min": float(r["distance"].min()),
        "vitesse": float((r["distance"] / r["temps"]).mean()),
        # écart à la ligne droite juste avant la fin
        "derive_laterale": float(np.nanmean(np.abs(traj[-2, :, 1]))),
        "cout_transport": float(np.median(r["cout_transport"])),
        "decalage_jambes": float(np.nanmean(np.abs(r["decalage"][80:]))),
        "appui_double": float(((g == 1) & (d == 1))[ok].mean()),
        "appui_gauche": float(((g == 1) & (d == 0))[ok].mean()),
        "appui_droit": float(((g == 0) & (d == 1))[ok].mean()),
        "en_l_air": float(((g == 0) & (d == 0))[ok].mean()),
        "pas_par_seconde": float(np.median(r["cadence"])),
        "a_coups": float(np.sqrt(np.nanmean(allure[..., 0]))),
        "balancement_torse": float(np.sqrt(np.nanmean(allure[..., 1]))),
        "genou_appui": float(np.nanmean(genoux[sol])),
        "genou_max": float(np.nanmean(np.nanpercentile(genoux, 98, axis=0))),
        "longueur_pas": float(np.median(r["distance"] / r["temps"] / np.maximum(r["cadence"], .1))),
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("modele")
    a.add_argument("--config", default="config/marche.yaml")
    a.add_argument("--sortie", default="resultats/epreuves.json")
    a.add_argument("--robots", type=int, default=64)
    a.add_argument("--rapide", action="store_true", help="endurance seulement")
    a = a.parse_args()
    torch.set_num_threads(1)               # petits calculs : un seul fil va plus vite
    cfg = yaml.safe_load(Path(a.config).read_text())
    ppo = PPO.load(a.modele, device="cpu")
    res = {"endurance": endurance(ppo, cfg, a.robots)}
    print(json.dumps(res["endurance"], indent=1, ensure_ascii=False), flush=True)
    if not a.rapide:
        res["poussees"] = poussees(ppo, cfg, a.robots)
        print(res["poussees"], flush=True)
        res["pente"] = terrain(ppo, cfg, "pente", PENTES, a.robots)
        print(res["pente"], flush=True)
        res["bosses"] = terrain(ppo, cfg, "bosses", BOSSES, a.robots)
        print(res["bosses"], flush=True)
        Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
        Path(a.sortie).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
