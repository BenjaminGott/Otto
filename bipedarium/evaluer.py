"""Mesures : distance, temps debout, récompense, énergie, allure."""

import numpy as np

from .envs import RobotsParalleles
from .physique import GENOU_D, GENOU_G


def evaluer(modele_ppo, cfg, n=32, seed=1234, duree_s=None, env=None, poussee=None):
    """Lance n robots sans bruit d'exploration, chacun pour un seul essai.

    poussee : (instants_s, duree_s, forces (n, 3)) appliquée au torse, un instant par robot.
    """
    env = env or RobotsParalleles(cfg, n, seed=seed, duree_max_s=duree_s)
    obs = env.reset()
    n = env.num_envs
    vivant = np.ones(n, bool)
    distance, temps, total, energie = (np.zeros(n) for _ in range(4))
    contacts, traj, decale, allure = [], [], [], []
    avant = None
    for k in range(env.pas_max):
        t = k * env.dt
        if poussee is not None:
            debut = np.broadcast_to(poussee[0], n)
            actif = (debut <= t) & (t < debut + poussee[1])
            env.force_torse = np.asarray(poussee[2]) * (actif & vivant)[:, None]
        action, _ = modele_ppo.predict(obs, deterministic=True)
        obs, rec, fini, infos = env.step(action)
        total += rec * vivant
        a_coup = 0 if avant is None else np.square(np.clip(action, -1, 1) - avant).sum(1)
        avant = np.clip(action, -1, 1)
        # à-coups des moteurs, balancement du torse (rad/s), genoux (degrés)
        allure.append(np.where(vivant[:, None], np.column_stack([
            a_coup * np.ones(n), np.square(env.qvel[:, 3:6]).sum(1),
            -np.degrees(env.qpos[:, [GENOU_G, GENOU_D]])]), np.nan))
        energie += env.puissance * env.dt * vivant
        contacts.append(np.where(vivant[:, None], env.contacts, np.nan))
        traj.append(np.where(vivant[:, None], env.qpos[:, :2], np.nan))
        decale.append(np.where(vivant, env.memoire.decale, np.nan))
        for i in np.flatnonzero(fini & vivant):
            distance[i] = infos[i]["episode"]["distance"]
            temps[i] = infos[i]["episode"]["t"]
        vivant &= ~fini
        if not vivant.any():
            break
    env.force_torse = np.zeros((n, 3))
    masse = env.modele.body_subtreemass[env._torse]
    contacts = np.array(contacts)
    # un pas = un pied qui se pose après avoir quitté le sol
    poses = ((contacts[1:] == 1) & (contacts[:-1] == 0)).sum((0, 2))
    return {
        "cadence": poses / np.maximum(temps, env.dt),
        "distance": distance, "temps": temps, "recompense": total,
        "debout": temps >= env.pas_max * env.dt - 1e-6,
        "cout_transport": energie / (masse * 9.81 * np.maximum(distance, 0.1)),
        "decalage": np.array(decale), "contacts": contacts,
        "allure": np.array(allure), "trajectoire": np.array(traj),
    }


def noter(dossier, cfg, sortie, n=64):
    """Rejoue toutes les sauvegardes d'un dossier et note chacune à l'identique."""
    import csv
    from pathlib import Path

    from stable_baselines3 import PPO

    champs = None
    with open(sortie, "w", newline="") as f:
        for chemin in sorted(Path(dossier).glob("*.zip")):
            r = evaluer(PPO.load(chemin, device="cpu"), cfg, n=n, duree_s=cfg["suivi"]["duree_s"])
            ligne = {
                "pas": int(chemin.stem), "distance": r["distance"].mean(),
                "distance_min": r["distance"].min(), "distance_max": r["distance"].max(),
                "temps_debout": r["temps"].mean(), "reussite": r["debout"].mean(),
                "recompense": r["recompense"].mean(), "cadence": np.median(r["cadence"]),
                "cout_transport": np.median(r["cout_transport"]),
            }
            if champs is None:
                champs = csv.DictWriter(f, ligne)
                champs.writeheader()
            champs.writerow({k: round(float(v), 4) if k != "pas" else v for k, v in ligne.items()})
            f.flush()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import torch
    import yaml

    from .entrainer import reglages

    a = argparse.ArgumentParser(description="Note toutes les étapes sauvegardées d'un entraînement.")
    a.add_argument("--dossier", default="runs/marche/etapes")
    a.add_argument("--config", default="config/marche.yaml")
    a.add_argument("--sortie", default="resultats/journal.csv")
    a.add_argument("--phases", type=int, help="noter avec les règles de cette phase (défaut : la dernière)")
    a = a.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(Path(a.config).read_text())
    Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    phases = len(cfg["phases"]) if a.phases is None else a.phases - 1
    noter(a.dossier, reglages(cfg, phases), a.sortie)
