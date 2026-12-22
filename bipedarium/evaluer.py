"""Mesures : distance, temps debout, récompense, énergie, allure."""

import numpy as np

from .envs import RobotsParalleles


def evaluer(modele_ppo, cfg, n=32, seed=1234, duree_s=None, env=None, poussee=None):
    """Lance n robots sans bruit d'exploration, chacun pour un seul essai.

    poussee : (instants_s, duree_s, forces (n, 3)) appliquée au torse, un instant par robot.
    """
    env = env or RobotsParalleles(cfg, n, seed=seed, duree_max_s=duree_s)
    obs = env.reset()
    n = env.num_envs
    vivant = np.ones(n, bool)
    distance, temps, total, energie = (np.zeros(n) for _ in range(4))
    contacts, traj, decale = [], [], []
    for k in range(env.pas_max):
        t = k * env.dt
        if poussee is not None:
            debut = np.broadcast_to(poussee[0], n)
            actif = (debut <= t) & (t < debut + poussee[1])
            env.force_torse = np.asarray(poussee[2]) * (actif & vivant)[:, None]
        action, _ = modele_ppo.predict(obs, deterministic=True)
        obs, rec, fini, infos = env.step(action)
        total += rec * vivant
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
        "decalage": np.array(decale), "contacts": contacts, "trajectoire": np.array(traj),
    }
