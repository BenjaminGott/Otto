"""Les deux façons de faire vivre le robot.

- RobotsParalleles : des centaines de robots à la fois, pour l'entraînement.
- BipedariumEnv : un seul robot, interface Gymnasium classique, pour regarder.
"""

import gymnasium as gym
import mujoco
import numpy as np
from mujoco import rollout
from stable_baselines3.common.vec_env import VecEnv

from . import physique
from .physique import GENOU_D, GENOU_G, HANCHE_D, HANCHE_G, NQ, NU, NV

ESPACE_OBS = gym.spaces.Box(-10, 10, (physique.TAILLE_OBS,), np.float32)
ESPACE_ACTION = gym.spaces.Box(-1, 1, (NU,), np.float32)


def _sol_plat(x, y):
    return np.zeros_like(x)


def pose_de_depart(rng, n, cfg_sim, hauteur_sol):
    """Debout, un pied un peu devant l'autre, avec un léger désordre."""
    bruit = cfg_sim["bruit_depart"]
    qpos = np.zeros((n, NQ))
    qpos[:, 3] = 1.0
    qpos[:, 7:] = rng.uniform(-bruit, bruit, (n, NQ - 7))
    ecart = rng.uniform(-1, 1, n) * cfg_sim["ecart_pieds"]
    qpos[:, HANCHE_D] += ecart
    qpos[:, HANCHE_G] -= ecart
    qpos[:, 2] = 1.285 - 0.8 * (1 - np.cos(ecart)) + hauteur_sol(qpos[:, 0], qpos[:, 1])
    if cfg_sim["flexion_depart"]:
        # jambes plus ou moins fléchies, pieds à plat sous le bassin
        flexion = rng.uniform(0, cfg_sim["flexion_depart"], n)
        for hanche, genou in ((HANCHE_D, GENOU_D), (HANCHE_G, GENOU_G)):
            qpos[:, hanche] -= flexion / 2
            qpos[:, genou] -= flexion
            qpos[:, genou + 1] -= flexion / 2
        qpos[:, 2] -= physique.raccourci(flexion)
    qvel = rng.uniform(-bruit, bruit, (n, NV))
    qvel[:, 0] += rng.uniform(0, cfg_sim["elan_depart"], n)
    return qpos, qvel


class RobotsParalleles(VecEnv):
    def __init__(self, cfg, n, seed=0, modele=None, hauteur_sol=_sol_plat, fils=4,
                 duree_max_s=None, bousculer=False):
        super().__init__(n, ESPACE_OBS, ESPACE_ACTION)
        self.cfg, self.cfg_sim = cfg, cfg["simulation"]
        self.modele = modele if modele is not None else physique.charger_modele()
        self.hauteur_sol = hauteur_sol
        self.rng = np.random.default_rng(seed)
        self.sous_pas = self.cfg_sim["pas_par_action"]
        self.dt = self.sous_pas * self.modele.opt.timestep
        self.pas_max = round((duree_max_s or self.cfg_sim["duree_max_s"]) / self.dt)
        self.corps = physique.Corps(self.modele)
        self._simulateur = rollout.Rollout(nthread=fils)
        self._donnees = [mujoco.MjData(self.modele) for _ in range(fils)]
        self._masque = (mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_XFRC_APPLIED)
        self.etat = np.zeros((n, 1 + NQ + NV))
        self.elan = np.zeros((n, NV))
        self.contacts = np.zeros((n, 2))
        self.force_torse = np.zeros((n, 3))      # poussée extérieure (N), pour les tests
        self.pas = np.zeros(n, int)
        self.pied = np.ones(n)
        self.memoire = physique.Memoire(n)
        self.total = np.zeros(n)
        self.x0 = np.zeros(n)
        self._torse = self.modele.body("torso").id
        self._actions = None
        self.bousculer = bousculer

    @property
    def qpos(self):
        return self.etat[:, 1:1 + NQ]

    @property
    def qvel(self):
        return self.etat[:, 1 + NQ:]

    def _relancer(self, i):
        qpos, qvel = pose_de_depart(self.rng, len(i), self.cfg_sim, self.hauteur_sol)
        self.etat[i] = np.concatenate([np.zeros((len(i), 1)), qpos, qvel], 1)
        self.elan[i] = 0
        self.contacts[i] = 1
        self.pas[i] = 0
        self.pied[i] = self.rng.choice([-1.0, 1.0], len(i))
        self.total[i] = 0
        self.memoire.oublier(i)
        self.x0[i] = qpos[:, 0]

    def reset(self):
        self._relancer(np.arange(self.num_envs))
        return self._obs()

    def _obs(self):
        return physique.observer(self.qpos, self.qvel, self.contacts, self.pied, self.pas * self.dt)

    def step_async(self, actions):
        self._actions = np.clip(actions, -1, 1).astype(float)

    def step_wait(self):
        n, u = self.num_envs, self._actions
        if self.bousculer and self.cfg_sim["bousculade"]:
            # de temps en temps, un coup d'épaule dans une direction au hasard
            i = np.flatnonzero(self.rng.random(n) < self.dt / self.cfg_sim["bousculade_tous_les_s"])
            angle = self.rng.uniform(0, 2 * np.pi, len(i))
            force = self.rng.uniform(0, self.cfg_sim["bousculade"], len(i))
            self.qvel[i, 0] += force * np.cos(angle)
            self.qvel[i, 1] += force * np.sin(angle)
        if self.force_torse.any():
            xfrc = np.zeros((n, self.modele.nbody, 6))
            xfrc[:, self._torse, :3] = self.force_torse
            entree, masque = np.concatenate([u, xfrc.reshape(n, -1)], 1), int(self._masque)
        else:
            entree, masque = u, int(mujoco.mjtState.mjSTATE_CTRL)
        etats, capteurs = self._simulateur.rollout(
            self.modele, self._donnees, self.etat,
            np.repeat(entree[:, None], self.sous_pas, 1),
            control_spec=masque, initial_warmstart=self.elan)
        avant = self.qpos.copy()
        self.etat = etats[:, -1].copy()
        self.contacts = (capteurs[:, -1, physique.CONTACTS] > 1.0).astype(float)
        self.memoire.noter(self.qpos, capteurs, u, self.corps, self.dt)
        chute = physique.tombe(self.qpos, self.hauteur_sol(self.qpos[:, 0], self.qpos[:, 1]),
                               self.cfg_sim)
        rec, self.detail, self.puissance = physique.recompense(
            avant, self.qpos, etats[:, :, 1 + NQ:], u, chute, self.memoire, self.corps, self.dt,
            self.cfg["recompense"])
        self.pas += 1
        self.total += rec
        fini = chute | (self.pas >= self.pas_max)
        obs = self._obs()
        infos = [{} for _ in range(n)]
        i = np.flatnonzero(fini)
        if len(i):
            finales = obs[i]
            for k, j in enumerate(i):
                infos[j] = {
                    "terminal_observation": finales[k],
                    "TimeLimit.truncated": not chute[j],
                    "episode": {"r": self.total[j], "l": int(self.pas[j]),
                                "t": self.pas[j] * self.dt,
                                "distance": self.qpos[j, 0] - self.x0[j]},
                }
            self._relancer(i)
            obs[i] = self._obs()[i]
        return obs, rec.astype(np.float32), fini, infos

    def close(self):
        self._simulateur.close()

    def get_attr(self, nom, indices=None):
        return [getattr(self, nom, None)] * len(list(self._get_indices(indices)))

    def set_attr(self, nom, valeur, indices=None):
        setattr(self, nom, valeur)

    def env_method(self, nom, *a, indices=None, **k):
        raise NotImplementedError

    def env_is_wrapped(self, classe, indices=None):
        return [False] * len(list(self._get_indices(indices)))


class BipedariumEnv(gym.Env):
    """Un seul robot. L'affichage est géré par rendu.Camera."""

    metadata = {"render_modes": []}

    def __init__(self, cfg, modele=None, hauteur_sol=_sol_plat, duree_max_s=None):
        self.cfg, self.cfg_sim = cfg, cfg["simulation"]
        self.observation_space, self.action_space = ESPACE_OBS, ESPACE_ACTION
        self.modele = modele if modele is not None else physique.charger_modele()
        self.donnees = mujoco.MjData(self.modele)
        self.hauteur_sol = hauteur_sol
        self.sous_pas = self.cfg_sim["pas_par_action"]
        self.dt = self.sous_pas * self.modele.opt.timestep
        self.pas_max = round((duree_max_s or self.cfg_sim["duree_max_s"]) / self.dt)
        self.corps = physique.Corps(self.modele)
        self._torse = self.modele.body("torso").id

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.modele, self.donnees)
        qpos, qvel = pose_de_depart(self.np_random, 1, self.cfg_sim, self.hauteur_sol)
        self.donnees.qpos[:NQ], self.donnees.qvel[:NV] = qpos[0], qvel[0]
        self.contacts = np.ones((1, 2))
        self.pied = self.np_random.choice([-1.0, 1.0], 1)
        self.pas = 0
        self.memoire = physique.Memoire(1)
        return self._obs(), {}

    def _obs(self):
        d = self.donnees
        return physique.observer(d.qpos[None, :NQ], d.qvel[None, :NV], self.contacts,
                                 self.pied, np.array([self.pas * self.dt]))[0]

    def step(self, action, force_torse=None):
        d = self.donnees
        u = np.clip(action, -1, 1).astype(float)
        d.ctrl[:] = u
        d.xfrc_applied[self._torse, :3] = 0 if force_torse is None else force_torse
        avant, vitesses, capteurs = d.qpos[None, :NQ].copy(), [], []
        for _ in range(self.sous_pas):
            mujoco.mj_step(self.modele, d)
            vitesses.append(d.qvel[:NV].copy())
            capteurs.append(d.sensordata.copy())
        self.contacts = (d.sensordata[None, physique.CONTACTS] > 1.0).astype(float)
        qpos = d.qpos[None, :NQ]
        self.memoire.noter(qpos, np.array(capteurs)[None], u[None], self.corps, self.dt)
        chute = physique.tombe(qpos, self.hauteur_sol(qpos[:, 0], qpos[:, 1]), self.cfg_sim)
        rec, detail, puissance = physique.recompense(
            avant, qpos, np.array(vitesses)[None], u[None], chute, self.memoire, self.corps,
            self.dt, self.cfg["recompense"])
        self.pas += 1
        info = {k: float(v[0]) for k, v in detail.items()} | {"puissance": float(puissance[0])}
        return self._obs(), float(rec[0]), bool(chute[0]), self.pas >= self.pas_max, info
