"""Vérifie que les bases tiennent : physique identique partout, miroir exact."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml
from gymnasium.utils.env_checker import check_env

from bipedarium import physique
from bipedarium.entrainer import creer
from bipedarium.envs import BipedariumEnv, RobotsParalleles
from bipedarium.look import construire
from bipedarium.physique import NQ, NV

CFG = yaml.safe_load((Path(__file__).parents[1] / "config/marche.yaml").read_text())


def test_env_gymnasium_conforme():
    check_env(BipedariumEnv(CFG), skip_render_check=True)


def test_un_robot_ou_plusieurs_meme_resultat():
    """L'environnement simple et le parallèle donnent la même trajectoire."""
    seul, foule = BipedariumEnv(CFG), RobotsParalleles(CFG, 3, seed=0)
    seul.reset(seed=0)
    foule.reset()
    seul.donnees.qpos[:], seul.donnees.qvel[:] = foule.qpos[1], foule.qvel[1]
    seul.pied = foule.pied[1:2]
    rng = np.random.default_rng(0)
    for _ in range(15):
        a = rng.uniform(-.5, .5, (3, 21)).astype(np.float32)
        obs, rec, fini, _ = foule.step(a)
        o, r, chute, _, _ = seul.step(a[1])
        assert not fini[1] and not chute
        np.testing.assert_allclose(o, obs[1], atol=1e-4)
        assert r == pytest.approx(rec[1], abs=1e-5)


def test_habillage_sans_effet_physique():
    nu, habille = physique.charger_modele(), construire()[0]
    assert nu.body_subtreemass[1] == pytest.approx(habille.body_subtreemass[1])
    np.testing.assert_allclose(nu.body_inertia, habille.body_inertia, atol=1e-9)
    qpos = []
    for m in (nu, habille):
        d = mujoco.MjData(m)
        d.ctrl[:] = .1
        for _ in range(200):
            mujoco.mj_step(m, d)
        qpos.append(d.qpos.copy())
    np.testing.assert_allclose(*qpos, atol=1e-6)


def _miroir(qpos, qvel, contacts, modele):
    _, _, pa, _ = physique._symetries(modele)
    po, so, _, _ = physique._symetries(modele)
    pj, sj = po[:21], so[:21]
    q, v = qpos.copy(), qvel.copy()
    q[:, 1] *= -1
    q[:, 4] *= -1
    q[:, 6] *= -1
    q[:, 7:] = qpos[:, 7:][:, pj] * sj
    v[:, 1] *= -1
    v[:, 3] *= -1
    v[:, 5] *= -1
    v[:, 6:] = qvel[:, 6:][:, pj] * sj
    return q, v, contacts[:, ::-1]


def test_miroir_observation_et_physique():
    """Un monde vu dans un miroir évolue comme le miroir du monde."""
    modele = physique.charger_modele()
    po, so, pa, sa = physique._symetries(modele)
    env, image = RobotsParalleles(CFG, 4, seed=1), RobotsParalleles(CFG, 4, seed=1)
    env.reset()
    q, v, c = _miroir(env.qpos, env.qvel, env.contacts, modele)
    image.etat[:, 1:1 + NQ], image.etat[:, 1 + NQ:], image.contacts[:] = q, v, c
    image.pied = -env.pied
    rng = np.random.default_rng(2)
    for _ in range(8):
        a = rng.uniform(-.4, .4, (4, 21))
        o1, r1, *_ = env.step(a)
        o2, r2, *_ = image.step(a[:, pa] * sa)
        np.testing.assert_allclose(o1[:, po] * so, o2, atol=2e-2)
        np.testing.assert_allclose(r1, r2, atol=1e-3)


def test_cerveau_symetrique():
    env = RobotsParalleles(CFG, 2, seed=0)
    p = creer(CFG, env).policy
    obs = torch.randn(5, physique.TAILLE_OBS)
    miroir = obs[:, p.perm_obs] * p.signe_obs
    a, b = p._moyenne(obs), p._moyenne(miroir)
    torch.testing.assert_close(a[:, p.perm_act] * p.signe_act, b)
    torch.testing.assert_close(p.predict_values(obs), p.predict_values(miroir))


def test_chute_termine_l_essai():
    env = RobotsParalleles(CFG, 2, seed=0)
    env.reset()
    for _ in range(200):
        _, _, fini, infos = env.step(np.zeros((2, 21)))
        if fini[0]:
            assert not infos[0]["TimeLimit.truncated"]
            assert infos[0]["episode"]["t"] < 5
            return
    pytest.fail("un robot sans force devrait s'écrouler")


def test_avancer_rapporte_plus_que_rester_plante():
    q0 = np.zeros((1, NQ))
    q0[:, 2], q0[:, 3] = 1.28, 1
    q1 = q0.copy()
    q1[:, 0] = .03
    arg = (np.zeros((1, 5, NV)), np.zeros((1, 21)), np.zeros(1, bool), physique.Memoire(1),
           physique.Corps(physique.charger_modele()), .025, CFG["recompense"])
    assert physique.recompense(q0, q1, *arg)[0] > physique.recompense(q0, q0, *arg)[0]


@pytest.mark.parametrize("terrain,valeur", [("pente", 6), ("pente", -6), ("bosses", .06)])
def test_hauteur_du_terrain(terrain, valeur):
    """La fonction hauteur() colle au sol réellement simulé (lancer de rayon)."""
    m, hauteur = construire(terrain, valeur, graine=3, habille=False)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    sol = m.geom("floor").id
    for x, y in ((5.03, .4), (12.27, -.83), (0.2, 0.1)):
        g = np.array([-1], np.int32)
        dist = mujoco.mj_rayHfield(m, d, sol, np.array([x, y, 20.]), np.array([0, 0, -1.]))
        dist = dist[0] if isinstance(dist, tuple) else dist
        assert 20 - dist == pytest.approx(float(hauteur(x, y)), abs=.012)


def test_seuls_les_vrais_pas_comptent():
    """Un long appui sur un pied rapporte, piétiner très vite presque rien."""
    def total(images_par_pas):
        m, somme = physique.Memoire(1), 0
        for k in range(200):
            gauche = (k // images_par_pas) % 2
            m.noter(np.zeros((1, NQ)), np.array([[gauche, 1 - gauche]]), .025)
            somme += m.foulee()[0]
        return somme
    assert total(16) > 5 * total(2)
