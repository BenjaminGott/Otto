"""Ce que le robot perçoit, ce qui lui rapporte des points, et quand il est tombé.

Tout est écrit par lots (une ligne par robot) : l'entraînement parallèle et
l'environnement Gymnasium simple passent par les mêmes fonctions.
"""

from pathlib import Path

import mujoco
import numpy as np

ROBOT_XML = Path(__file__).with_name("robot.xml")

NQ, NV, NU = 28, 27, 21
HANCHE_D, HANCHE_G = 7 + 5, 7 + 11       # flexion des hanches dans qpos
TAILLE_TORSION = 7                       # rotation du bassin par rapport au torse
TAILLE_OBS = 21 + 21 + 3 + 2 + 3 + 3 + 2 + 1
DUREE_SIGNAL = 1.0      # secondes


def charger_modele():
    return mujoco.MjModel.from_xml_path(str(ROBOT_XML))


def _rotation(quat):
    """Matrices de rotation (n, 3, 3), torse vers monde."""
    w, x, y, z = quat.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)


def observer(qpos, qvel, contacts, pied, temps):
    """pied : +1 ou -1, tiré au sort à chaque essai et visible la première seconde.

    Debout les pieds joints, un robot parfaitement symétrique n'a aucune raison
    de partir du pied droit plutôt que du gauche, et il tombe en hésitant. Ce
    signal tranche ; il ne dit rien du mouvement à faire.
    """
    rot = _rotation(qpos[:, 3:7])
    cap = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    vitesse = np.einsum("nji,nj->ni", rot, qvel[:, :3])  # dans le repère du torse
    return np.concatenate([
        qpos[:, 7:],
        qvel[:, 6:] * 0.1,
        rot[:, 2, :],                                    # où est le haut, vu du torse
        np.cos(cap)[:, None], np.sin(cap)[:, None],
        vitesse,
        qvel[:, 3:6] * 0.25,
        contacts,
        (pied * (temps < DUREE_SIGNAL))[:, None],
    ], axis=1).astype(np.float32).clip(-10, 10)


def tombe(qpos, hauteur_sol, cfg_sim):
    rot = _rotation(qpos[:, 3:7])
    return ((qpos[:, 2] - hauteur_sol < cfg_sim["hauteur_chute"])
            | (rot[:, 2, 2] < cfg_sim["redressement_min"]))


def decalage(qpos, moyenne, dt):
    """Moyenne glissante, sur environ une seconde, de l'écart entre les hanches.

    Proche de zéro si chaque jambe passe devant à son tour ; loin de zéro si
    c'est toujours la même.
    """
    return moyenne + (qpos[:, HANCHE_D] - qpos[:, HANCHE_G] - moyenne) * dt / 1.0


def recompense(qpos_avant, qpos, qvel_sous_pas, commande, decale, engrenage, dt, cfg):
    """Points gagnés pendant un pas de décision. Rend le total et le détail."""
    rot = _rotation(qpos[:, 3:7])
    v = (qpos[:, :2] - qpos_avant[:, :2]) / dt
    cap = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    puissance = np.abs(commande[:, None] * engrenage * qvel_sous_pas[:, :, 6:]).sum(-1).mean(-1)
    cible = cfg["vitesse_cible"]
    detail = {
        "avancer": cfg["avancer"] * np.clip(v[:, 0], -cible, cible) / cible,
        "debout": cfg["debout"] * np.clip(rot[:, 2, 2], 0, 1),
        "energie": -cfg["energie"] * puissance,
        "effort": -cfg["effort"] * np.square(commande).sum(-1),
        "boiter": -cfg["boiter"] * np.square(decale),
        "bassin": -cfg["bassin"] * np.square(cap + qpos[:, TAILLE_TORSION]),
        "derive": -cfg["derive"] * (np.square(v[:, 1]) + np.square(cap)),
    }
    detail = {k: x * dt for k, x in detail.items()}
    return sum(detail.values()), detail, puissance


def _symetries(modele):
    """Permutations et signes qui échangent la gauche et la droite du robot."""
    noms = [modele.joint(i).name for i in range(1, modele.njnt)]
    moteurs = [modele.joint(modele.actuator(i).trnid[0]).name for i in range(modele.nu)]

    def miroir(liste):
        perm, signe = [], []
        for nom in liste:
            autre = nom.replace("_left", "_%").replace("_right", "_left").replace("_%", "_right")
            perm.append(liste.index(autre))
            signe.append(-1.0 if nom in ("abdomen_x", "abdomen_z") else 1.0)
        return np.array(perm), np.array(signe)

    pj, sj = miroir(noms)
    pa, sa = miroir(moteurs)
    blocs = [
        (pj, sj), (pj, sj),
        (np.arange(3), np.array([1, -1, 1])),      # direction du haut
        (np.arange(2), np.array([1, -1])),         # cap
        (np.arange(3), np.array([1, -1, 1])),      # vitesse
        (np.arange(3), np.array([-1, 1, -1])),     # rotation
        (np.array([1, 0]), np.ones(2)),            # contacts
        (np.arange(1), np.array([-1])),            # pied de départ
    ]
    perm, signe, debut = [], [], 0
    for p, s in blocs:
        perm.append(p + debut)
        signe.append(s)
        debut += len(p)
    return np.concatenate(perm), np.concatenate(signe).astype(np.float32), pa, sa.astype(np.float32)
