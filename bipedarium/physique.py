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
GENOU_G, GENOU_D = HANCHE_G + 1, HANCHE_D + 1
MOTEURS_GENOUX = [6, 12]
CUISSE, TIBIA = 0.40, 0.39               # longueurs (m)
HANCHES_LATERALES = [7 + 3, 7 + 4, 7 + 9, 7 + 10]
TAILLE_TORSION = 7                       # rotation du bassin par rapport au torse
TAILLE_OBS = 21 + 21 + 3 + 2 + 3 + 3 + 2 + 1
DUREE_SIGNAL = 1.0      # secondes
CONTACTS, PIEDS, MAINS = slice(0, 2), slice(2, 8), slice(8, 14)   # dans les capteurs, gauche puis droite
PIED_POSE = 0.03        # hauteur (m) du pied quand il est à plat par terre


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


def raccourci(genoux):
    """De combien (m) une jambe pliée est plus courte qu'une jambe tendue."""
    return CUISSE + TIBIA - np.sqrt(CUISSE**2 + TIBIA**2 + 2 * CUISSE * TIBIA * np.cos(genoux))


class Memoire:
    """Ce qu'il faut retenir d'un pas à l'autre pour juger une foulée."""

    def __init__(self, n):
        self.decale = np.zeros(n)          # quelle jambe est devant, en moyenne sur 1 s
        self.en_l_air = np.zeros((n, 2))   # depuis combien de temps (s) chaque pied vole
        self.au_sol = np.zeros((n, 2))     # ou repose par terre
        self.vol = np.zeros(n)             # temps de vol des pieds qui viennent de se poser
        self.poses = np.zeros(n)           # et combien se posent
        self.appui = np.zeros(n)
        self.commande = np.full((n, NU), np.nan)     # la précédente
        self.pieds = np.full((n, 2, 3), np.nan)      # leur position précédente
        self.saccade = np.zeros(n)
        self.rase = np.zeros(n)
        self.choc = np.zeros(n)
        self.bras = np.zeros(n)
        self.pli = np.zeros(n)
        self.tasse = np.zeros(n)

    def oublier(self, i):
        self.decale[i], self.vol[i], self.poses[i], self.appui[i] = 0, 0, 0, 0
        self.en_l_air[i], self.au_sol[i] = 0, 0
        self.saccade[i], self.rase[i], self.choc[i], self.bras[i] = 0, 0, 0, 0
        self.pli[i], self.tasse[i] = 0, 0
        self.commande[i], self.pieds[i] = np.nan, np.nan

    def noter(self, qpos, capteurs, commande, corps, dt):
        """capteurs : (n, sous-pas, 14), tout ce qui a été mesuré depuis la décision."""
        contacts = capteurs[:, -1, CONTACTS] > 1.0
        self._foulee(qpos, contacts, dt)
        self.saccade = np.nan_to_num(np.square(commande - self.commande)).sum(1)
        self.commande = commande.copy()
        # un pied qui avance en rasant le sol : d'autant plus qu'il est bas et rapide
        pieds = capteurs[:, -1, PIEDS].reshape(-1, 2, 3)
        vitesse = np.linalg.norm(np.nan_to_num(pieds - self.pieds)[..., :2], axis=-1) / dt
        manque = np.clip(1 - (pieds[..., 2] - PIED_POSE) / corps.garde, 0, 1)
        self.rase = (vitesse * np.square(manque) * ~contacts).sum(1)
        self.pieds = pieds.copy()
        # la jambe en l'air se plie-t-elle pour passer ? de 0 (tendue) à 1 (un radian)
        flexion = np.clip(-qpos[:, [GENOU_G, GENOU_D]], 0, 1)
        self.pli = (flexion * ~contacts).sum(1) * (contacts.sum(1) == 1)
        # la jambe qui porte, plus courte (m) que de quelques degrés de flexion : il marche accroupi
        court = raccourci(qpos[:, [GENOU_G, GENOU_D]])
        self.tasse = (np.maximum(court - 0.01, 0) * contacts).sum(1)
        # ce qu'un pied encaisse au-delà d'une fois et demie le poids du corps
        self.choc = np.maximum(capteurs[:, :, CONTACTS].max(1) / corps.poids - 1.5, 0).sum(1)
        # mains loin du corps, ou plus haut que la taille (repère du torse, en m)
        mains = capteurs[:, -1, MAINS].reshape(-1, 2, 3)
        self.bras = (np.square(np.maximum(np.abs(mains[..., 1]) - 0.30, 0))
                     + np.square(np.maximum(mains[..., 2] + 0.25, 0))).sum(1)

    def _foulee(self, qpos, contacts, dt):
        self.decale += (qpos[:, HANCHE_D] - qpos[:, HANCHE_G] - self.decale) * dt / 1.0
        pose = contacts > 0
        se_pose = pose & (self.en_l_air > 0)
        # chaque pied qui se repose est noté sur le temps qu'il a passé en l'air
        self.vol = (se_pose * np.minimum(self.en_l_air, 0.5)).sum(1)
        self.poses = se_pose.sum(1)
        self.en_l_air = np.where(pose, 0, self.en_l_air + dt)
        self.au_sol = np.where(pose, self.au_sol + dt, 0)
        # durée de l'appui en cours quand un seul pied touche le sol (0,4 s au plus)
        duree = np.maximum(self.en_l_air, self.au_sol).min(1)
        self.appui = np.minimum(duree, 0.4) * (pose.sum(1) == 1)


class Corps:
    """Données fixes du robot dont la récompense a besoin."""

    def __init__(self, modele):
        self.engrenage = modele.actuator_gear[:, 0].copy()
        bas, haut = modele.jnt_range[1:].T
        marge = 0.05 * (haut - bas)
        self.bas, self.haut = bas + marge, haut - marge
        self.poids = modele.body_subtreemass[1] * 9.81
        self.garde = 0.10       # hauteur (m) à laquelle un pied qui avance ne rase plus le sol


def recompense(qpos_avant, qpos, qvel_sous_pas, commande, chute, memoire, corps, dt, cfg):
    """Points gagnés pendant un pas de décision. Rend le total et le détail."""
    rot = _rotation(qpos[:, 3:7])
    v = (qpos[:, :2] - qpos_avant[:, :2]) / dt
    cap = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    puissance = np.abs(commande[:, None] * corps.engrenage * qvel_sous_pas[:, :, 6:]).sum(-1).mean(-1)
    angles = qpos[:, 7:]
    butees = (np.maximum(angles - corps.haut, 0) + np.maximum(corps.bas - angles, 0)).sum(-1)
    cible = cfg["vitesse_cible"]
    detail = {
        "avancer": cfg["avancer"] * np.clip(v[:, 0], -cible, cible) / cible,
        "debout": cfg["debout"] * np.clip(rot[:, 2, 2], 0, 1),
        "energie": -cfg["energie"] * puissance,
        "effort": -cfg["effort"] * np.square(commande).sum(-1),
        "derive": -cfg["derive"] * (np.square(v[:, 1]) + np.square(cap)),
        "appui": cfg["appui"] * memoire.appui,
        "envol": -cfg["envol"] * (memoire.au_sol.sum(1) == 0),
        "boiter": -cfg["boiter"] * np.square(memoire.decale),
        "bassin": -cfg["bassin"] * np.square(cap + qpos[:, TAILLE_TORSION]),
        "ecart": -cfg["ecart"] * np.square(qpos[:, HANCHES_LATERALES]).sum(-1),
        "butees": -cfg["butees"] * butees,
        "saccades": -cfg["saccades"] * memoire.saccade,
        "penche": -cfg["penche"] * (1 - np.square(rot[:, 2, 2])),
        "buste": -cfg["buste"] * np.square(qvel_sous_pas[:, :, 3:6]).sum(-1).mean(-1),
        "rase": -cfg["rase"] * memoire.rase,
        "pli": cfg["pli"] * memoire.pli * np.clip(v[:, 0], 0, cible) / cible,
        "tasse": -cfg["tasse"] * memoire.tasse,
        "chocs": -cfg["chocs"] * memoire.choc,
        "bras": -cfg["bras"] * memoire.bras,
    }
    detail = {k: x * dt for k, x in detail.items()}
    detail["foulee"] = cfg["foulee"] * (memoire.vol - cfg["vol_min"] * memoire.poses)
    detail["chute"] = -cfg["chute"] * chute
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
