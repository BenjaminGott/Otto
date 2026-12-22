"""Filmer le robot : enregistrer un essai, puis le mettre en images.

L'essai est simulé une fois et gardé en mémoire ; le dessin des images, lent sur
CPU, est ensuite réparti sur plusieurs processus.
"""

import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .envs import BipedariumEnv
from .look import construire

IPS = 40                    # une image par décision du réseau
ORANGE, ENCRE, GRIS, BLANC = (255, 102, 20), (24, 27, 33), (92, 98, 108), (255, 255, 255)


# --------------------------------------------------------------- enregistrer

@dataclass
class Prise:
    qpos: np.ndarray
    distance: np.ndarray
    chute: int | None                     # image où il tombe
    terrain: str | None = None
    valeur: float = 0.0
    graine: int = 0
    forces: np.ndarray | None = None
    hauteur: np.ndarray = field(default=None)   # sol sous le robot


def enregistrer(ppo, cfg, duree_s, graine=0, terrain=None, valeur=0.0, poussees=()):
    """Un essai filmé. Une fois tombé, les moteurs se coupent et le corps s'affaisse.

    poussees : liste de (instant_s, duree_s, (fx, fy, fz)) en newtons, sur le torse.
    """
    modele, hauteur = construire(terrain, valeur, graine, habille=False)
    env = BipedariumEnv(cfg, modele, hauteur, duree_max_s=duree_s)
    obs, _ = env.reset(seed=graine)
    x0 = env.donnees.qpos[0]
    qpos, dist, forces, sols, chute = [], [], [], [], None
    for k in range(round(duree_s * IPS)):
        q = env.donnees.qpos
        qpos.append(q.copy())
        dist.append(dist[chute] if chute is not None else q[0] - x0)
        sols.append(float(hauteur(q[0], q[1])))
        t, force = k / IPS, np.zeros(3)
        for debut, longueur, f in poussees:
            if debut <= t < debut + longueur:
                force += f
        forces.append(force)
        action = (np.zeros(21) if chute is not None
                  else ppo.predict(obs, deterministic=True)[0])
        obs, _, tombe, _, _ = env.step(action, force_torse=force)
        if tombe and chute is None:
            chute = k
    return Prise(np.array(qpos), np.array(dist), chute, terrain, valeur, graine,
                 np.array(forces), np.array(sols))


# ------------------------------------------------------------------ dessiner

@lru_cache(None)
def police(taille, gras=True):
    nom = "Bold" if gras else "Medium"
    for chemin in (f"/usr/share/fonts/opentype/inter/Inter-{nom}.otf",):
        if Path(chemin).exists():
            return ImageFont.truetype(chemin, taille)
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold" if gras else "normal")), taille)


def lisser(x, secondes):
    """Moyenne glissante centrée, pour que la caméra ne tremble pas."""
    n = max(1, round(secondes * IPS)) | 1
    y = np.pad(x, n // 2, mode="edge")
    return np.convolve(y, np.ones(n) / n, "valid")


class Studio:
    """Dessine une prise dans une image de taille donnée."""

    def __init__(self, prise, largeur, hauteur, azimut=118, elevation=-9, distance=3.6,
                 vise=0.82):
        self.prise = prise
        self.modele, _ = construire(prise.terrain, prise.valeur, prise.graine)
        self.donnees = mujoco.MjData(self.modele)
        self.rendu = mujoco.Renderer(self.modele, hauteur, largeur)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = 0
        self.options.geomgroup[[0, 2]] = 1
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation = azimut, elevation
        self.camera.distance = distance
        self.suivi = np.stack([lisser(prise.qpos[:, 0], .8), lisser(prise.qpos[:, 1], 1.5),
                               lisser(prise.hauteur, 1.5) + vise], 1)
        self.torse = self.modele.body("torso").id

    def image(self, k):
        k = min(k, len(self.prise.qpos) - 1)
        self.donnees.qpos[:] = self.prise.qpos[k]
        mujoco.mj_forward(self.modele, self.donnees)
        self.camera.lookat[:] = self.suivi[k]
        self.rendu.update_scene(self.donnees, self.camera, self.options)
        self._fleche(k)
        return self.rendu.render()

    def _fleche(self, k):
        """Montre la poussée : une flèche qui vient frapper le torse."""
        recentes = self.prise.forces[max(0, k - 12):k + 1]
        actives = np.flatnonzero(np.abs(recentes).sum(1))
        if not len(actives):
            return
        f = recentes[actives[-1]]
        bout = self.donnees.xpos[self.torse].copy()
        sens = f / np.linalg.norm(f)
        bout -= sens * .16
        scene = self.rendu.scene
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.array([1, .25, .05, 1], np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, .035,
                             bout - sens * (.25 + np.linalg.norm(f) / 600), bout)
        g.emission = .5
        scene.ngeom += 1


def _pastille(dessin, xy, texte, taille, fond, encre=BLANC):
    x, y = xy
    p = police(taille)
    w = dessin.textlength(texte, font=p)
    m = taille * .55
    dessin.rounded_rectangle([x, y, x + w + 2 * m, y + taille * 1.75], taille * .5, fill=fond)
    dessin.text((x + m, y + taille * .86), texte, font=p, fill=encre, anchor="lm")
    return x + w + 2 * m


def metres(d):
    return f"{max(d, 0):.1f}".replace(".", ",") + " m"


def incruster(image, prise, k, titre, sous_titre="", echelle=1.0):
    """Titre en haut à gauche, distance et chrono en bas."""
    k = min(k, len(prise.qpos) - 1)
    im = Image.fromarray(image)
    d = ImageDraw.Draw(im)
    e = lambda v: round(v * echelle)
    L, H = im.size
    tombe = prise.chute is not None and k >= prise.chute
    d.text((e(40), e(34)), titre, font=police(e(38)), fill=ENCRE)
    if sous_titre:
        d.text((e(41), e(84)), sous_titre, font=police(e(22), False), fill=GRIS)
    base = H - e(40)
    d.text((e(40), base), metres(prise.distance[k]), font=police(e(76)), fill=ENCRE, anchor="ls")
    d.text((e(42), base - e(76)), "distance", font=police(e(20), False), fill=GRIS, anchor="ls")
    instant = (prise.chute if tombe else k) / IPS
    d.text((L - e(40), base), f"{instant:.1f} s".replace(".", ","), font=police(e(44)),
           fill=ENCRE, anchor="rs")
    if tombe:
        _pastille(d, (e(40), base - e(150)), "TOMBÉ", e(20), ORANGE)
    return np.asarray(im)


# -------------------------------------------------------------------- monter

@dataclass
class Plan:
    """Un plan du film : une ou plusieurs prises affichées côte à côte."""
    prises: list
    titres: list
    sous_titres: list
    images: int
    camera: dict = field(default_factory=dict)
    entete: str = ""


def _dessiner_plan(plan, k, studios, taille):
    L, H = taille
    n = len(plan.prises)
    if n == 1:
        return incruster(studios[0].image(k), plan.prises[0], k, plan.titres[0],
                         plan.sous_titres[0], H / 720)
    morceaux = []
    for s, p, t, st in zip(studios, plan.prises, plan.titres, plan.sous_titres):
        im = incruster(s.image(k), p, k, t, st, H / 720)
        morceaux.append(im)
    image = np.hstack(morceaux)
    for i in range(1, n):
        x = round(i * L / n)
        image[:, x - 1:x + 1] = 255
    return image


def _tourner_morceau(args):
    plan, debut, fin, pas, taille, chemin, ips = args
    L, H = taille
    n = len(plan.prises)
    studios = [Studio(p, L // n, H, **plan.camera) for p in plan.prises]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{L}x{H}", "-r", str(ips), "-i", "-", "-c:v", "libx264", "-preset", "medium",
           "-crf", "19", "-pix_fmt", "yuv420p", "-threads", "1", str(chemin)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for k in range(debut, fin, pas):
            ff.stdin.write(_dessiner_plan(plan, k, studios, taille).tobytes())
        ff.stdin.close()
    return chemin


def tourner(plans, sortie, taille=(1280, 720), processus=4, pas=1):
    """Dessine tous les plans et les assemble en une vidéo H.264."""
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    ips = IPS // pas
    with tempfile.TemporaryDirectory() as tmp:
        taches = []
        for i, plan in enumerate(plans):
            bloc = 80 * pas
            for debut in range(0, plan.images, bloc):
                taches.append((plan, debut, min(debut + bloc, plan.images), pas, taille,
                               Path(tmp) / f"{i:03d}_{debut:06d}.mp4", ips))
        with ProcessPoolExecutor(processus, mp_context=get_context("spawn")) as pool:
            morceaux = list(pool.map(_tourner_morceau, taches))
        liste = Path(tmp) / "liste.txt"
        liste.write_text("".join(f"file '{m}'\n" for m in morceaux))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(liste), "-c", "copy", "-movflags", "+faststart", str(sortie)],
                       check=True)
    return sortie


def en_gif(video, sortie, largeur=1200, ips=20, couleurs=128):
    filtre = (f"fps={ips},scale={largeur}:-1:flags=lanczos,split[a][b];"
              f"[a]palettegen=max_colors={couleurs}:stats_mode=diff[p];"
              f"[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-filter_complex",
                    filtre, "-loop", "0", str(sortie)], check=True)
