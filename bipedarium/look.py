"""L'allure du robot, et les terrains sur lesquels il marche.

Les coques sont purement visuelles : masse nulle, aucun contact. Le robot
habillé et le robot nu de robot.xml se comportent exactement pareil.
Côté droit orange, côté gauche bleu : on lit la foulée d'un coup d'œil.
"""

import mujoco
import numpy as np

from .physique import ROBOT_XML

T = mujoco.mjtGeom
COQUE, SOMBRE, DROITE, GAUCHE, VISIERE, LUMIERE = (
    "coque", "sombre", "droite", "gauche", "visiere", "lumiere")

MATIERES = {
    #          couleur                 spéculaire brillance émission
    COQUE:   ((0.93, 0.92, 0.89, 1), 0.45, 0.55, 0.0),
    SOMBRE:  ((0.13, 0.14, 0.17, 1), 0.35, 0.40, 0.0),
    DROITE:  ((1.00, 0.40, 0.08, 1), 0.40, 0.50, 0.25),
    GAUCHE:  ((0.10, 0.42, 0.95, 1), 0.40, 0.50, 0.25),
    VISIERE: ((0.03, 0.04, 0.06, 1), 1.00, 0.95, 0.0),
    LUMIERE: ((1.00, 0.86, 0.55, 1), 0.20, 0.20, 1.0),
}


def _quat_z_vers(axe):
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, np.asarray(axe, float) / np.linalg.norm(axe))
    return q


class _Tailleur:
    """Coud des pièces sur les membres du robot."""

    def __init__(self, spec):
        self.spec = spec
        self.formes = {}

    def _corps(self, nom):
        return self.spec.body(nom)

    def _ajouter(self, corps, matiere, **k):
        self._corps(corps).add_geom(
            material=matiere, contype=0, conaffinity=0, density=0, mass=0, group=2, **k)

    def galet(self, corps, matiere, pos, taille, axe=None, rondeur=0.45):
        """Boîte aux bords très arrondis (superellipsoïde)."""
        cle = (tuple(np.round(taille, 4)), rondeur)
        if cle not in self.formes:
            nom = f"galet{len(self.formes)}"
            m = self.spec.add_mesh(name=nom, scale=list(taille))
            m.make_supersphere(48, rondeur, rondeur)
            # simple habillage : pas besoin de volume physique
            m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            self.formes[cle] = nom
        self._ajouter(corps, matiere, type=T.mjGEOM_MESH, meshname=self.formes[cle], pos=pos,
                      quat=[1, 0, 0, 0] if axe is None else _quat_z_vers(axe))

    def tube(self, corps, matiere, a, b, rayon):
        self._ajouter(corps, matiere, type=T.mjGEOM_CAPSULE, fromto=[*a, *b], size=[rayon, 0, 0])

    def disque(self, corps, matiere, a, b, rayon):
        self._ajouter(corps, matiere, type=T.mjGEOM_CYLINDER, fromto=[*a, *b], size=[rayon, 0, 0])

    def boule(self, corps, matiere, pos, rayon):
        self._ajouter(corps, matiere, type=T.mjGEOM_SPHERE, pos=pos, size=[rayon, 0, 0])


def _habiller(spec):
    for nom, (rgba, spec_, brill, emis) in MATIERES.items():
        spec.add_material(name=nom, rgba=rgba, specular=spec_, shininess=brill, emission=emis)
    t = _Tailleur(spec)

    # Tronc
    t.galet("torso", COQUE, [0, 0, .005], [.098, .150, .108])
    t.galet("torso", SOMBRE, [-.085, 0, .01], [.045, .095, .080], rondeur=.35)
    t.disque("torso", SOMBRE, [.088, 0, .02], [.101, 0, .02], .034)
    t.disque("torso", LUMIERE, [.095, 0, .02], [.104, 0, .02], .022)
    t.disque("torso", SOMBRE, [0, 0, .09], [0, 0, .135], .036)
    for z, r in ((-.105, .074), (-.140, .070), (-.175, .072)):
        t.disque("torso", SOMBRE, [-.01, 0, z - .012], [-.01, 0, z + .012], r)
    t.tube("torso", SOMBRE, [-.01, 0, -.08], [-.01, 0, -.20], .058)

    # Tête : visière sombre, deux yeux allumés
    t.galet("head", COQUE, [-.004, 0, .005], [.092, .082, .090], rondeur=.6)
    t.galet("head", VISIERE, [.050, 0, .008], [.050, .068, .042], rondeur=.5)
    for y in (-.030, .030):
        t.galet("head", LUMIERE, [.0935, y, .012], [.008, .010, .016], rondeur=.8)
    for cote, m in ((-1, DROITE), (1, GAUCHE)):
        t.disque("head", SOMBRE, [0, cote * .070, .005], [0, cote * .092, .005], .030)
        t.disque("head", m, [0, cote * .088, .005], [0, cote * .096, .005], .018)

    # Bassin
    t.galet("waist_lower", SOMBRE, [0, 0, 0], [.074, .100, .062], rondeur=.7)
    t.tube("waist_lower", SOMBRE, [0, 0, 0], [-.005, 0, -.13], .062)
    t.galet("pelvis", COQUE, [-.012, 0, .005], [.092, .112, .078], rondeur=.55)

    for cote, nom, m in ((-1, "right", DROITE), (1, "left", GAUCHE)):
        cuisse, tibia, pied = f"thigh_{nom}", f"shin_{nom}", f"foot_{nom}"
        # Cuisse
        t.disque(cuisse, SOMBRE, [0, -.045, 0], [0, .045, 0], .056)
        t.disque(cuisse, m, [0, cote * .043, 0], [0, cote * .056, 0], .034)
        t.tube(cuisse, SOMBRE, [0, 0, -.03], [0, -cote * .01, -.37], .038)
        t.galet(cuisse, COQUE, [.004, -cote * .005, -.185], [.066, .058, .135])
        # Genou et tibia
        t.disque(tibia, SOMBRE, [0, -.044, .02], [0, .044, .02], .046)
        t.disque(tibia, m, [0, cote * .042, .02], [0, cote * .053, .02], .029)
        t.tube(tibia, SOMBRE, [0, 0, 0], [0, 0, -.36], .029)
        t.galet(tibia, COQUE, [.004, 0, -.165], [.052, .046, .130])
        t.galet(tibia, m, [.050, 0, -.120], [.010, .014, .060], rondeur=.6)
        # Pied
        t.boule(tibia, SOMBRE, [0, 0, -.350], .036)
        t.galet(pied, COQUE, [.030, 0, .014], [.118, .050, .030], rondeur=.5)
        t.galet(pied, SOMBRE, [.035, 0, -.014], [.131, .056, .013], rondeur=.35)
        t.galet(pied, m, [.128, 0, .006], [.030, .043, .018], rondeur=.6)
        # Bras
        haut, bas, main = f"upper_arm_{nom}", f"lower_arm_{nom}", f"hand_{nom}"
        d1 = np.array([1, cote, -1.0])
        d2 = np.array([1, -cote, 1.0])
        t.boule(haut, SOMBRE, [0, 0, 0], .050)
        t.galet(haut, COQUE, [0, cote * .012, .006], [.056, .050, .054], rondeur=.8)
        t.tube(haut, SOMBRE, [0, 0, 0], .175 * d1, .028)
        t.galet(haut, COQUE, .095 * d1, [.041, .041, .090], axe=d1, rondeur=.55)
        t.boule(bas, SOMBRE, [0, 0, 0], .036)
        t.tube(bas, SOMBRE, [0, 0, 0], .165 * d2, .022)
        t.galet(bas, COQUE, .085 * d2, [.035, .035, .082], axe=d2, rondeur=.55)
        t.disque(bas, m, .128 * d2, .140 * d2, .032)
        t.galet(main, SOMBRE, [0, 0, 0], [.028, .036, .044], axe=d2, rondeur=.7)


def _decor(spec, terrain):
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2560, 1440
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.fogstart, spec.visual.map.fogend = 9, 26
    spec.visual.map.shadowclip = 3.5
    spec.visual.map.zfar = 60
    spec.visual.rgba.fog = spec.visual.rgba.haze = [.78, .80, .82, 1]
    spec.visual.headlight.ambient = [.38, .38, .40]
    spec.visual.headlight.diffuse = [.22, .22, .22]
    spec.visual.headlight.specular = [.05, .05, .05]
    spec.stat.extent, spec.stat.center = 2.0, [0, 0, .7]
    spec.add_texture(name="ciel", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.58, .66, .74], rgb2=[.80, .81, .82], width=512, height=3072)
    spec.add_texture(name="sol", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[.92, .92, .91],
                     rgb1=[.70, .71, .72], rgb2=[.74, .75, .76], width=1024, height=1024)
    m = spec.add_material(name="sol", texrepeat=[.5, .5], texuniform=True, reflectance=.06,
                          specular=.1, shininess=.1)
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "sol"
    spec.geom("floor").material = "sol"
    torse = spec.body("torso")
    torse.add_light(name="soleil", mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                    pos=[1.5, -2.5, 4], dir=[-.35, .55, -1], diffuse=[.62, .60, .56],
                    specular=[.35, .35, .35], castshadow=True)
    if terrain in (None, "plat"):
        # une ligne au sol tous les 5 m : on voit la distance défiler
        for x in range(0, 205, 5):
            spec.worldbody.add_geom(
                type=T.mjGEOM_BOX, pos=[x, 0, .0005], size=[.03, 3, .001], contype=0,
                conaffinity=0, group=2, rgba=[1, .40, .08, 1] if x == 0 else [.25, .27, .30, 1])


def sol_plat(x, y):
    return np.zeros_like(np.asarray(x, float))


def _poser_terrain(spec, terrain, valeur, graine):
    """Remplace le sol plat. Rend la fonction hauteur(x, y)."""
    sol = spec.geom("floor")
    if terrain in (None, "plat"):
        return sol_plat
    if terrain == "pente":                      # valeur en degrés, + = montée
        a = np.radians(valeur)
        debut = 1.5                             # le robot démarre à plat
        sol.type = T.mjGEOM_HFIELD
        pas, long_x, demi_y = .05, 60.0, 3.0
        x = np.arange(-3, long_x - 3 + pas / 2, pas)
        h = np.tan(a) * np.maximum(x - debut, 0)
        grille = np.repeat(h[None], 4, 0)
        y = np.linspace(-demi_y, demi_y, 4)
    elif terrain == "bosses":                   # valeur : dénivelé max en mètres
        sol.type = T.mjGEOM_HFIELD
        pas, long_x, demi_y = .10, 60.0, 5.0
        x = np.arange(-3, long_x - 3 + pas / 2, pas)
        y = np.arange(-demi_y, demi_y + pas / 2, pas)
        rng = np.random.default_rng(graine)
        brut = rng.uniform(0, 1, (len(y) // 3 + 2, len(x) // 3 + 2))
        iy, ix = np.arange(len(y)) / 3, np.arange(len(x)) / 3
        y0, x0 = iy.astype(int), ix.astype(int)
        fy, fx = (iy - y0)[:, None], (ix - x0)[None]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        grille = ((1 - fy) * ((1 - fx) * brut[y0][:, x0] + fx * brut[y0][:, x0 + 1])
                  + fy * ((1 - fx) * brut[y0 + 1][:, x0] + fx * brut[y0 + 1][:, x0 + 1]))
        grille *= valeur * np.clip((x - .8) / 1.5, 0, 1)
    else:
        raise ValueError(f"terrain inconnu : {terrain}")

    bas, haut = grille.min(), max(grille.max(), grille.min() + 1e-3)
    ny, nx = grille.shape
    spec.add_hfield(name="terrain", nrow=ny, ncol=nx,
                    size=[(x[-1] - x[0]) / 2, (y[-1] - y[0]) / 2, haut - bas, .5],
                    userdata=((grille - bas) / (haut - bas)).ravel())
    sol.hfieldname = "terrain"
    sol.pos = [(x[0] + x[-1]) / 2, 0, bas]

    def hauteur(px, py):
        px, py = np.asarray(px, float), np.asarray(py, float)
        cx = np.clip((px - x[0]) / (x[1] - x[0]), 0, nx - 1.001)
        cy = np.clip((py - y[0]) / (y[1] - y[0]), 0, ny - 1.001)
        i, j = cy.astype(int), cx.astype(int)
        u, w = cx - j, cy - i
        return ((1 - w) * ((1 - u) * grille[i, j] + u * grille[i, j + 1])
                + w * ((1 - u) * grille[i + 1, j] + u * grille[i + 1, j + 1]))

    return hauteur


def construire(terrain=None, valeur=0.0, graine=0, habille=True):
    """Compile un modèle. Rend (modele, fonction hauteur du sol)."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    hauteur = _poser_terrain(spec, terrain, valeur, graine)
    if habille:
        for g in spec.geoms:
            if g.name != "floor":
                g.group = 4                     # le squelette physique, invisible
        _habiller(spec)
        _decor(spec, terrain)
    return spec.compile(), hauteur
