# Bipedarium

**Un robot humanoïde qui a appris à marcher tout seul, en tombant.**

![Quatre moments de l'apprentissage, côte à côte](medias/etapes.gif)

Personne ne lui a montré comment faire. Il a essayé, il est tombé, il a recommencé,
pendant 487 heures d'essais cumulées.

| **78 m** | **63 sur 64** | **1,3 m/s** | **0** |
|:---:|:---:|:---:|:---:|
| parcourus en une minute | essais d'une minute sans chute | en vitesse de marche | mouvement programmé |

### ▶ [Voir toute l'évolution en vidéo (1 min 40)](medias/evolution.mp4)

## On le pousse, il continue

![Poussé dans le dos, poussé de côté, en montée, sur un sol bosselé](medias/epreuves.gif)

Il n'avait jamais vu une pente ni une bosse avant ces tests.

| Épreuve | Il tient | Il tombe |
|---|---|---|
| Poussé dans le dos, 0,2 s | 150 N, à tous les coups | 250 N, à tous les coups |
| Poussé de côté, 0,2 s | 100 N, à tous les coups | 200 N, à tous les coups |
| En montée | 4°, dans 97 % des essais | 6°, dans 91 % des essais |
| En descente | 9°, dans 97 % des essais | 12°, à tous les coups |
| Sol bosselé | 8 cm, dans 95 % des essais | 12 cm, dans 89 % des essais |

## Il a triché, souvent

![Le crabe, le patineur et le plongeon](medias/triches.gif)

Il ne cherche pas à marcher, il cherche des points. Avancer en crabe, glisser en
faisant vibrer ses chevilles, se jeter en avant : tout est bon tant que ça rapporte.
À chaque triche, il a fallu ajouter une règle.

## Ses progrès

![Distance, temps debout et récompense au fil de l'entraînement](medias/progres.png)

Il tient debout au bout de 60 heures d'essais, piétine vers 120, puis allonge le pas.
Vers 340 heures, il fonce : 40 m en 20 secondes. On lui apprend alors à ralentir et à
garder un pied au sol, d'où la distance qui redescend.

## Ce qu'il ne sait pas faire

- **Se relever.** Un essai s'arrête à la chute, il n'a jamais pu apprendre.
- **Faire de grands pas.** Les siens font 37 cm, environ la moitié de ceux d'un adulte.
- **Partir à coup sûr.** Ses rares chutes sur sol plat arrivent dans les deux
  premières secondes. Une fois lancé, il ne tombe plus.
- **Marcher avec trois règles simples.** « Avancer, rester debout, économiser
  l'énergie » ne suffisait pas : les règles contre la triche ont orienté sa démarche.

## Un peu de technique

- **Corps :** l'humanoïde standard de MuJoCo, 41 kg et 21 moteurs, avec un habillage
  purement visuel.
- **Cerveau :** un réseau de 2 couches de 128 neurones. Il sent ses articulations, son
  équilibre et ses pieds, et choisit la force de chaque moteur 40 fois par seconde.
- **Apprentissage :** PPO, 1 024 robots en parallèle, 70 millions de décisions, environ
  1 h 20 de calcul sur 4 cœurs, sans carte graphique.
- **Règles :** six phases, de « tenir debout » à « marcher », toutes dans
  [`config/marche.yaml`](config/marche.yaml). Le résultat vient d'un seul entraînement,
  fait en plusieurs morceaux et pas encore rejoué d'une traite.

```bash
pip install -r requirements.txt                    # Python 3.13, ffmpeg et libegl1

python -m bipedarium.film                          # refaire la vidéo et les GIF
python -m bipedarium.epreuves modeles/marche.zip   # le bousculer
python -m bipedarium.entrainer                     # tout réapprendre depuis zéro
```

<details>
<summary>Toutes les mesures des épreuves</summary>

![Part des essais restés debout selon la poussée, la pente et les bosses](medias/epreuves.png)

64 essais par point. Chiffres bruts dans [`resultats/`](resultats).

</details>

Le corps du robot dérive du modèle humanoïde de MuJoCo (Google DeepMind, licence Apache 2.0).
