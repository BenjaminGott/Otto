# Bipedarium

**Un robot humanoïde qui a appris à marcher tout seul, en tombant.**

![Quatre moments de l'apprentissage, côte à côte](medias/etapes.gif)

Personne ne lui a montré comment faire. Il a essayé, il est tombé, il a recommencé,
pendant 877 heures d'essais cumulées.

| **74 m** | **255 sur 256** | **1,2 m/s** | **0** |
|:---:|:---:|:---:|:---:|
| parcourus en une minute | essais d'une minute sans chute | en vitesse de marche | mouvement programmé |

### ▶ [Voir toute l'évolution en vidéo (1 min 50)](medias/evolution.mp4)

## Il a d'abord marché comme un robot

![La première marche, jambes raides, à côté de la nouvelle, genoux souples](medias/avant_apres.gif)

Sa première marche tenait debout, mais il ne pliait jamais les genoux. On l'a remis à
l'entraînement, avec des règles qui récompensent la souplesse.

| | Avant | Après |
|---|---|---|
| Genou de la jambe qui avance | bloqué, tendu | plié jusqu'à 71° |
| Longueur d'un pas | 37 cm | 47 cm |
| Cadence | 3,6 pas par seconde | 2,6 pas par seconde |
| Balancement du torse | 2,4 rad/s | 0,6 rad/s |
| À-coups des moteurs | 1,14 | 0,71 |
| Chutes en une minute | 8 sur 256 essais | 1 sur 256 essais |
| Coût de transport (énergie dépensée ÷ poids × distance) | 0,72 | 0,95, il consomme un tiers de plus |

## On le pousse, il continue

![Poussé dans le dos, poussé de côté, en montée, sur un sol bosselé](medias/epreuves.gif)

Il n'avait jamais vu une pente ni une bosse avant ces tests.

| Épreuve | Il tient | Il tombe |
|---|---|---|
| Poussé dans le dos, 0,2 s | 200 N, à tous les coups | 250 N, dans 92 % des essais |
| Poussé de côté, 0,2 s | 150 N, à tous les coups | 300 N, dans 97 % des essais |
| En montée | 12°, dans 98 % des essais | pas testé au-delà |
| En descente | 9°, à tous les coups | 12°, dans 62 % des essais |
| Sol bosselé | 12 cm, à tous les coups | pas testé au-delà |

## Il a triché, souvent

![Le crabe, le patineur et le plongeon](medias/triches.gif)

Il ne cherche pas à marcher, il cherche des points. Avancer en crabe, glisser en
faisant vibrer ses chevilles, se jeter en avant : tout est bon tant que ça rapporte.
À chaque triche, il a fallu ajouter une règle.

## Ses progrès

![Distance, temps debout et récompense au fil de l'entraînement](medias/progres.png)

Il tient debout au bout de 60 heures d'essais, piétine vers 120, puis allonge le pas.
Vers 340 heures, il fonce : 40 m en 20 secondes. On lui apprend alors à ralentir et à
garder un pied au sol, d'où la distance qui redescend. Après 487 heures, il apprend à
plier les genoux, à se redresser et à adoucir ses gestes. La récompense est notée partout
avec les règles de la phase 6, pour que la courbe reste comparable.

## Ce qu'il ne sait pas faire

- **Se relever.** Un essai s'arrête à la chute, il n'a jamais pu apprendre.
- **Faire de grands pas.** Les siens font 47 cm, environ les deux tiers de ceux d'un adulte.
- **Partir à coup sûr.** Ses rares chutes sur sol plat arrivent au départ, surtout les
  pieds joints. Une fois lancé, il ne tombe plus.
- **Poser les deux pieds.** Un humain a les deux pieds au sol un cinquième du temps. Lui,
  presque jamais.
- **Marcher avec trois règles simples.** « Avancer, rester debout, économiser
  l'énergie » ne suffisait pas : les règles contre la triche, puis celles pour la
  souplesse, ont orienté sa démarche. L'une d'elles récompense une jambe qui se plie pour
  passer. Aucune ne lui montre quand ni comment faire un pas.

## Un peu de technique

- **Corps :** l'humanoïde standard de MuJoCo, 41 kg et 21 moteurs, avec un habillage
  purement visuel.
- **Cerveau :** un réseau de 2 couches de 128 neurones. Il sent ses articulations, son
  équilibre et ses pieds, et choisit la force de chaque moteur 40 fois par seconde.
- **Apprentissage :** PPO, 1 024 robots en parallèle, 126 millions de décisions, environ
  2 h 30 de calcul sur 4 cœurs, sans carte graphique.
- **Règles :** douze phases, de « tenir debout » à « résister aux poussées », toutes dans
  [`config/marche.yaml`](config/marche.yaml). Le résultat vient d'un seul entraînement,
  fait en plusieurs morceaux et pas encore rejoué d'une traite. La phase 7 y est
  simplifiée : il a fallu trois réglages avant que les genoux plient.

```bash
pip install -r requirements.txt                    # Python 3.13, ffmpeg et libegl1

python -m bipedarium.film                          # refaire la vidéo et les GIF
python -m bipedarium.epreuves modeles/marche.zip   # le bousculer
python -m bipedarium.entrainer                     # tout réapprendre depuis zéro
```

<details>
<summary>Toutes les mesures des épreuves</summary>

![Part des essais restés debout selon la poussée, la pente et les bosses](medias/epreuves.png)

64 essais par point, 256 pour la marche d'une minute. Chiffres bruts dans [`resultats/`](resultats).

</details>

Le corps du robot dérive du modèle humanoïde de MuJoCo (Google DeepMind, licence Apache 2.0).
