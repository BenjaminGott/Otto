# Bipedarium

**Un robot humanoïde qui apprend à marcher tout seul, en tombant.**

![Quatre moments de l'apprentissage, côte à côte](medias/etapes.gif)

Au premier essai, il s'écroule en une demi-seconde. Personne ne lui montre
comment faire : aucun mouvement n'est programmé, aucun humain n'est imité. Il
essaie, il tombe, il recommence, et garde ce qui rapporte des points.

Au bout de 487 heures d'essais, vécues par 1 024 robots en parallèle, il fait
**78 mètres en une minute** et balance les bras. Ça, personne ne le lui a demandé.

▶ **[Voir toute l'évolution en vidéo](medias/evolution.mp4)**

## De la chute à la marche

| Heures d'essais | Ce qu'il fait | Distance en 20 s |
|---:|---|---:|
| 0 | Il s'écroule | 0 m |
| 21 | Il se jette en avant : tomber loin, c'est déjà avancer | 0,4 m |
| 63 | Il tient debout et n'ose plus bouger | 0 m |
| 146 | Il piétine, 17 pas par seconde | 10 m |
| 271 | Les pas s'allongent, les genoux plient | 21 m |
| 340 | Il va trop vite et dépense trop | 40 m |
| 487 | Il marche | 26 m |

![Distance, temps debout et récompense au fil de l'entraînement](medias/progres.png)

Moyennes sur 64 essais. La récompense est calculée avec les règles finales du
début à la fin, pour rester comparable. Elle plonge quand il piétine, parce que
ces règles font payer chaque pas bâclé. La distance baisse après 340 heures parce
qu'on lui demande alors de ralentir, puis de garder un pied au sol.

## Ses triches

Il ne cherche pas à marcher, il cherche des points. À chaque règle un peu vague,
il a trouvé la faille :

- **Le plongeon.** Avancer rapporte ? Il se jette en avant.
- **La statue.** Rester debout rapporte ? Il ne bouge plus.
- **Le crabe.** Buste tordu à fond, genoux bloqués, il avance de côté.
- **Le patineur.** Jambes écartées, il fait vibrer ses chevilles et glisse.
- **La chute volontaire.** Avec des pénalités trop lourdes, il préfère tomber tout
  de suite plutôt que perdre des points en restant debout.
- **Le trot.** Les deux pieds en l'air 29 % du temps.

Le crabe et le patineur sont dans la vidéo.

## On le bouscule

![Résultats des poussées, de la pente et du sol bosselé](medias/epreuves.png)

- **Poussé pendant 0,2 s**, il encaisse 150 N dans le dos ou de face et 100 N de
  côté sans jamais tomber. À 200 N de côté, il tombe à chaque fois.
- **En pente**, il descend jusqu'à 9 degrés et monte jusqu'à 4. À 6 degrés de montée, c'est
  presque toujours la chute.
- **Sur un sol bosselé**, il passe des creux et bosses de 8 cm dans 95 % des essais.
  À 12 cm, il n'y arrive presque plus.

Il n'a jamais vu ni pente ni bosse pendant l'entraînement. Les bousculades, si :
il en a reçu de plus en plus fortes.

## Ce qu'il a appris, ce qui n'a pas marché

**Ce qui marche.** Sur 64 essais d'une minute, 63 vont au bout. Il va droit (22 cm
d'écart en moyenne après 78 m), utilise ses deux jambes autant l'une que l'autre et
garde un pied au sol 98 % du temps.

**Ce qui ne marche pas, ou pas encore :**

- **Les trois règles de départ ne suffisaient pas.** « Avancer, rester debout, ne
  pas gaspiller » a donné le crabe et le patineur. Il a fallu ajouter des règles
  contre ces triches. Aucune ne décrit un geste, mais elles orientent le résultat :
  dire « garde un pied au sol », c'est déjà donner une définition de la marche.
- **Il ne sait pas se relever.** Un essai s'arrête à la chute, il n'a donc jamais eu
  l'occasion d'apprendre.
- **Le départ reste son point faible.** Sur 256 autres essais, 3 ratés, tous dans les deux
  premières secondes.
  Une fois lancé, il ne tombe plus.
- **Il fait de petits pas** : 37 cm, à 3,6 pas par seconde. Un adulte ferait deux fois
  moins de pas, deux fois plus longs. Il ne pose aussi presque jamais les deux
  pieds en même temps, contrairement à nous.
- **Il va un peu plus vite que demandé** : 1,3 m/s au lieu de 1,2.
- **Un seul entraînement complet.** Le résultat vient d'une seule graine aléatoire,
  avec plusieurs arrêts pour changer les règles en regardant ce qu'il faisait. La
  recette est entièrement écrite dans `config/marche.yaml`, mais elle n'a pas encore
  été rejouée d'une traite depuis zéro.

## Essayer

Il faut Python 3.13 et ffmpeg. Aucune carte graphique n'est nécessaire.

```bash
pip install -r requirements.txt

python -m bipedarium.film                          # refaire le GIF et la vidéo
python -m bipedarium.epreuves modeles/marche.zip   # le bousculer
python -m bipedarium.entrainer                     # tout réapprendre (environ 1 h 20 sur 4 cœurs)
python -m pytest                                   # vérifier que tout tient
```

Un entraînement interrompu reprend où il en était avec la même commande. Pour les
images, MuJoCo utilise EGL (`libegl1` sous Debian et Ubuntu).

## Sous le capot

**Le corps.** L'humanoïde standard de MuJoCo : 41 kg, 21 moteurs. Ses masses, ses
articulations et ses moteurs sont d'origine. Les coques, la visière et les couleurs
(orange à droite, bleu à gauche) n'ont ni masse ni contact, et un test le vérifie.

**Le cerveau.** Un réseau de 2 couches de 128 neurones. Quarante fois par seconde, il
reçoit les angles et vitesses des articulations, l'orientation et la vitesse du
torse et le contact des pieds, puis choisit la force de chaque moteur.

- *Symétrie.* Il regarde chaque situation telle quelle et dans un miroir. Ce qu'il
  apprend pour une jambe vaut pour l'autre.
- *Pied de départ.* Parfaitement symétrique, il hésitait entre ses deux jambes et
  tombait. Un signal tiré au sort, visible la première seconde, tranche pour lui.

**L'apprentissage.** PPO (Stable-Baselines3), 1 024 robots en parallèle, 70 millions
de décisions. Les règles changent en route, quand assez de robots tiennent debout :

| Phase | Ce qui change |
|---|---|
| 1. Tenir debout | L'équilibre rapporte presque tout |
| 2. Avancer | La vitesse devient le gain principal |
| 3. Encaisser | Petites bousculades, l'énergie commence à compter |
| 4. Allonger le pas | Viser 2 m/s, payer chaque pied reposé trop vite |
| 5. Ralentir | Viser 1,4 m/s, énergie bien plus chère |
| 6. Marcher | Viser 1,2 m/s, garder un pied au sol |

**Le code**

| Fichier | Rôle |
|---|---|
| `config/marche.yaml` | Tous les réglages : simulation, récompense, phases, PPO |
| `bipedarium/physique.py` | Ce qu'il perçoit, ce qui rapporte, quand il est tombé |
| `bipedarium/envs.py` | Un robot (Gymnasium) ou des centaines à la fois |
| `bipedarium/cerveau.py` | Le réseau symétrique |
| `bipedarium/entrainer.py` | PPO, phases, sauvegardes |
| `bipedarium/epreuves.py` | Poussées, pentes, bosses |
| `bipedarium/look.py`, `rendu.py`, `film.py` | L'habillage, la caméra, le montage |
| `modeles/` | Le robot final, ses étapes et ses triches |
| `resultats/` | Les mesures derrière les graphiques |

`bipedarium/robot.xml` dérive du modèle humanoïde de MuJoCo (Google DeepMind,
licence Apache 2.0).
