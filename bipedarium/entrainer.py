"""Entraînement PPO.

    python -m bipedarium.entrainer --config config/marche.yaml --sortie runs/marche

Relancer la même commande reprend là où l'entraînement s'était arrêté.
"""

import argparse
import copy
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

from . import physique
from .cerveau import CerveauSymetrique
from .envs import RobotsParalleles
from .evaluer import evaluer


class TauxAdaptatif(BaseCallback):
    """Accélère ou freine l'apprentissage selon l'ampleur du dernier changement."""

    def __init__(self, kl_cible):
        super().__init__()
        self.kl_cible = kl_cible

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        kl = self.model.logger.name_to_value.get("train/approx_kl")
        if not kl:
            return
        lr = self.model.learning_rate
        if kl > 2 * self.kl_cible:
            lr = max(lr / 1.5, 1e-5)
        elif kl < 0.5 * self.kl_cible:
            lr = min(lr * 1.5, 2e-3)
        self.model.learning_rate = lr
        self.model.lr_schedule = lambda _, lr=lr: lr


def reglages(cfg, phase):
    """La configuration en vigueur une fois les `phase` premières phases passées."""
    cfg = copy.deepcopy(cfg)
    for p in cfg["phases"][:phase]:
        for section, valeurs in p["change"].items():
            cfg[section].update(valeurs)
    return cfg


class Phases(BaseCallback):
    """Change les règles du jeu en cours de route, quand le robot est prêt.

    Une phase commence si la précédente a assez duré et si, à la dernière
    évaluation, assez de robots sont restés debout jusqu'au bout.
    """

    def __init__(self, cfg, env, sortie):
        super().__init__()
        self.cfg, self.env = cfg, env
        self.fichier = sortie / "phases.json"
        self.debuts = json.loads(self.fichier.read_text()) if self.fichier.exists() else []
        self.reussite = 0.0

    def _on_step(self):
        return True

    def _on_training_start(self):
        self._appliquer()

    def _on_rollout_start(self):
        if len(self.debuts) == len(self.cfg["phases"]):
            return
        pas = self.model.num_timesteps
        suivante = self.cfg["phases"][len(self.debuts)]
        if (pas - (self.debuts or [0])[-1] >= suivante["apres"]
                and self.reussite >= suivante["debout_min"]):
            self.debuts.append(pas)
            self.fichier.write_text(json.dumps(self.debuts))
            self._appliquer()
            genoux = suivante["change"].get("reseau", {}).get("bruit_genoux")
            if genoux:
                with torch.no_grad():
                    self.model.policy.log_std[physique.MOTEURS_GENOUX] = float(np.log(genoux))
            lr = suivante["change"].get("ppo", {}).get("taux_apprentissage")
            if lr:
                self.model.learning_rate = lr
                self.model.lr_schedule = lambda _: lr
            print(f"--- phase {len(self.debuts)} : {suivante['change']}", flush=True)

    def _appliquer(self):
        actuel = reglages(self.cfg, len(self.debuts))
        self.env.cfg, self.env.cfg_sim = actuel, actuel["simulation"]
        self.model.ent_coef = actuel["ppo"]["entropie"]
        r = actuel["reseau"]
        self.bruit = [float(np.log(max(r[k], 1e-6))) for k in ("bruit_min", "bruit_max")]
        self._borner_bruit()

    def _on_rollout_end(self):
        self._borner_bruit()

    def _borner_bruit(self):
        with torch.no_grad():
            self.model.policy.log_std.clamp_(*self.bruit)


class Suivi(BaseCallback):
    """Évalue le robot régulièrement, note les chiffres, garde chaque étape."""

    def __init__(self, cfg, sortie, phases):
        super().__init__()
        self.cfg, self.sortie, self.phases = cfg, sortie, phases
        self.tous_les = cfg["suivi"]["evaluer_tous_les"]
        self.journal = sortie / "journal.csv"
        self.prochain = 0
        self.t0 = time.time()

    def _on_training_start(self):
        self.prochain = self.model.num_timesteps

    def _on_rollout_start(self):
        if self.model.num_timesteps >= self.prochain:
            self.mesurer()
            self.prochain = (self.model.num_timesteps // self.tous_les + 1) * self.tous_les

    def _on_step(self):
        return True

    def mesurer(self):
        pas = self.model.num_timesteps
        # toujours noté avec les règles finales, pour que la courbe soit comparable
        r = evaluer(self.model, reglages(self.cfg, len(self.cfg["phases"])), n=self.cfg["suivi"]["robots_evaluation"],
                    duree_s=self.cfg["suivi"]["duree_s"])
        ligne = {
            "pas": pas,
            "heures_vecues": round(pas * 0.005 * self.cfg["simulation"]["pas_par_action"] / 3600, 2),
            "distance": r["distance"].mean(), "distance_min": r["distance"].min(),
            "distance_max": r["distance"].max(),
            "temps_debout": r["temps"].mean(), "reussite": r["debout"].mean(),
            "recompense": r["recompense"].mean(),
            "cout_transport": np.median(r["cout_transport"]),
            "cadence": np.median(r["cadence"]),
            "bruit": float(self.model.policy.log_std.detach().exp().mean()),
        }
        self.phases.reussite = ligne["reussite"]
        neuf = not self.journal.exists()
        if not neuf and self.journal.read_text().splitlines()[-1].startswith(f"{pas},"):
            return                          # reprise : cette étape est déjà notée
        with self.journal.open("a", newline="") as f:
            w = csv.DictWriter(f, ligne)
            if neuf:
                w.writeheader()
            w.writerow({k: round(float(v), 4) if k != "pas" else v for k, v in ligne.items()})
        self.model.save(self.sortie / "etapes" / f"{pas:010d}.zip")
        shutil.copy(self.sortie / "etapes" / f"{pas:010d}.zip", self.sortie / "dernier.zip")
        print(f"{pas / 1e6:6.1f} M pas | {time.time() - self.t0:6.0f} s | "
              f"distance {ligne['distance']:6.2f} m | debout {ligne['temps_debout']:5.1f} s "
              f"({ligne['reussite']:.0%}) | points {ligne['recompense']:6.1f} | "
              f"coût {ligne['cout_transport']:.2f} | {ligne['cadence']:.1f} pas/s | lr {self.model.learning_rate:.1e} | "
              f"bruit {ligne['bruit']:.2f}", flush=True)


def creer(cfg, env):
    p, r = cfg["ppo"], cfg["reseau"]
    return PPO(
        CerveauSymetrique, env,
        n_steps=p["pas_par_robot"], batch_size=p["minibatch"], n_epochs=p["epoques"],
        gamma=p["gamma"], gae_lambda=p["gae_lambda"], clip_range=p["clip"],
        ent_coef=p["entropie"], learning_rate=p["taux_apprentissage"], max_grad_norm=1.0,
        policy_kwargs=dict(
            symetrique=r["symetrique"], log_std_init=r["bruit_initial"],
            net_arch=dict(pi=r["couches"], vf=r["couches"]), activation_fn=torch.nn.ELU),
        seed=cfg["seed"], device="cpu")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--config", default="config/marche.yaml")
    a.add_argument("--sortie", default="runs/marche")
    a.add_argument("--depuis", help="partir d'un cerveau déjà entraîné")
    a.add_argument("--pas", type=float, help="nombre total de pas (remplace la config)")
    a.add_argument("--fils", type=int, default=4)
    a.add_argument("--regle", action="append", default=[], metavar="section.cle=valeur",
                   help="changer un réglage sans toucher au fichier")
    a = a.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    for r in a.regle:
        chemin, valeur = r.split("=", 1)
        *ou, cle = chemin.split(".")
        cible = cfg[ou[0]] if ou else cfg
        assert cle in cible, f"réglage inconnu : {chemin}"
        cible[cle] = yaml.safe_load(valeur)
    sortie = Path(a.sortie)
    (sortie / "etapes").mkdir(parents=True, exist_ok=True)
    (sortie / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    torch.set_num_threads(a.fils)
    set_random_seed(cfg["seed"])

    env = RobotsParalleles(cfg, cfg["ppo"]["robots"], seed=cfg["seed"], fils=a.fils,
                           bousculer=True)
    modele = creer(cfg, env)
    reprise = sortie / "dernier.zip"
    source = reprise if reprise.exists() else a.depuis
    if source:
        ancien = PPO.load(source, device="cpu")
        modele.policy.load_state_dict(ancien.policy.state_dict())
        modele.policy.optimizer.load_state_dict(ancien.policy.optimizer.state_dict())
        if source == reprise:
            modele.num_timesteps = ancien.num_timesteps
            modele.learning_rate = lr = ancien.learning_rate
            modele.lr_schedule = lambda _: lr
            env.rng = np.random.default_rng([cfg["seed"], ancien.num_timesteps])
        print(f"Départ depuis {source} ({modele.num_timesteps} pas)", flush=True)

    phases = Phases(cfg, env, sortie)
    suivi = Suivi(cfg, sortie, phases)
    total = int(a.pas or cfg["ppo"]["pas_total"])
    if modele.num_timesteps < total:
        modele.learn(total - modele.num_timesteps, reset_num_timesteps=False,
                     callback=[suivi, phases, TauxAdaptatif(cfg["ppo"]["kl_cible"])])
    suivi.mesurer()


if __name__ == "__main__":
    main()
