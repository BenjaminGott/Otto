"""Le réseau : deux petits MLP (décision et estimation), symétriques gauche-droite.

Le corps du robot est symétrique, donc le réseau l'est aussi : il regarde chaque
situation telle quelle et dans un miroir, puis combine les deux réponses. Il n'a
pas à apprendre deux fois la même chose, une fois par jambe. Rien n'est dit sur
la manière de marcher.
"""

import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from . import physique


class CerveauSymetrique(ActorCriticPolicy):
    def __init__(self, *args, symetrique=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.symetrique = symetrique
        po, so, pa, sa = physique._symetries(physique.charger_modele())
        for nom, valeur in (("perm_obs", po), ("signe_obs", so), ("perm_act", pa), ("signe_act", sa)):
            self.register_buffer(nom, torch.as_tensor(np.asarray(valeur)), persistent=False)

    def _moyenne(self, obs):
        def brut(o):
            return self.action_net(self.mlp_extractor.forward_actor(o))
        if not self.symetrique:
            return brut(obs)
        miroir = brut(obs[:, self.perm_obs] * self.signe_obs)
        return 0.5 * (brut(obs) + miroir[:, self.perm_act] * self.signe_act)

    def _distribution(self, obs):
        log_std = self.log_std
        if self.symetrique:
            log_std = 0.5 * (log_std + log_std[self.perm_act])
        return self.action_dist.proba_distribution(self._moyenne(obs), log_std)

    def predict_values(self, obs):
        obs = obs.float()

        def brut(o):
            return self.value_net(self.mlp_extractor.forward_critic(o))
        if not self.symetrique:
            return brut(obs)
        return 0.5 * (brut(obs) + brut(obs[:, self.perm_obs] * self.signe_obs))

    def get_distribution(self, obs):
        return self._distribution(obs.float())

    def forward(self, obs, deterministic=False):
        dist = self.get_distribution(obs)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, self.predict_values(obs), dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        dist = self.get_distribution(obs)
        return self.predict_values(obs), dist.log_prob(actions), dist.entropy()
