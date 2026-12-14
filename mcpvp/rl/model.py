"""Actor-critic for the duel task. All weights are randomly initialised."""
import torch
import torch.nn as nn

from mcpvp.rl.env import ACTION_DIMS, OBS_DIM


def mlp(i, hidden, o, out_gain):
    layers, d = [], i
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, 2 ** 0.5)
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.LayerNorm(h), nn.SiLU()]
        d = h
    last = nn.Linear(d, o)
    nn.init.orthogonal_(last.weight, out_gain)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class Policy(nn.Module):
    def __init__(self, hidden=(512, 512, 512)):
        super().__init__()
        self.hidden = tuple(hidden)
        self.actor = mlp(OBS_DIM, hidden, sum(ACTION_DIMS), 0.01)
        self.critic = mlp(OBS_DIM, hidden, 1, 1.0)

    def dists(self, obs):
        logits = self.actor(obs).float()
        return [torch.distributions.Categorical(logits=l) for l in logits.split(ACTION_DIMS, -1)]

    def value(self, obs):
        return self.critic(obs).float().squeeze(-1)

    @torch.no_grad()
    def act(self, obs, greedy=False):
        ds = self.dists(obs)
        a = torch.stack([d.probs.argmax(-1) if greedy else d.sample() for d in ds], -1)
        logp = sum(d.log_prob(a[..., i]) for i, d in enumerate(ds))
        return a, logp

    def evaluate(self, obs, act):
        ds = self.dists(obs)
        logp = sum(d.log_prob(act[..., i]) for i, d in enumerate(ds))
        ent = sum(d.entropy() for d in ds)
        return logp, ent, self.value(obs)
