"""Actor-critic shared by the duel and bridging tasks. All weights are randomly initialised."""
import torch
import torch.nn as nn

from mcpvp.rl.env import ACTION_DIMS, OBS_DIM


# Named model sizes, so checkpoints of different capacity can be told apart and compared.
SIZES = {"small": (256, 256), "medium": (512, 512, 512), "large": (1024, 1024, 1024, 1024), "xl": (2048, 2048, 2048, 2048), "xxl": (3072, 3072, 3072, 3072)}


def layers(hidden):
    """Hidden layer widths from a size name or an explicit list."""
    return SIZES[hidden] if isinstance(hidden, str) else tuple(hidden)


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


def fit_obs(state, obs_dim=OBS_DIM):
    """Widen a saved model's input layers to `obs_dim` with zero weights.

    Observations are only ever appended, so an older checkpoint behaves exactly as it did
    and can start using the new inputs when trained further. Returns (state, widened).
    """
    out, widened = dict(state), False
    for k in ("actor.0.weight", "critic.0.weight"):
        w = out[k]
        if w.shape[1] > obs_dim:
            raise ValueError("checkpoint expects more observations than this code provides")
        if w.shape[1] < obs_dim:
            out[k] = torch.cat([w, w.new_zeros(w.shape[0], obs_dim - w.shape[1])], 1)
            widened = True
    return out, widened


class Policy(nn.Module):
    def __init__(self, hidden=(512, 512, 512), obs_dim=OBS_DIM, action_dims=ACTION_DIMS):
        super().__init__()
        hidden = layers(hidden)
        self.hidden, self.action_dims = hidden, tuple(action_dims)
        self.actor = mlp(obs_dim, hidden, sum(action_dims), 0.01)
        self.critic = mlp(obs_dim, hidden, 1, 1.0)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def dists(self, obs):
        logits = self.actor(obs).float()
        return [torch.distributions.Categorical(logits=l) for l in logits.split(self.action_dims, -1)]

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
