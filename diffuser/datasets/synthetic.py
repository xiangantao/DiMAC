"""Synthetic drop-in replacement for `ProcessSequenceDataset`.

The anonymous release contains no data, no configs and no checkpoints, so the
official entry point (`run_scripts/train_cc.py`) cannot build a dataset.  This
class produces batches with *exactly* the tensor contract of
`diffuser/datasets/sequence.py::VAESequenceDataset.__getitem__`:

    x                  [T, n_agents, obs + act]
    actions            [T, n_agents, act]
    observations       [T, n_agents, obs]
    next_observations  [T, n_agents, obs]
    next_actions       [T, n_agents, act]
    rewards            [T, n_agents]  (+1 broadcast by the model)
    dones              [T, n_agents]
    history_trajectory [H, n_agents, obs + act]
    cond               {'x': [...], 'masks': [...]}
    loss_masks / attention_masks
    returns / returns_label

It is a *plumbing* test fixture: it proves that the DiMAC training pipeline
(model construction, DPC losses, optimisation, checkpointing) executes.  It
says nothing about algorithm quality -- the numbers it produces are meaningless
beyond "the graph ran".

Selected by `dataset: synthetic.<name>` in the YAML; no source file is modified.
"""

import numpy as np
import torch

_DEFAULT_DIMS = {
    "synthetic-mpe": (3, 8, 4),
    "synthetic-smac": (5, 12, 6),
}


class SyntheticProcessDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        n_samples=512,
        n_agents=None,
        observation_dim=None,
        action_dim=None,
        horizon=1,
        history_horizon=4,
        discrete_action=False,
        use_action=True,
        seed=0,
        env=None,
        **kwargs,
    ):
        super().__init__()
        dims = _DEFAULT_DIMS.get(str(env), _DEFAULT_DIMS["synthetic-mpe"])
        self.n_agents = int(n_agents or dims[0])
        self.observation_dim = int(observation_dim or dims[1])
        self.action_dim = int(action_dim or dims[2])
        self.horizon = int(horizon)
        self.history_horizon = max(int(history_horizon), 1)
        self.discrete_action = bool(discrete_action)
        self.use_action = bool(use_action)
        self.n_samples = int(n_samples)

        # T covers history + current step; +1 for the "next" transition.
        self.T = self.history_horizon + self.horizon
        rng = np.random.RandomState(seed)

        # Smooth latent walk -> autocorrelated observations, so the BC/DPC
        # heads see something other than i.i.d. noise.
        obs = np.zeros((self.n_samples, self.T + 1, self.n_agents, self.observation_dim), dtype=np.float32)
        act = np.zeros((self.n_samples, self.T + 1, self.n_agents, self.action_dim), dtype=np.float32)
        o = rng.randn(self.n_samples, self.n_agents, self.observation_dim).astype(np.float32)
        a = rng.randn(self.n_samples, self.n_agents, self.action_dim).astype(np.float32)
        for t in range(self.T + 1):
            o = 0.9 * o + 0.1 * rng.randn(*o.shape).astype(np.float32)
            a = 0.9 * a + 0.1 * rng.randn(*a.shape).astype(np.float32)
            obs[:, t] = o
            act[:, t] = a

        self._obs = obs
        self._act = act
        self._rewards = rng.rand(self.n_samples, self.T + 1).astype(np.float32)

    # ------------------------------------------------------------------
    def __len__(self):
        return self.n_samples

    def _actions(self, idx, sl):
        a = self._act[idx][sl]
        if self.discrete_action:
            fresh = np.random.randint(0, self.action_dim, size=a.shape[:-1])
            a = np.eye(self.action_dim, dtype=np.float32)[fresh]
        return a

    def __getitem__(self, idx):
        T, H = self.T, self.history_horizon
        obs = self._obs[idx][:T]
        act = self._actions(idx, slice(0, T)) if self.use_action else np.zeros((T, self.n_agents, 0), dtype=np.float32)

        full = np.concatenate([act, obs], axis=-1) if self.use_action else obs
        history = full[:H]

        next_obs = self._obs[idx][1 : T + 1]
        next_act = self._actions(idx, slice(1, T + 1)) if self.use_action else np.zeros((T, self.n_agents, 0), dtype=np.float32)

        rewards = self._rewards[idx][:T][:, None]  # [T, 1] -> broadcast per agent below
        rewards = np.repeat(rewards, self.n_agents, axis=1)

        dones = np.zeros((T, self.n_agents), dtype=np.float32)
        dones[-1] = 1.0

        loss_masks = np.zeros((T, 1), dtype=np.float32)
        loss_masks[H:] = 1.0
        attention_masks = np.ones((T, 1), dtype=np.float32)

        batch = {
            "x": full,
            "actions": act,
            "observations": obs,
            "next_observations": next_obs,
            "next_actions": next_act,
            "rewards": rewards,
            "dones": dones,
            "history_trajectory": history,
            "cond": {"x": obs.copy(), "masks": np.ones((T, self.n_agents), dtype=bool)},
            "loss_masks": loss_masks,
            "attention_masks": attention_masks,
            "returns": np.array([float(self._rewards[idx].sum())], dtype=np.float32),
            "returns_label": np.array([1.0], dtype=np.float32),
        }
        return batch
