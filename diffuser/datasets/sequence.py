import importlib
from typing import Callable, List, Optional

import numpy as np
import torch

from diffuser.datasets.buffer import ReplayBuffer
from diffuser.datasets.normalization import DatasetNormalizer
from diffuser.datasets.preprocessing import get_preprocess_fn
from diffuser.utils.mask_generator import MultiAgentMaskGenerator


class SequenceDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        env_type: str = "d4rl",
        env: str = "hopper-medium-replay",
        n_agents: int = 2,
        horizon: int = 64,
        normalizer: str = "LimitsNormalizer",
        preprocess_fns: List[Callable] = [],
        use_action: bool = True,
        discrete_action: bool = False,
        max_path_length: int = 1000,
        max_n_episodes: int = 10000,
        termination_penalty: float = 0,
        use_padding: bool = True,  # when path_length is smaller than max_path_length
        discount: float = 0.99,
        returns_scale: float = 400.0,
        include_returns: bool = False,
        include_env_ts: bool = False,
        history_horizon: int = 0,
        agent_share_parameters: bool = False,
        use_seed_dataset: bool = False,
        decentralized_execution: bool = False,
        use_inv_dyn: bool = True,
        use_zero_padding: bool = True,
        agent_condition_type: str = "single",
        pred_future_padding: bool = False,
        seed: Optional[int] = None,
        high_quality_percentile: float = 75.0,  # 高质量数据的百分比（top N%）
    ):
        if use_seed_dataset:
            assert (
                env_type == "mpe"
            ), f"Seed dataset only supported for MPE, not {env_type}"

        assert agent_condition_type in ["single", "all", "random"], agent_condition_type
        self.agent_condition_type = agent_condition_type

        env_mod_name = {
            "d4rl": "diffuser.datasets.d4rl",
            "mahalfcheetah": "diffuser.datasets.mahalfcheetah",
            "mamujoco": "diffuser.datasets.mamujoco",
            "mpe": "diffuser.datasets.mpe",
            "smac": "diffuser.datasets.smac_env",
            "smacv2": "diffuser.datasets.smacv2_env",
        }[env_type]
        env_mod = importlib.import_module(env_mod_name)

        self.preprocess_fn = get_preprocess_fn(preprocess_fns, env)
        self.env = env = env_mod.load_environment(env)
        self.global_feats = env.metadata["global_feats"]

        self.use_inv_dyn = use_inv_dyn
        self.returns_scale = returns_scale
        self.n_agents = n_agents
        self.horizon = horizon
        self.history_horizon = history_horizon
        self.max_path_length = max_path_length
        self.discount = discount
        self.discounts = self.discount ** np.arange(self.max_path_length)[:, None, None]
        self.use_padding = use_padding
        self.use_action = use_action
        self.discrete_action = discrete_action
        self.include_returns = include_returns
        self.include_env_ts = include_env_ts
        self.decentralized_execution = decentralized_execution
        self.use_zero_padding = use_zero_padding
        self.pred_future_padding = pred_future_padding
        self.high_quality_percentile = high_quality_percentile

        if env_type == "mpe":
            if use_seed_dataset:
                itr = env_mod.sequence_dataset(env, self.preprocess_fn, seed=seed)
            else:
                itr = env_mod.sequence_dataset(env, self.preprocess_fn)
        elif env_type == "smac" or env_type == "smacv2":
            itr = env_mod.sequence_dataset(env, self.preprocess_fn)
        else:
            itr = env_mod.sequence_dataset(env, self.preprocess_fn)

        fields = ReplayBuffer(
            n_agents,
            max_n_episodes,
            max_path_length,
            termination_penalty,
            global_feats=self.global_feats,
            use_zero_padding=self.use_zero_padding,
        )
        for _, episode in enumerate(itr):
            fields.add_path(episode)
        fields.finalize()
        
        # ========== 计算每个 episode 的总回报（必须在最开始） ==========
        episode_returns = []
        for ep_idx in range(fields.n_episodes):
            path_length = fields.path_lengths[ep_idx]
            ep_rewards = fields.rewards[ep_idx, :path_length].sum()
            episode_returns.append(ep_rewards)
        episode_returns = np.array(episode_returns)
        
        # 计算百分位阈值（用于 returns_label 和 normalizer）
        percentile_threshold = 100 - self.high_quality_percentile  # 转换为 np.percentile 的参数
        
        # ========== 添加二值化的 returns_label 用于条件生成 ==========
        if self.include_returns:
            # Top N% 标记为高质量（由 high_quality_percentile 参数控制）
            threshold = np.percentile(episode_returns, percentile_threshold)
            print(f"[Returns Label] Threshold for top {self.high_quality_percentile:.0f}%: {threshold:.2f}")
            
            # 创建二值化的 returns_label
            returns_label = np.zeros((fields.n_episodes, fields.max_path_length, self.n_agents, 1), dtype=np.float32)
            for ep_idx in range(fields.n_episodes):
                if episode_returns[ep_idx] >= threshold:
                    returns_label[ep_idx] = 100.0  # 高质量
                else:
                    returns_label[ep_idx] = 0.0    # 低质量
            
            # 添加新字段
            fields.returns_label = returns_label
            print(f"  High-quality episodes (label=100): {(episode_returns >= threshold).sum()} / {len(episode_returns)}")
            print(f"  Low-quality episodes (label=0): {(episode_returns < threshold).sum()} / {len(episode_returns)}")
        
        # ========== 数据过滤：注释掉，保留所有数据用于训练 ==========
        # filter_threshold = -60
        # keep_mask = episode_returns >= filter_threshold
        # fields.filter_episodes(keep_mask)
        # episode_returns = episode_returns[keep_mask]
        # ========== 过滤结束 ==========

        # 用高质量子集（top N%）拟合 normalizer（与 returns_label 一致）
        normalizer_threshold = np.percentile(episode_returns, percentile_threshold)  # Same as returns_label threshold
        high_quality_mask = episode_returns >= normalizer_threshold

        print(f"[Normalizer] Using top {self.high_quality_percentile:.0f}% episodes (return ≥ {normalizer_threshold:.2f})")
        print(f"  High-quality episodes: {high_quality_mask.sum()} / {len(episode_returns)}")

        # 创建高质量子集用于拟合 normalizer
        from copy import deepcopy
        normalizer_fields = deepcopy(fields)
        normalizer_fields.filter_episodes(high_quality_mask)

        self.normalizer = DatasetNormalizer(
            normalizer_fields,
            normalizer,
            path_lengths=normalizer_fields["path_lengths"],
            agent_share_parameters=agent_share_parameters,
            global_feats=self.global_feats,
        )

        self.observation_dim = fields.observations.shape[-1]
        if self.use_action:
            if self.discrete_action and "legal_actions" in fields.keys:
                # For discrete actions, use the number of possible actions (from legal_actions)
                # instead of the scalar action index dimension
                self.action_dim = fields.legal_actions.shape[-1]
                print(f"Discrete action space detected: action_dim = {self.action_dim}")
            else:
                # For continuous actions, use the actual action dimension
                self.action_dim = fields.actions.shape[-1]
        else:
            self.action_dim = 0
        self.fields = fields
        self.n_episodes = fields.n_episodes
        self.path_lengths = fields.path_lengths

        self.indices = self.make_indices(fields.path_lengths)
        self.mask_generator = MultiAgentMaskGenerator(
            action_dim=self.action_dim,
            observation_dim=self.observation_dim,
            history_horizon=self.history_horizon,
            action_visible=not use_inv_dyn,
        )

        if self.discrete_action:
            # smac has discrete actions, so we only need to normalize observations
            self.normalize(["observations"])
        else:
            self.normalize()

        self.pad_future()
        if self.history_horizon > 0:
            self.pad_history()

        print(fields)

    def pad_future(self, keys: List[str] = None):
        if keys is None:
            keys = ["normed_observations", "rewards", "terminals"]
            if "legal_actions" in self.fields.keys:
                keys.append("legal_actions")
            if self.use_action:
                if self.discrete_action:
                    keys.append("actions")
                else:
                    keys.append("normed_actions")

        for key in keys:
            shape = self.fields[key].shape
            if self.use_zero_padding:
                self.fields[key] = np.concatenate(
                    [
                        self.fields[key],
                        np.zeros(
                            (shape[0], self.horizon - 1, *shape[2:]),
                            dtype=self.fields[key].dtype,
                        ),
                    ],
                    axis=1,
                )
            else:
                self.fields[key] = np.concatenate(
                    [
                        self.fields[key],
                        np.repeat(
                            self.fields[key][:, -1:],
                            self.horizon - 1,
                            axis=1,
                        ),
                    ],
                    axis=1,
                )

    def pad_history(self, keys: List[str] = None):
        if keys is None:
            keys = ["normed_observations", "rewards", "terminals"]
            if "legal_actions" in self.fields.keys:
                keys.append("legal_actions")
            if self.use_action:
                if self.discrete_action:
                    keys.append("actions")
                else:
                    keys.append("normed_actions")

        for key in keys:
            shape = self.fields[key].shape
            if self.use_zero_padding:
                self.fields[key] = np.concatenate(
                    [
                        np.zeros(
                            (shape[0], self.history_horizon, *shape[2:]),
                            dtype=self.fields[key].dtype,
                        ),
                        self.fields[key],
                    ],
                    axis=1,
                )
            else:
                self.fields[key] = np.concatenate(
                    [
                        np.repeat(
                            self.fields[key][:, :1],
                            self.history_horizon,
                            axis=1,
                        ),
                        self.fields[key],
                    ],
                    axis=1,
                )

    def normalize(self, keys: List[str] = None):
        """
        normalize fields that will be predicted by the diffusion model
        """
        if keys is None:
            keys = ["observations", "actions"] if self.use_action else ["observations"]

        for key in keys:
            shape = self.fields[key].shape
            array = self.fields[key].reshape(shape[0] * shape[1], *shape[2:])
            normed = self.normalizer(array, key)
            self.fields[f"normed_{key}"] = normed.reshape(shape)

    def make_indices(self, path_lengths: np.ndarray):
        """
        makes indices for sampling from dataset;
        each index maps to a datapoint
        """

        indices = []
        for i, path_length in enumerate(path_lengths):
            if self.use_padding:
                max_start = path_length - 1
            else:
                max_start = path_length - self.horizon
                if max_start < 0:
                    continue

            # get `end` and `mask_end` for each `start`
            for start in range(max_start):
                end = start + self.horizon
                mask_end = min(end, path_length)
                indices.append((i, start, end, mask_end))
        indices = np.array(indices)
        return indices

    def get_conditions(self, observations: np.ndarray, agent_idx: Optional[int] = None):
        """
        condition on current observations for planning
        """

        ret_dict = {}
        # if self.decentralized_execution:
        if self.agent_condition_type == "single":
            cond_observations = np.zeros_like(observations[: self.history_horizon + 1])
            cond_observations[:, agent_idx] = observations[
                : self.history_horizon + 1, agent_idx
            ]
            ret_dict["agent_idx"] = torch.LongTensor([[agent_idx]])
        elif self.agent_condition_type == "all":
            cond_observations = observations[: self.history_horizon + 1]
        ret_dict[(0, self.history_horizon + 1)] = cond_observations
        return ret_dict

    def __len__(self):
        if self.agent_condition_type == "single":
            return len(self.indices) * self.n_agents
        else:
            return len(self.indices)

    def __getitem__(self, idx: int, agent_idx: Optional[int] = None):
        if self.agent_condition_type == "single":
            path_ind, start, end, mask_end = self.indices[idx // self.n_agents]
            agent_mask = np.zeros(self.n_agents, dtype=bool)
            agent_mask[idx % self.n_agents] = 1
        elif self.agent_condition_type == "all":
            path_ind, start, end, mask_end = self.indices[idx]
            agent_mask = np.ones(self.n_agents, dtype=bool)
        elif self.agent_condition_type == "random":
            path_ind, start, end, mask_end = self.indices[idx]
            # randomly generate 0 or 1 agent_masks
            agent_mask = np.random.randint(0, 2, self.n_agents, dtype=bool)

        # shift by `self.history_horizon`
        history_start = start
        start = history_start + self.history_horizon
        end = end + self.history_horizon
        mask_end = mask_end + self.history_horizon

        observations = self.fields.normed_observations[path_ind, history_start:end]
        if self.use_action:
            if self.discrete_action:
                actions = self.fields.actions[path_ind, history_start:end]
            else:
                actions = self.fields.normed_actions[path_ind, history_start:end]

        if self.use_action:
            trajectories = np.concatenate([actions, observations], axis=-1)
        else:
            trajectories = observations

        if self.use_inv_dyn:
            cond_masks = self.mask_generator(observations.shape, agent_mask)
            cond_trajectories = observations.copy()
        else:
            cond_masks = self.mask_generator(trajectories.shape, agent_mask)
            cond_trajectories = trajectories.copy()
        cond_trajectories[: self.history_horizon, ~agent_mask] = 0.0
        cond = {
            "x": cond_trajectories,
            "masks": cond_masks,
        }

        loss_masks = np.zeros((observations.shape[0], observations.shape[1], 1))
        if self.pred_future_padding:
            loss_masks[self.history_horizon :] = 1.0
        else:
            loss_masks[self.history_horizon : mask_end - history_start] = 1.0
        if self.use_inv_dyn:
            loss_masks[self.history_horizon, agent_mask] = 0.0

        attention_masks = np.zeros((observations.shape[0], observations.shape[1], 1))
        attention_masks[self.history_horizon : mask_end - history_start] = 1.0
        attention_masks[: self.history_horizon, agent_mask] = 1.0

        batch = {
            "x": trajectories,
            "cond": cond,
            "loss_masks": loss_masks,
            "attention_masks": attention_masks,
        }

        if self.include_returns:
            rewards = self.fields.rewards[path_ind, start : -self.horizon + 1]
            discounts = self.discounts[: len(rewards)]
            returns = (discounts * rewards).sum(axis=0).squeeze(-1)
            returns = np.array([returns / self.returns_scale], dtype=np.float32)
            batch["returns"] = returns
            
            # Add returns_label if available (binary label: 0 or 100, normalized to 0.0 or 1.0)
            if hasattr(self.fields, 'returns_label'):
                # Episode-level label: use timestep 0 (same for entire episode)
                returns_label = self.fields.returns_label[path_ind, 0]  # [n_agents, 1]
                # Normalize returns_label to match returns scale (100/100=1.0, 0/100=0.0)
                returns_label = returns_label / self.returns_scale
                batch["returns_label"] = returns_label[0, 0:1]  # [1,] shape to match returns

        if self.include_env_ts:
            env_ts = (
                np.arange(history_start, start + self.horizon) - self.history_horizon
            )
            env_ts[np.where(env_ts < 0)] = self.max_path_length
            env_ts[np.where(env_ts >= self.max_path_length)] = self.max_path_length
            batch["env_ts"] = env_ts

        if "legal_actions" in self.fields.keys:
            batch["legal_actions"] = self.fields.legal_actions[
                path_ind, history_start:end
            ]

        return batch


class ValueDataset(SequenceDataset):
    """
    adds a value field to the datapoints for training the value function
    """

    def __init__(self, *args, discount=0.99, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.include_returns is True

    def __getitem__(self, idx):
        batch = super().__getitem__(idx)
        value_batch = {
            "x": batch["x"],
            "cond": batch["cond"],
            "returns": batch["returns"].mean(axis=-1),
        }
        return value_batch


class BCSequenceDataset(SequenceDataset):
    def __init__(
        self,
        env_type: str = "d4rl",
        env: str = "hopper-medium-replay",
        n_agents: int = 2,
        normalizer: str = "LimitsNormalizer",
        preprocess_fns: List[Callable] = [],
        max_path_length: int = 1000,
        max_n_episodes: int = 10000,
        agent_share_parameters: bool = False,
    ):
        super().__init__(
            env_type=env_type,
            env=env,
            n_agents=n_agents,
            normalizer=normalizer,
            preprocess_fns=preprocess_fns,
            max_path_length=max_path_length,
            max_n_episodes=max_n_episodes,
            agent_share_parameters=agent_share_parameters,
            horizon=1,
            history_horizon=0,
            use_action=True,
            termination_penalty=0.0,
            use_padding=False,
            discount=1.0,
            include_returns=False,
        )

    def __getitem__(self, idx: int):
        path_ind, start, end, _ = self.indices[idx]

        observations = self.fields.normed_observations[path_ind, start:end]
        actions = self.fields.normed_actions[path_ind, start:end]

        batch = {"observations": observations, "actions": actions}
        return batch


class VAESequenceDataset(SequenceDataset):
    """
    Legacy dataset name kept for backward compatibility.
    Provides the history/current/next fields needed by the diffusion RL pipeline.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
    def __getitem__(self, idx: int, agent_idx: Optional[int] = None):
        # Only support "all" mode - all agents are active
        path_ind, start, end, mask_end = self.indices[idx]
        agent_mask = np.ones(self.n_agents, dtype=bool)
    
        # shift by `self.history_horizon`
        history_start = start
        start = history_start + self.history_horizon
        end = end + self.history_horizon
        mask_end = mask_end + self.history_horizon

        observations = self.fields.normed_observations[path_ind, history_start:end]
        if self.use_action:
            if self.discrete_action:
                # Load raw action indices and convert to one-hot encoding
                actions_raw = self.fields.actions[path_ind, history_start:end]  # [horizon, n_agents, 1]
                # Squeeze the last dimension to get [horizon, n_agents]
                actions_raw = actions_raw.squeeze(-1)
                # Convert scalar action indices to one-hot: [horizon, n_agents] -> [horizon, n_agents, action_dim]
                # Use float32 to match model expectations
                actions = np.eye(self.action_dim, dtype=np.float32)[np.clip(actions_raw.astype(int), 0, self.action_dim-1)]
            else:
                actions = self.fields.normed_actions[path_ind, history_start:end]
        else:
            actions = np.zeros((observations.shape[0], observations.shape[1], 0))

        # Keep actions and observations separate for process-conditioned training
        # Full trajectory for loss computation (actions + observations)
        if self.use_action:
            full_trajectory = np.concatenate([actions, observations], axis=-1)
        else:
            full_trajectory = observations

        # Historical trajectory for conditioning (only history part)
        if self.history_horizon > 0:
            history_trajectory = full_trajectory[:self.history_horizon]
            # Note: For discrete actions, actions are already converted to one-hot above,
            # so full_trajectory already has the correct format [actions_onehot, observations]

        # Condition setup - all agents are active
        cond_masks = self.mask_generator(observations.shape, agent_mask)
        cond_observations = observations.copy()
        # No need to zero out observations since all agents are active
        cond = {
            "x": cond_observations,
            "masks": cond_masks,
        }

        loss_masks = np.zeros((observations.shape[0], observations.shape[1], 1))
        if self.pred_future_padding:
            loss_masks[self.history_horizon :] = 1.0
        else:
            loss_masks[self.history_horizon : mask_end - history_start] = 1.0

        attention_masks = np.zeros((observations.shape[0], observations.shape[1], 1))
        attention_masks[self.history_horizon : mask_end - history_start] = 1.0
        attention_masks[: self.history_horizon, agent_mask] = 1.0

        # Prepare next observations, rewards, and dones for Q-learning
        if end < self.fields.normed_observations.shape[1]:
            next_observations = self.fields.normed_observations[path_ind, history_start+1:end+1]
            if self.discrete_action:
                # Load raw action indices and convert to one-hot encoding
                next_actions_raw = self.fields.actions[path_ind, history_start+1:end+1]  # [horizon, n_agents, 1]
                # Squeeze the last dimension to get [horizon, n_agents]
                next_actions_raw = next_actions_raw.squeeze(-1)
                # Use float32 to match model expectations
                next_actions = np.eye(self.action_dim, dtype=np.float32)[np.clip(next_actions_raw.astype(int), 0, self.action_dim-1)]
            else:
                next_actions = self.fields.normed_actions[path_ind, history_start+1:end+1]
        else:
            # If at end of trajectory, duplicate last observation
            next_observations = observations.copy()
            next_actions = actions.copy()
            next_observations[:-1] = observations[1:]  # Shift observations
            next_actions[:-1] = actions[1:]  # Shift actions
            
        # Extract rewards if available
        if hasattr(self.fields, 'rewards') and self.fields.rewards is not None:
            rewards = self.fields.rewards[path_ind, history_start:end]
        else:
            # Create dummy rewards if not available
            rewards = np.zeros((observations.shape[0], observations.shape[1]))
            
        # Extract dones if available  
        if hasattr(self.fields, 'terminals') and self.fields.terminals is not None:
            dones = self.fields.terminals[path_ind, history_start:end]
        else:
            # Create dummy dones (only last step is terminal)
            dones = np.zeros((observations.shape[0], observations.shape[1]), dtype=bool)
            if end >= self.fields.normed_observations.shape[1]:
                dones[-1] = True  # Mark last step as terminal

        batch = {
            "x": full_trajectory,  # Full trajectory [actions, observations]
            "actions": actions,    # Actions only
            "observations": observations,  # Observations only
            "next_observations": next_observations,  # Next observations for Q-learning
            "next_actions": next_actions,  # Next actions for Q-learning
            "rewards": rewards,    # Rewards for Q-learning
            "dones": dones,        # Done flags for Q-learning
            "history_trajectory": history_trajectory,  # Historical trajectory for conditioning
            "cond": cond,
            "loss_masks": loss_masks,
            "attention_masks": attention_masks,
        }

        if self.include_returns:
            rewards = self.fields.rewards[path_ind, start : -self.horizon + 1]
            discounts = self.discounts[: len(rewards)]
            returns = (discounts * rewards).sum(axis=0).squeeze(-1)
            returns = np.array([returns / self.returns_scale], dtype=np.float32)
            batch["returns"] = returns
            
            # Add returns_label if available (binary label: 0 or 100, normalized to 0.0 or 1.0)
            if hasattr(self.fields, 'returns_label'):
                # Episode-level label: use timestep 0 (same for entire episode)
                returns_label = self.fields.returns_label[path_ind, 0]  # [n_agents, 1]
                # Normalize returns_label to match returns scale (100/100=1.0, 0/100=0.0)
                returns_label = returns_label / self.returns_scale
                batch["returns_label"] = returns_label[0, 0:1]  # [1,] shape to match returns

        if self.include_env_ts:
            env_ts = (
                np.arange(history_start, start + self.horizon) - self.history_horizon
            )
            env_ts[np.where(env_ts < 0)] = self.max_path_length
            env_ts[np.where(env_ts >= self.max_path_length)] = self.max_path_length
            batch["env_ts"] = env_ts

        if "legal_actions" in self.fields.keys:
            batch["legal_actions"] = self.fields.legal_actions[
                path_ind, history_start:end
            ]

        return batch

    def __len__(self):
        # Only support "all" mode - return length of indices
        return len(self.indices)


class ProcessSequenceDataset(VAESequenceDataset):
    """Dataset for process-conditioned diffusion RL."""

    pass
