import os
import numpy as np
import torch
from ml_logger import logger
import importlib
from collections import deque
from copy import deepcopy
import pickle
from diffuser.utils.launcher_util import build_config_from_dict
from diffuser.utils.arrays import to_device, to_np, to_torch
import diffuser.utils as utils
import gc
from diffuser import *

class ProcessDiffusionEvaluator:
    """
    Simple evaluator for process-conditioned diffusion RL models that runs in the main process
    and doesn't rely on inverse models.
    """
    
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.initialized = False
        
    def init(self, log_dir, **kwargs):
        """Initialize the evaluator"""
        if self.initialized:
            return
            
        self.log_dir = log_dir
        
        # Load config
        with open(os.path.join(log_dir, "parameters.pkl"), "rb") as f:
            params = pickle.load(f)
        
        Config = build_config_from_dict(params["Config"])
        self.Config = Config = build_config_from_dict(kwargs, Config)
        self.Config.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model configurations
        with open(os.path.join(log_dir, "model_config.pkl"), "rb") as f:
            model_config = pickle.load(f)
        
        with open(os.path.join(log_dir, "diffusion_config.pkl"), "rb") as f:
            diffusion_config = pickle.load(f)
        
        with open(os.path.join(log_dir, "trainer_config.pkl"), "rb") as f:
            trainer_config = pickle.load(f)
        
        with open(os.path.join(log_dir, "dataset_config.pkl"), "rb") as f:
            dataset_config = pickle.load(f)
        
        with open(os.path.join(log_dir, "render_config.pkl"), "rb") as f:
            render_config = pickle.load(f)
        
        # Initialize components
        dataset = dataset_config()
        self.normalizer = dataset.normalizer
        del dataset
        gc.collect()
        
        renderer = render_config()
        model = model_config()
        diffusion = diffusion_config(model)
        self.trainer = trainer_config(diffusion, None, renderer)
        
        # Load environment
        env_mod_name = {
            "d4rl": "diffuser.datasets.d4rl",
            "mahalfcheetah": "diffuser.datasets.mahalfcheetah", 
            "mamujoco": "diffuser.datasets.mamujoco",
            "mpe": "diffuser.datasets.mpe",
            "smac": "diffuser.datasets.smac_env",
            "smacv2": "diffuser.datasets.smacv2_env",
        }[Config.env_type]
        env_mod = importlib.import_module(env_mod_name)
        
        Config.num_envs = getattr(Config, "num_envs", Config.num_eval)
        self.env_list = [
            env_mod.load_environment(Config.dataset) for _ in range(Config.num_envs)
        ]
        
        self.discrete_action = False
        if Config.env_type == "smac" or Config.env_type == "smacv2":
            self.discrete_action = True
        self.use_structured_smac_action = bool(getattr(Config, "use_structured_smac_action", False))
        self.smac_n_non_attack_actions = int(getattr(Config, "smac_n_non_attack_actions", 6))
        self.use_smac_team_target_controller = bool(
            getattr(Config, "use_smac_team_target_controller", False)
        )
        self.smac_team_target_sticky_bonus = float(
            getattr(Config, "smac_team_target_sticky_bonus", 1.0)
        )
        self.smac_team_target_min_attackers = int(
            getattr(Config, "smac_team_target_min_attackers", 2)
        )
        self.smac_team_target_override_margin = float(
            getattr(Config, "smac_team_target_override_margin", 0.2)
        )
        self.smac_team_target_retreat_health_threshold = float(
            getattr(Config, "smac_team_target_retreat_health_threshold", 0.2)
        )
        self.smac_team_target_retreat_health_gap = float(
            getattr(Config, "smac_team_target_retreat_health_gap", 0.2)
        )
        self.smac_team_target_retreat_margin = float(
            getattr(Config, "smac_team_target_retreat_margin", 0.1)
        )
        self._smac_prev_team_targets = []
        
        # Ensure models are on the correct device
        self.trainer.model = self.trainer.model.to(Config.device)
        self.trainer.ema_model = self.trainer.ema_model.to(Config.device)
            
        self.initialized = True
        
        if self.verbose:
            print(f"Process Diffusion Evaluator initialized for {Config.env_type}")

    def _select_discrete_actions(self, action_scores, legal_actions, deterministic=True):
        """Select legal discrete actions from per-action scores."""
        if self.use_structured_smac_action and self.discrete_action and action_scores.shape[-1] > self.smac_n_non_attack_actions:
            return self._select_structured_smac_actions(
                action_scores,
                legal_actions,
                deterministic=deterministic,
            )

        legal_mask = legal_actions.astype(bool)
        masked_scores = np.where(legal_mask, action_scores, -1e9)

        if deterministic:
            return masked_scores.argmax(axis=-1).astype(np.int64)

        shifted_scores = masked_scores - np.max(masked_scores, axis=-1, keepdims=True)
        probs = np.exp(shifted_scores) * legal_mask
        probs_sum = probs.sum(axis=-1, keepdims=True)
        probs_sum = np.where(probs_sum > 0, probs_sum, 1.0)
        probs = probs / probs_sum
        return np.array(
            [np.random.choice(probs.shape[-1], p=prob) for prob in probs],
            dtype=np.int64,
        )

    def _select_structured_smac_actions(
        self,
        action_scores,
        legal_actions,
        deterministic=True,
        obs=None,
        env_idx=None,
    ):
        n_non_attack = min(self.smac_n_non_attack_actions, action_scores.shape[-1])
        target_scores = action_scores[:, n_non_attack:]
        legal_mask = legal_actions.astype(bool)
        legal_target_mask = legal_mask[:, n_non_attack:]

        if target_scores.shape[-1] == 0:
            masked_scores = np.where(legal_mask, action_scores, -1e9)
            return masked_scores.argmax(axis=-1).astype(np.int64)

        masked_target_scores = np.where(legal_target_mask, target_scores, -1e9)
        fallback_mask = ~legal_target_mask.any(axis=-1, keepdims=True)
        effective_target_mask = np.where(fallback_mask, np.ones_like(legal_target_mask, dtype=bool), legal_target_mask)
        masked_target_scores = np.where(fallback_mask, target_scores, masked_target_scores)

        attack_mode_score = np.logaddexp.reduce(masked_target_scores, axis=-1, keepdims=True)
        mode_scores = np.concatenate([action_scores[:, :n_non_attack], attack_mode_score], axis=-1)

        legal_mode_mask = np.concatenate(
            [legal_mask[:, :n_non_attack], legal_target_mask.any(axis=-1, keepdims=True)],
            axis=-1,
        )
        masked_mode_scores = np.where(legal_mode_mask, mode_scores, -1e9)
        fallback_mode = ~legal_mode_mask.any(axis=-1, keepdims=True)
        effective_mode_mask = np.where(fallback_mode, np.ones_like(legal_mode_mask, dtype=bool), legal_mode_mask)
        masked_mode_scores = np.where(fallback_mode, mode_scores, masked_mode_scores)

        if deterministic:
            mode_indices = masked_mode_scores.argmax(axis=-1).astype(np.int64)
            target_indices = masked_target_scores.argmax(axis=-1).astype(np.int64) + n_non_attack
        else:
            shifted_mode = masked_mode_scores - np.max(masked_mode_scores, axis=-1, keepdims=True)
            mode_probs = np.exp(shifted_mode) * effective_mode_mask
            mode_probs_sum = np.where(mode_probs.sum(axis=-1, keepdims=True) > 0, mode_probs.sum(axis=-1, keepdims=True), 1.0)
            mode_probs = mode_probs / mode_probs_sum
            mode_indices = np.array(
                [np.random.choice(mode_probs.shape[-1], p=prob) for prob in mode_probs],
                dtype=np.int64,
            )

            shifted_target = masked_target_scores - np.max(masked_target_scores, axis=-1, keepdims=True)
            target_probs = np.exp(shifted_target) * effective_target_mask
            target_probs_sum = np.where(target_probs.sum(axis=-1, keepdims=True) > 0, target_probs.sum(axis=-1, keepdims=True), 1.0)
            target_probs = target_probs / target_probs_sum
            target_indices = np.array(
                [np.random.choice(target_probs.shape[-1], p=prob) for prob in target_probs],
                dtype=np.int64,
            ) + n_non_attack

        actions = np.where(mode_indices == n_non_attack, target_indices, mode_indices).astype(np.int64)
        if deterministic:
            actions = self._apply_smac_team_target_controller(
                action_scores,
                legal_actions,
                actions,
                obs=obs,
                env_idx=env_idx,
            )
        return actions

    def _apply_smac_team_target_controller(
        self,
        action_scores,
        legal_actions,
        actions,
        obs=None,
        env_idx=None,
    ):
        if (
            not self.use_smac_team_target_controller
            or obs is None
            or env_idx is None
            or action_scores.shape[-1] <= self.smac_n_non_attack_actions
        ):
            return actions

        n_non_attack = min(self.smac_n_non_attack_actions, action_scores.shape[-1])
        legal_mask = legal_actions.astype(bool)
        legal_target_mask = legal_mask[:, n_non_attack:]
        if legal_target_mask.shape[-1] == 0:
            return actions

        own_health = obs[:, -1]
        alive_mask = own_health > 1e-8
        attack_capable = alive_mask & legal_target_mask.any(axis=-1)
        if attack_capable.sum() < self.smac_team_target_min_attackers:
            if 0 <= env_idx < len(self._smac_prev_team_targets):
                self._smac_prev_team_targets[env_idx] = None
            return actions

        masked_target_scores = np.where(legal_target_mask, action_scores[:, n_non_attack:], -1e9)
        masked_mode_scores = np.where(legal_mask[:, :n_non_attack], action_scores[:, :n_non_attack], -1e9)
        move_scores = masked_mode_scores[:, 2:n_non_attack]
        best_move_scores = (
            np.max(move_scores, axis=-1)
            if move_scores.shape[-1] > 0
            else np.full(action_scores.shape[0], -1e9)
        )
        attack_mode_scores = np.logaddexp.reduce(masked_target_scores, axis=-1)

        retreat_agent = None
        attack_candidates = np.where(attack_capable)[0]
        if attack_candidates.size > 0:
            lowest_idx = attack_candidates[np.argmin(own_health[attack_candidates])]
            max_health = own_health[alive_mask].max() if alive_mask.any() else 0.0
            lowest_health = own_health[lowest_idx]
            if (
                lowest_health <= self.smac_team_target_retreat_health_threshold
                and (max_health - lowest_health) >= self.smac_team_target_retreat_health_gap
                and best_move_scores[lowest_idx] >= attack_mode_scores[lowest_idx] - self.smac_team_target_retreat_margin
            ):
                retreat_agent = int(lowest_idx)

        target_contributors = attack_capable.copy()
        if retreat_agent is not None:
            target_contributors[retreat_agent] = False
        if target_contributors.sum() < self.smac_team_target_min_attackers:
            target_contributors = attack_capable

        aggregated_target_scores = masked_target_scores[target_contributors].sum(axis=0)
        prev_target = None
        if 0 <= env_idx < len(self._smac_prev_team_targets):
            prev_target = self._smac_prev_team_targets[env_idx]
        if (
            prev_target is not None
            and 0 <= prev_target < aggregated_target_scores.shape[0]
            and legal_target_mask[target_contributors, prev_target].sum() >= self.smac_team_target_min_attackers
        ):
            aggregated_target_scores[prev_target] += self.smac_team_target_sticky_bonus

        team_target = int(np.argmax(aggregated_target_scores))
        if legal_target_mask[target_contributors, team_target].sum() < self.smac_team_target_min_attackers:
            if 0 <= env_idx < len(self._smac_prev_team_targets):
                self._smac_prev_team_targets[env_idx] = None
            return actions

        controlled_actions = actions.copy()
        for agent_idx in range(action_scores.shape[0]):
            if not alive_mask[agent_idx]:
                continue
            if retreat_agent is not None and agent_idx == retreat_agent:
                if move_scores.shape[-1] > 0 and np.isfinite(best_move_scores[agent_idx]):
                    controlled_actions[agent_idx] = 2 + int(np.argmax(move_scores[agent_idx]))
                continue
            if not legal_target_mask[agent_idx, team_target]:
                continue

            best_non_attack_score = np.max(masked_mode_scores[agent_idx])
            team_target_score = masked_target_scores[agent_idx, team_target]
            if (
                actions[agent_idx] >= n_non_attack
                or team_target_score >= best_non_attack_score - self.smac_team_target_override_margin
            ):
                controlled_actions[agent_idx] = n_non_attack + team_target

        if 0 <= env_idx < len(self._smac_prev_team_targets):
            self._smac_prev_team_targets[env_idx] = team_target
        return controlled_actions
        
    def evaluate(self, load_step):
        """Evaluate the model at given step with parallel environments"""
        if not self.initialized:
            print("Evaluator not initialized!")
            return
            
        Config = self.Config
        device = Config.device
        observation_dim = self.normalizer.observation_dim
        
        loadpath = os.path.join(self.log_dir, "checkpoint")
        
        if Config.save_checkpoints:
            loadpath = os.path.join(loadpath, f"state_{load_step}.pt")
        else:
            loadpath = os.path.join(loadpath, "state.pt")
            
        if not os.path.exists(loadpath):
            print(f"Checkpoint not found: {loadpath}")
            return
            
        # Load model weights
        state_dict = torch.load(loadpath, map_location=Config.device)
        self.trainer.step = state_dict["step"]
        self.trainer.model.load_state_dict(state_dict["model"])
        self.trainer.ema_model.load_state_dict(state_dict["ema"])
        
        # Ensure models are on the correct device after loading
        self.trainer.model = self.trainer.model.to(Config.device)
        self.trainer.ema_model = self.trainer.ema_model.to(Config.device)
        self.trainer.ema_model.eval()
        if self.verbose:
            print(f"Loaded checkpoint from step {load_step} and moved to {Config.device}")
            
        num_eval = getattr(Config, 'num_eval', 5)
        num_envs = getattr(Config, 'num_envs', num_eval)
        
        episode_rewards = []
        if Config.env_type == "smac" or Config.env_type == "smacv2":
            episode_wins = []
            
        # Parallel evaluation similar to original evaluator
        cur_num_eval = 0
        while cur_num_eval < num_eval:
            num_episodes = min(num_eval - cur_num_eval, num_envs)
            if self.verbose:
                print(f"Running {num_episodes} episodes in parallel (batch {cur_num_eval//num_envs + 1})")
            
            rets = self._episodic_eval_parallel(num_episodes=num_episodes)

            # 调试信息：根据返回类型打印
            if isinstance(rets, tuple):
                print(f"rets是元组，长度：{len(rets)}，内容：rewards={rets[0]}, win_rates={rets[1] if len(rets) > 1 else 'N/A'}")
            else:
                print(f"rets的形状为：{rets.shape}，内容为：\n{rets}")
            # csx改，根据环境类型调整奖励收集逻辑
            # 但是mamojuco环境的rets是(num_episodes, n_agents),之前是直接append(rets[0])，可能漏了后面其它episode的奖励
            if Config.env_type == "smac" or Config.env_type == "smacv2":
                episode_rewards.append(rets[0])  # smac环境：rets是元组 (奖励数组, 胜率数组)
                episode_wins.append(rets[1])
            else:
                # 非smac环境：rets直接是奖励数组 (num_episodes, n_agents)
                for ret in rets:
                    episode_rewards.append(ret)  
                
            cur_num_eval += num_episodes
        
        # 现在再mamujuco环境下，episode_rewards是(num_eval, n_agents)，即
        # episode_rewards = [
        #     [10, 10],  # 回合 1：智能体 1 奖励 10，智能体 2 奖励 10  
        #     [20, 20],  # 回合 2：智能体 1 奖励 20，智能体 2 奖励 20  
        #     [30, 30]   # 回合 3：智能体 1 奖励 30，智能体 2 奖励 30
        # ])
        # 注意在多智能体环境下，一般每个智能体的Reward都是一样的
        
        if Config.env_type == "smac" or Config.env_type == "smacv2":
            episode_wins = np.concatenate(episode_wins, axis=0)
            # Calculate metrics
            metrics_dict = {
                "average_ep_reward": np.mean(episode_rewards, axis=0),
                "std_ep_reward": np.std(episode_rewards, axis=0),
            }
            metrics_dict["win_rate"] = np.mean(episode_wins)
        else:
            # Calculate metrics
            metrics_dict = {
                "average_ep_reward": np.mean(np.mean(episode_rewards, axis=1)),
                "std_ep_reward": np.std(np.mean(episode_rewards, axis=1)),
            }
            
        # Save results
        os.makedirs(os.path.join(self.log_dir, "results"), exist_ok=True)
        save_file_path = f"results/step_{load_step}-ep_{num_eval}-process.json"
        
        import json
        with open(os.path.join(self.log_dir, save_file_path), 'w') as f:
            json.dump({
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in metrics_dict.items()
            }, f, indent=2)
            
        return metrics_dict
    def _episodic_eval_parallel(self, num_episodes: int):
        """Evaluate multiple episodes in parallel"""
        Config = self.Config
        device = Config.device
        observation_dim = self.normalizer.observation_dim
        
        # Initialize parallel environments
        dones = [0 for _ in range(num_episodes)]
        episode_rewards = [np.zeros(Config.n_agents) for _ in range(num_episodes)]
        if Config.env_type == "smac" or Config.env_type == "smacv2":
            episode_wins = np.zeros(num_episodes)
        self._smac_prev_team_targets = [None for _ in range(num_episodes)]
        
        # Reset all environments in parallel
        obs_list = [env.reset()[None] for env in self.env_list[:num_episodes]]
        obs = np.concatenate(obs_list, axis=0)  # [num_episodes, n_agents, obs_dim]
        
        # Initialize history for all environments
        history_horizon = getattr(Config, 'history_horizon', 1)
        obs_queues = [deque(maxlen=history_horizon + 1) for _ in range(num_episodes)]
        
        # Initialize history with current observations (normalized)
        for i in range(num_episodes):
            normed_obs = self.normalizer.normalize(obs[i], "observations")
            obs_queues[i].extend([normed_obs for _ in range(history_horizon)])
        
        # Initialize variables to track history for trajectory construction
        prev_obs_list = [None for _ in range(num_episodes)]
        prev_actions_list = [None for _ in range(num_episodes)]
        history_trajectory_queues = [deque(maxlen=history_horizon) for _ in range(num_episodes)]
        
        step = 0
        model_action_dim = self.trainer.ema_model.action_dim
        
        if self.verbose:
            print(f"Starting parallel evaluation with {num_episodes} environments")
            print(f"Model action_dim: {model_action_dim}")
            print(f"Observation_dim: {observation_dim}")
            print(f"History_horizon: {history_horizon}")
        
        while sum(dones) < num_episodes and step < Config.max_path_length:
            # Prepare batch observations for all active environments
            batch_obs_history = []
            batch_history_trajectory = []
            active_env_indices = []
            
            for i in range(num_episodes):
                if dones[i] == 1:
                    continue
                    
                active_env_indices.append(i)
                
                # Normalize current observation and add to queue
                obs_normalized = self.normalizer.normalize(obs[i], "observations")
                obs_queues[i].append(obs_normalized)
                
                # Stack observations for model input
                obs_history = np.stack(list(obs_queues[i]), axis=0)  # [history_horizon+1, n_agents, obs_dim]
                batch_obs_history.append(obs_history)
                
                # Build history trajectory for this environment
                if step > 0 and prev_obs_list[i] is not None and prev_actions_list[i] is not None:
                    # Normalize previous observations
                    prev_obs_normalized = self.normalizer.normalize(prev_obs_list[i], "observations")
                    
                    # For discrete actions, prev_actions_list[i] is already one-hot encoded
                    if self.discrete_action:
                        # prev_actions_list[i] is already one-hot encoded from the previous step
                        prev_actions_formatted = prev_actions_list[i]
                    else:
                        # For continuous actions, normalize them
                        prev_actions_formatted = self.normalizer.normalize(prev_actions_list[i], "actions")
                    
                    # Combine previous observation and action
                    prev_trajectory_step = np.concatenate([prev_actions_formatted, prev_obs_normalized], axis=-1)
                    prev_trajectory_step = prev_trajectory_step.reshape(Config.n_agents, -1)
                    history_trajectory_queues[i].append(prev_trajectory_step)
                
                # Build history trajectory tensor from queue
                if len(history_trajectory_queues[i]) > 0:
                    history_array = np.stack(list(history_trajectory_queues[i]), axis=0)
                    batch_history_trajectory.append(history_array)
                else:
                    # Create minimal history using current observation and zero actions
                    minimal_history = np.zeros((max(history_horizon, 1), Config.n_agents, observation_dim + model_action_dim))
                    # Fill the last timestep with current observation and zero actions
                    minimal_history[-1, :, -observation_dim:] = obs_normalized
                    # Action part remains zero, which is reasonable for initialization
                    batch_history_trajectory.append(minimal_history)
            
            if not active_env_indices:
                break
                
            # Convert to batch tensors
            batch_obs_history = np.stack(batch_obs_history, axis=0)  # [batch_size, history_horizon+1, n_agents, obs_dim]
            batch_history_trajectory = np.stack(batch_history_trajectory, axis=0)  # [batch_size, history_horizon, n_agents, obs_dim+action_dim]
            
            obs_tensor = to_torch(batch_obs_history, device=Config.device)
            history_trajectory_tensor = to_torch(batch_history_trajectory, device=Config.device)
            
            # Generate actions for all active environments in batch
            with torch.no_grad():
                if hasattr(self.trainer.ema_model, 'get_action'):
                    batch_size = obs_tensor.shape[0]
                    # Handle returns conditioning
                    kwargs = {
                        'obs': obs_tensor[:, -1],  # Use latest observation [batch_size, n_agents, obs_dim]
                        'history_trajectory': history_trajectory_tensor,
                        'deterministic': True
                    }
                    
                    # Add returns conditioning if enabled
                    if hasattr(self.trainer.ema_model, 'returns_condition') and self.trainer.ema_model.returns_condition:
                        # Use normalized high-quality return (1.0, which is 100/returns_scale after normalization)
                        target_return = torch.ones((batch_size, 1), device=Config.device)
                        kwargs['returns'] = target_return
                    
                    # Generate actions for all agents
                    agent_kwargs = kwargs.copy()
                    actions_tensor = self.trainer.ema_model.get_action(**agent_kwargs)
                    # Reshape to [batch, n_agents, action_dim]
                    actions_tensor = actions_tensor.view(batch_size, Config.n_agents, -1)
                    
                    actions_batch = to_np(actions_tensor)  # [batch_size, n_agents, action_dim]
            
            # Process actions for each environment
            for batch_idx, env_idx in enumerate(active_env_indices):
                actions = actions_batch[batch_idx]  # [n_agents, action_dim]
                
                # Handle discrete vs continuous actions
                if self.discrete_action:
                    legal_actions = self.env_list[env_idx].get_legal_actions()  # [n_agents, action_dim]
                    if self.use_structured_smac_action and actions.shape[-1] > self.smac_n_non_attack_actions:
                        actions = self._select_structured_smac_actions(
                            actions,
                            legal_actions,
                            deterministic=True,
                            obs=obs[env_idx],
                            env_idx=env_idx,
                        )
                    else:
                        actions = self._select_discrete_actions(
                            actions,
                            legal_actions,
                            deterministic=True,
                        )
                else:
                    actions = self.normalizer.unnormalize(actions, "actions")
                
                # Execute action in environment
                next_obs, reward, done, info = self.env_list[env_idx].step(actions)
                
                # Handle reward accumulation - ensure reward is properly added
                if isinstance(reward, (int, float)):
                    # If reward is scalar, add to all agents
                    episode_rewards[env_idx] += np.full(Config.n_agents, reward)
                else:
                    # If reward is already an array, add directly
                    episode_rewards[env_idx] += reward
                
                # Save current state for next step's history
                prev_obs_list[env_idx] = obs[env_idx].copy()
                if hasattr(self.trainer.ema_model, 'get_action'):
                    if self.discrete_action:
                        # Convert discrete actions to one-hot for history trajectory
                        actions_onehot = np.zeros((Config.n_agents, model_action_dim))
                        for agent_idx in range(Config.n_agents):
                            action_idx = actions[agent_idx]
                            # Add boundary check to prevent index out of range
                            if 0 <= action_idx < model_action_dim:
                                actions_onehot[agent_idx, action_idx] = 1.0
                            else:
                                # Handle invalid action index - use first action as fallback
                                if self.verbose:
                                    print(f"Warning: Invalid action index {action_idx} for agent {agent_idx}, using action 0")
                                actions_onehot[agent_idx, 0] = 1.0
                        prev_actions_list[env_idx] = actions_onehot
                    else:
                        prev_actions_list[env_idx] = actions.copy()
                
                # Update observation and check if done
                obs[env_idx] = next_obs
                if done.all():
                    dones[env_idx] = 1
                    if (Config.env_type == "smac" or Config.env_type == "smacv2") and "battle_won" in info:
                        episode_wins[env_idx] = info["battle_won"]
            
            step += 1
        
        # Return results
        episode_rewards = np.array(episode_rewards)
        if Config.env_type == "smac" or Config.env_type == "smacv2":
            return episode_rewards, episode_wins
        else:
            return episode_rewards 


VAEDiffusionEvaluator = ProcessDiffusionEvaluator
