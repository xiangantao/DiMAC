import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn
from typing import Dict, Optional, Tuple
import numpy as np
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

import diffuser.utils as utils
from diffuser.models.helpers import Losses, apply_conditioning
from diffuser.models.backbone import (
    TrajectoryEncoder, PatternEncoder, VAETrajectoryEncoder,
    FeatureEncoder, CrossAttentionAggregator, CoordinationPredictor  # 新增协调模块
)
from diffuser.models.decision_transformer import DecisionTransformer

class CCDiffusion(nn.Module):
    """Offline Diffusion-based RL with VAE for action generation"""
    agent_share_parameters = True
    
    def __init__(
        self,
        model,  # Pre-built diffusion backbone model
        n_agents: int,
        horizon: int,
        history_horizon: int,
        observation_dim: int,
        action_dim: int,
        trajectory_latent_dim: int = 128,
        hidden_dim: int = 256,
        n_timesteps: int = 1000,
        clip_denoised: bool = False,
        predict_epsilon: bool = True,
        vae_weight: float = 1.0,
        returns_condition: bool = False,
        condition_guidance_w: float = 1.2,
        # Offline RL specific parameters
        conservative_weight: float = 1.0,
        awac_weight: float = 1.0,
        use_conservative_loss: bool = True,
        use_behavior_cloning: bool = True,
        bc_weight: float = 1.0,
        joint_bc_weight: float = 0.5,  # Weight for joint BC loss
        q_weight: float = 1.0,  # Weight for Q-learning loss
        individual_q_weight: float = 0.3,  # Weight for individual Q loss
        policy_weight: float = 0.1,  # Weight for policy optimization loss
        diversity_weight: float = 0.1,  # Weight for diversity loss
        # Model architecture parameters (for backward compatibility)
        backbone_layers: int = 4,
        backbone_hidden_dim: int = 256,
        pattern_latent_dim: int = 64,
        data_encoder: utils.Encoder = utils.IdentityEncoder(),
        # New parameter for decentralized execution
        decentralized: bool = True,
        use_ddim_sample: bool = True,
        action_latent_dim: int = 16,
        # Q-function regularization parameters
        q_dropout: float = 0.1,
        # CFCQL parameters
        use_cfcql: bool = True,
        cfcql_alpha: float = 5.0,
        num_cfcql_samples: int = 10,
        cfcql_lse_temp: float = 1.0,
        use_counterfactual: bool = True,
        # Ablation parameter for pattern_q
        use_pattern_q_for_policy: bool = True,
        # 新增：协调模块参数
        coordination_dim: int = 64,  # 协调特征维度，0表示不使用
        coord_weight: float = 0.1,   # 协调损失权重
        **kwargs,
    ):
        super().__init__()
        
        self.n_agents = n_agents
        self.horizon = horizon
        self.history_horizon = history_horizon
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.trajectory_latent_dim = trajectory_latent_dim
        self.vae_weight = vae_weight
        self.returns_condition = returns_condition
        self.condition_guidance_w = condition_guidance_w
        self.decentralized = decentralized
        
        # Store discrete_action flag for proper action handling
        self.discrete_action = kwargs.get('discrete_action', False)
        self.discount = kwargs.get('discount', 0.99)
        self.n_ddim_steps = kwargs.get('n_ddim_steps', 15)
        self.target_update_freq = kwargs.get('target_update_freq', 10)
        self.target_update_tau = kwargs.get('target_update_tau', 0.5)
        self.n_target_q_functions = kwargs.get('n_target_q_functions', 2)
        self.action_latent_dim = action_latent_dim
        # Offline RL parameters

        self.awac_weight = awac_weight

        self.use_behavior_cloning = use_behavior_cloning
        self.bc_weight = bc_weight
        self.joint_bc_weight = joint_bc_weight
        self.q_weight = q_weight
        self.individual_q_weight = individual_q_weight
        self.policy_weight = policy_weight
        self.diversity_weight = diversity_weight
        
        # CFCQL parameters
        self.use_cfcql = use_cfcql
        self.cfcql_alpha = cfcql_alpha
        self.num_cfcql_samples = num_cfcql_samples
        self.cfcql_lse_temp = cfcql_lse_temp
        self.use_counterfactual = use_counterfactual
        
        # Ablation parameter for pattern_q
        self.use_pattern_q_for_policy = use_pattern_q_for_policy

        # ---------------------------------------------------------------------
        # Q_pattern robustness (optional, default disabled):
        # Mask a contiguous span along the diffusion-step dimension when computing
        # pattern latents for critic/pattern_q training ONLY.
        #
        # IMPORTANT: We do NOT alter the sampling process; we only mask the
        # diffusion chain used to compute pattern_latent.
        # ---------------------------------------------------------------------
        self.qpattern_chain_mask_prob = float(kwargs.get("qpattern_chain_mask_prob", 0.1))  # 50%概率mask
        self.qpattern_chain_mask_min_len = int(kwargs.get("qpattern_chain_mask_min_len", 3))  # 最小mask 3步
        self.qpattern_chain_mask_max_len = int(kwargs.get("qpattern_chain_mask_max_len", 3))  # 最大mask 8步
        self.qpattern_chain_mask_keep_ends = bool(kwargs.get("qpattern_chain_mask_keep_ends", True))
        self.qpattern_chain_mask_fill = str(kwargs.get("qpattern_chain_mask_fill", "zero"))
        
        # Q pretraining flag - will be set by trainer
        self.q_pretraining_mode = False
        
        # 使用VAE轨迹编码器
        self.trajectory_encoder = VAETrajectoryEncoder(
            observation_dim=observation_dim,
            action_dim=action_dim,
            history_horizon=max(history_horizon, 1),
            n_agents=n_agents,
            trajectory_latent_dim=trajectory_latent_dim,
            hidden_dim=hidden_dim,
            beta=kwargs.get('vae_beta', 1.0),
            **kwargs
        )
        self.pattern_encoder = PatternEncoder(
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            latent_dim=pattern_latent_dim,
            num_layers=kwargs.get('pattern_num_layers', 2),
            dropout=kwargs.get('pattern_dropout', 0.1),
        )
        
        # ============ 新增：协调模块 ============
        self.coordination_dim = coordination_dim
        self.coord_weight = coord_weight
        
        if self.coordination_dim > 0:
            # 特征编码器：编码 (obs, action) → 特征
            self.feature_encoder = FeatureEncoder(
                observation_dim=observation_dim,
                action_dim=action_dim,
                hidden_dim=hidden_dim,
                feature_dim=coordination_dim,
            )
            
            # Cross-Attention聚合器：聚合所有agent的特征
            self.cross_attention = CrossAttentionAggregator(
                feature_dim=coordination_dim,
                n_heads=kwargs.get('coord_n_heads', 4),
                dropout=kwargs.get('coord_dropout', 0.1),
            )
            
            # 协调预测器：用单个agent的信息预测协调特征
            self.coordination_predictor = CoordinationPredictor(
                observation_dim=observation_dim,
                action_dim=action_dim,
                trajectory_latent_dim=trajectory_latent_dim,
                time_embed_dim=32,
                hidden_dim=hidden_dim,
                feature_dim=coordination_dim,
            )
        # ============ 协调模块结束 ============
        
        # Store discrete_action flag for proper action handling
        self.discrete_action = kwargs.get('discrete_action', False)
        
        # Use the provided diffusion backbone model
        self.model = model
        
        # Set returns_condition on the backbone model
        if hasattr(self.model, 'returns_condition'):
            self.model.returns_condition = returns_condition

        q_input_dim = observation_dim * n_agents + action_dim * n_agents + trajectory_latent_dim * n_agents
        # Removed q_input_dim_simple - using unified Q-function
        pattern_q_input_dim = observation_dim * n_agents + pattern_latent_dim * n_agents + trajectory_latent_dim * n_agents
        
        # Unified Q-function with trajectory encoding (for both pretraining and main training)
        # 统一的Q函数，用于预训练和主训练，都包含轨迹编码
        self.q_function = [
            nn.Sequential(
                nn.Linear(q_input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.Mish(),
                nn.Dropout(q_dropout),  # 使用配置中的dropout参数
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.Mish(),
                nn.Dropout(q_dropout),  # 使用配置中的dropout参数
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(self.n_target_q_functions)
        ]
        # Target Q-function for stable training
        self.target_q_functions = [
            nn.Sequential(
                nn.Linear(q_input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.Mish(),
                nn.Dropout(q_dropout),  # 使用配置中的dropout参数
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.Mish(),
                nn.Dropout(q_dropout),  # 使用配置中的dropout参数
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(self.n_target_q_functions)
        ]
        
        # Removed simple Q-function - using unified Q-function only
        # Initialize target network
        for i, target_q_function in enumerate(self.target_q_functions):
            target_q_function.load_state_dict(self.q_function[i].state_dict())
        
        self.pattern_q_function = nn.Sequential(
            nn.Linear(pattern_q_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )

        # Noise scheduler
        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon
        self.beta = kwargs.get('beta', 0.1)
        self.use_lcb = kwargs.get('use_lcb', True)  # LCB开关，False时使用Q均值而非LCB
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.n_timesteps,
            clip_sample=True,
            prediction_type="epsilon",
            beta_schedule="squaredcos_cap_v2",
        )
        self.use_ddim_sample = use_ddim_sample
        if self.use_ddim_sample:
            self.set_ddim_scheduler(n_ddim_steps=self.n_ddim_steps)
            
        # Loss functions
        self.data_encoder = data_encoder
        
        # Ensure all Q functions are on the same device as the main model
        self._move_q_functions_to_device()

    def _maybe_mask_action_diffusion_chain(self, diffusion: torch.Tensor) -> torch.Tensor:
        """
        Mask a contiguous span along the diffusion-step dimension (S) of:
            diffusion: [B, S, A, action_dim]
        Used only for critic/pattern_q robustness when explicitly requested.
        """
        prob = self.qpattern_chain_mask_prob
        if prob <= 0.0:
            return diffusion

        # Apply with probability prob
        if torch.rand((), device=diffusion.device).item() > prob:
            return diffusion

        b, s = int(diffusion.shape[0]), int(diffusion.shape[1])
        if s <= 1:
            return diffusion

        # Determine span length range
        min_len = self.qpattern_chain_mask_min_len if self.qpattern_chain_mask_min_len > 0 else 1
        max_len = self.qpattern_chain_mask_max_len if self.qpattern_chain_mask_max_len > 0 else min_len
        max_len = max(min_len, max_len)

        # If keeping ends, avoid masking step 0 and step S-1
        if self.qpattern_chain_mask_keep_ends:
            effective_s = max(0, s - 2)
            if effective_s <= 0:
                return diffusion
            max_len = min(max_len, effective_s)
        else:
            max_len = min(max_len, s)

        # If the available diffusion length is too short for the requested min_len,
        # skip masking (robust no-op instead of crashing torch.randint).
        if max_len <= 0 or max_len < min_len:
            return diffusion

        # Per-sample mask over S
        mask_s = torch.zeros((b, s), device=diffusion.device, dtype=torch.bool)
        for i in range(b):
            span_len = int(torch.randint(min_len, max_len + 1, (1,), device=diffusion.device).item())
            if self.qpattern_chain_mask_keep_ends:
                start_low = 1
                start_high = (s - 1) - span_len
            else:
                start_low = 0
                start_high = s - span_len

            if start_high < start_low:
                continue
            start = int(torch.randint(start_low, start_high + 1, (1,), device=diffusion.device).item())
            mask_s[i, start : start + span_len] = True

        mask = mask_s.view(b, s, 1, 1)  # [B,S,1,1] broadcast over agents/action_dim
        fill_mode = (self.qpattern_chain_mask_fill or "noise").lower()
        if fill_mode == "zero":
            fill = torch.zeros_like(diffusion)
        else:
            fill = torch.randn_like(diffusion)
        return torch.where(mask, fill, diffusion)

    
    def _move_q_functions_to_device(self):
        """Move all Q functions to the same device as the main model"""
        if hasattr(self, 'model') and self.model is not None:
            # Get device from the main model
            device = next(self.model.parameters()).device
            for i in range(self.n_target_q_functions):
                self.q_function[i] = self.q_function[i].to(device)
                self.target_q_functions[i] = self.target_q_functions[i].to(device)
            self.pattern_q_function = self.pattern_q_function.to(device)
            
            # Also move trajectory encoder if it exists
            if hasattr(self, 'trajectory_encoder'):
                self.trajectory_encoder = self.trajectory_encoder.to(device)

    def _extract_individual_actions(self, x):##xat改：我把这个删了，因为每个代理预测自己的动作
        """
        Per-agent actions are already shaped as [batch, n_agents, action_dim].
        """
        return x

    def encode_trajectory(self, trajectory, agent_idx=None):
        """
        统一编码历史轨迹，不包含当前观测
        Args:
            trajectory: [batch, history_horizon, n_agents, action_dim + obs_dim] 历史轨迹
            agent_idx: 如果指定，只返回该智能体的编码
        Returns:
            x: [batch, n_agents, trajectory_latent_dim] 或 [batch, trajectory_latent_dim] (如果指定agent_idx)
        """
        # 按最后一维切分action和obs
        action_dim = self.action_dim
        obs_dim = self.observation_dim
        # trajectory: [batch, history_horizon, n_agents, action_dim + obs_dim]
        actions = trajectory[..., :action_dim]
        obs = trajectory[..., action_dim:action_dim + obs_dim]
        
        # 总是传递所有智能体的数据给get_embeddings
        x = self.trajectory_encoder.get_embeddings(obs, actions)
        
        # 如果指定了agent_idx，只返回该智能体的编码
        if agent_idx is not None:
            x = x[:, agent_idx, :]
        
        return x

    def compute_coordination_features(self, obs, action_noisy, trajectory_cond, t):
        """
        计算协调特征（训练时使用）
        
        Args:
            obs: [batch, n_agents, obs_dim] 当前观测
            action_noisy: [batch, n_agents, action_dim] 带噪声的动作
            trajectory_cond: [batch, n_agents, trajectory_latent_dim] 轨迹条件
            t: [batch] 时间步
            
        Returns:
            fs_real: [batch, n_agents, coordination_dim] 真实协调特征（通过Cross-Attention）
            fs_pred: [batch, n_agents, coordination_dim] 预测协调特征（通过Predictor）
            coord_loss: 协调预测损失
        """
        if self.coordination_dim <= 0:
            return None, None, torch.tensor(0.0, device=obs.device)
        
        # Step 1: 编码每个agent的特征 g(obs, action)
        features = self.feature_encoder(obs, action_noisy)  # [batch, n_agents, coordination_dim]
        
        # Step 2: Cross-Attention聚合（需要被训练）
        fs_real = self.cross_attention(features)  # [batch, n_agents, coordination_dim]
        
        # Step 3: 预测协调特征（只用单个agent的信息）
        fs_pred = self.coordination_predictor(obs, trajectory_cond, action_noisy, t)
        
        # Step 4: 计算预测损失（不detach fs_real，让cross_attention被训练）
        coord_loss = F.mse_loss(fs_pred, fs_real)
        
        return fs_real, fs_pred, coord_loss

    def get_model_output(     ##这个看起来是在预测噪声，但是条件似乎和下面直接预测动作的时候的条件不一样
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        trajectory_condition: torch.Tensor,
        returns: Optional[torch.Tensor] = None,
        env_timestep: Optional[torch.Tensor] = None,
        attention_masks: Optional[torch.Tensor] = None,
        use_dropout: bool = True,
        force_dropout: bool = False,
        current_obs: Optional[torch.Tensor] = None,
        coordination_features: Optional[torch.Tensor] = None,  # 新增：协调特征
    ):
        """Get diffusion model output"""
        model_input = torch.cat([x, trajectory_condition], dim=-1)
        
        # Get model output（新增：传递协调特征）
        if self.returns_condition and returns is not None:
            epsilon_cond = self.model(
                model_input, t, returns=returns, env_timestep=env_timestep,
                attention_masks=attention_masks, use_dropout=False,
                current_obs=current_obs,
                coordination_features=coordination_features,  # 新增
            )
            epsilon = epsilon_cond
        else:
            epsilon = self.model(
                model_input, t, env_timestep=env_timestep,
                attention_masks=attention_masks, use_dropout=use_dropout,
                force_dropout=force_dropout, current_obs=current_obs,
                coordination_features=coordination_features,  # 新增
            )
        
        return epsilon
    
    def conditional_sample(
        self,
        cond: Dict[str, torch.Tensor],
        obs = None,
        returns: Optional[torch.Tensor] = None,
        env_ts: Optional[torch.Tensor] = None,
        attention_masks: Optional[torch.Tensor] = None,
        verbose: bool = False,
        return_diffusion: bool = False,
        agent_idx: Optional[int] = None,  # New parameter for decentralized mode
        enable_grad: bool = False,
        # Only used for critic/pattern_q robustness; default off for no behavior change
        mask_pattern_chain: bool = False,
    ):
        """Sample action latents conditioned on trajectory and current observation"""
        batch_size = cond["history_trajectory"].shape[0]
        # Use context manager to control gradients
        context_manager = torch.enable_grad() if enable_grad else torch.no_grad()
        
        with context_manager:
            if "history_trajectory" in cond:
                # 统一编码历史轨迹，不包含当前观测
                trajectory_conditions = []
                for agent_idx in range(self.n_agents):
                    trajectory_condition = self.encode_trajectory(cond["history_trajectory"], agent_idx=agent_idx)
                    trajectory_conditions.append(trajectory_condition)
                trajectory_condition = torch.stack(trajectory_conditions, dim=1)  # [batch, n_agents, trajectory_latent_dim]
                batch_size = cond["history_trajectory"].shape[0]
            
                shape = (batch_size, self.n_agents, self.action_dim)

            device = trajectory_condition.device
            if self.use_ddim_sample:
                scheduler = self.ddim_noise_scheduler
            else:
                scheduler = self.noise_scheduler
                
            x = torch.randn(shape, device=device)
            
            # Enable gradients for the initial noise if needed
            if enable_grad:
                x.requires_grad_(True)
            
            if return_diffusion:
                diffusion = [x]
                
            timesteps = scheduler.timesteps
            
            progress = utils.Progress(len(timesteps)) if verbose else utils.Silent()
            for t in timesteps:
                ts = torch.full((batch_size,), t, device=device, dtype=torch.long)
                
                # 新增：推理时使用预测的协调特征
                coordination_features = None
                if self.coordination_dim > 0 and obs is not None:
                    # 推理时只能用预测器（没有其他agent的信息）
                    coordination_features = self.coordination_predictor(
                        obs, trajectory_condition, x, ts
                    )
                
                model_output = self.get_model_output(
                    x, ts, trajectory_condition, returns, env_ts, attention_masks, 
                    current_obs=obs,
                    coordination_features=coordination_features,  # 新增
                )
                
                x = scheduler.step(model_output, t, x).prev_sample
                
                progress.update({"t": t})
                if return_diffusion:
                    diffusion.append(x)
                    
            progress.close()
            # Per-agent actions
            actions = x
            
            if return_diffusion:
                diffusion = torch.stack(diffusion, dim=1)
                diffusion_for_pattern = diffusion
                # Only mask for critic/pattern_q robustness during training when explicitly requested
                if bool(mask_pattern_chain) and self.training:
                    diffusion_for_pattern = self._maybe_mask_action_diffusion_chain(diffusion_for_pattern)
                # Process each agent separately through pattern encoder
                pattern_latents_list = []
                for agent_idx in range(self.n_agents):
                    agent_diffusion = diffusion_for_pattern[:, :, agent_idx, :]  # [batch, seq, action_dim]
                    agent_pattern_latent = self.pattern_encoder(agent_diffusion)  # [batch, latent_dim]
                    pattern_latents_list.append(agent_pattern_latent)
                
                # Stack to get [batch, n_agents, latent_dim]
                pattern_latents = torch.stack(pattern_latents_list, dim=1)
                return actions, pattern_latents, trajectory_condition
            else:
                return actions
    
    def p_losses(
        self,
        x_start: torch.Tensor,
        trajectory_condition: torch.Tensor,
        t: torch.Tensor,
        returns: Optional[torch.Tensor] = None,
        env_ts: Optional[torch.Tensor] = None,
        attention_masks: Optional[torch.Tensor] = None,
        current_obs: Optional[torch.Tensor] = None,
    ):
        """Compute diffusion losses（带协调机制）"""
        # x_start are per-agent actions: [batch, n_agents, action_dim]
        noise = torch.randn_like(x_start)
        
        x_noisy = self.noise_scheduler.add_noise(x_start, noise, t)
        x_noisy = self.data_encoder(x_noisy)
        
        # 新增：计算协调特征
        coord_loss = torch.tensor(0.0, device=x_start.device)
        coordination_features = None
        if self.coordination_dim > 0 and current_obs is not None:
            fs_real, fs_pred, coord_loss = self.compute_coordination_features(
                current_obs, x_noisy, trajectory_condition, t
            )
            # 使用预测的协调特征（保持训练-推理一致）
            coordination_features = fs_pred
        
        epsilon = self.get_model_output(
            x_noisy, t, trajectory_condition, returns, env_ts, attention_masks, 
            current_obs=current_obs,
            coordination_features=coordination_features,  # 新增
        )
        
        if not self.predict_epsilon:
            epsilon = self.data_encoder(epsilon)
            
        assert noise.shape == epsilon.shape

        if self.predict_epsilon:
            diffusion_loss = F.mse_loss(epsilon, noise)
        else:
            diffusion_loss = F.mse_loss(epsilon, x_start)
        
        info = {
            "diffusion_loss": diffusion_loss.item(),
            "coord_loss": coord_loss.item() if torch.is_tensor(coord_loss) else coord_loss,
        }
            
        return diffusion_loss, coord_loss, info

    
    def behavioral_cloning_loss(self, obs, actions, trajectory_condition, current_obs=None, returns_label=None):
        """Behavioral cloning loss to stay close to data distribution（带协调机制）
        
        ONLY imitates high-quality data (returns_label == 1.0).
        Low-quality data is skipped to avoid learning bad behaviors.
        """
        batch_size = actions.shape[0]
        device = actions.device
        
        # Filter: only use high-quality data (returns_label == 1.0)
        if returns_label is not None:
            # Create mask for high-quality samples (returns_label == 1.0)
            high_quality_mask = (returns_label.squeeze() == 1.0)
            
            # If no high-quality samples in this batch, return zero loss
            if high_quality_mask.sum() == 0:
                return torch.tensor(0.0, device=device, requires_grad=True), torch.tensor(0.0, device=device)
            
            # Filter tensors to keep only high-quality samples
            actions = actions[high_quality_mask]
            trajectory_condition = trajectory_condition[high_quality_mask]
            if current_obs is not None:
                current_obs = current_obs[high_quality_mask]
            batch_size = actions.shape[0]
        
        target_actions = actions

        # Always use high-quality condition (1.0) for BC
        condition_returns = torch.ones((batch_size, 1), device=device)

        # Enable gradients for BC loss
        with torch.enable_grad():
            shape = (batch_size, self.n_agents, self.action_dim)

            if self.use_ddim_sample:
                scheduler = self.ddim_noise_scheduler
            else:
                scheduler = self.noise_scheduler
                
            x = torch.randn(shape, device=device)
            timesteps = scheduler.timesteps
            
            # 新增：累积协调损失
            total_coord_loss = torch.tensor(0.0, device=device)
            
            for t in timesteps:
                ts = torch.full((batch_size,), t, device=device, dtype=torch.long)
                
                # 新增：计算协调特征
                coordination_features = None
                if self.coordination_dim > 0 and current_obs is not None:
                    fs_real, fs_pred, coord_loss = self.compute_coordination_features(
                        current_obs, x, trajectory_condition, ts
                    )
                    total_coord_loss = total_coord_loss + coord_loss
                    coordination_features = fs_pred  # 使用预测的协调特征
                
                model_output = self.get_model_output(
                    x, ts, trajectory_condition, condition_returns, None, None, 
                    current_obs=current_obs,
                    coordination_features=coordination_features,  # 新增
                )
                x = scheduler.step(model_output, t, x).prev_sample
            generated_actions = x
            
        # 计算 BC 损失
        if self.discrete_action:
            # 对于离散动作，使用交叉熵损失（更适合分类任务）
            # generated_actions: [batch, n_agents, action_dim] 当作 logits
            # target_actions: [batch, n_agents, action_dim] one-hot
            bc_loss = F.cross_entropy(
                generated_actions.reshape(-1, self.action_dim),  # [batch*n_agents, action_dim]
                target_actions.argmax(dim=-1).reshape(-1)        # [batch*n_agents] 目标动作索引
            )
        else:
            # 连续动作使用 MSE 损失
            bc_loss = F.mse_loss(generated_actions, target_actions)
        
        # 计算平均协调损失
        avg_coord_loss = total_coord_loss / len(timesteps) if len(timesteps) > 0 else total_coord_loss
        
        return bc_loss, avg_coord_loss
 
    
    def compute_cfcql_conservative_penalty(self, obs, actions, trajectory_conditions):
        """
        计算 CFCQL 保守项惩罚
        
        Args:
            obs: [batch, n_agents, obs_dim] 当前观测
            actions: [batch, n_agents, action_dim] 数据集中的动作
            trajectory_conditions: [batch, n_agents, trajectory_latent_dim] 轨迹条件
            
        Returns:
            conservative_penalty: CFCQL 保守项损失
            info: 包含详细信息的字典
        """
        batch_size = obs.shape[0]
        device = obs.device
        
        # 1. 计算数据集动作的 Q 值（真实动作）
        obs_flat = obs.view(batch_size, -1)
        actions_flat = actions.view(batch_size, -1)
        trajectory_flat = trajectory_conditions.view(batch_size, -1)
        
        q_input_real = torch.cat([obs_flat, actions_flat, trajectory_flat], dim=-1)
        q_real = [self.q_function[i](q_input_real) for i in range(self.n_target_q_functions)]
        q_real = torch.stack(q_real, dim=0).mean(0)  # [batch, 1]
        
        if self.use_counterfactual:
            # 2. 反事实（Counterfactual）OOD 动作采样
            # 对每个智能体，随机采样其动作，保持其他智能体动作不变
            
            ood_q_values = []
            
            for agent_idx in range(self.n_agents):
                # 为当前智能体生成随机动作
                if self.discrete_action:
                    # 离散动作：生成随机 one-hot 向量
                    random_action_indices = torch.randint(
                        0, self.action_dim, 
                        (batch_size * self.num_cfcql_samples,), 
                        device=device
                    )
                    random_actions = F.one_hot(random_action_indices, self.action_dim).float()
                else:
                    # 连续动作：uniform 采样
                    random_actions = torch.FloatTensor(
                        batch_size * self.num_cfcql_samples,
                        self.action_dim
                    ).uniform_(-1, 1).to(device)  # [batch*num_samples, action_dim]
                
                # 构建反事实动作：复制所有智能体的原始动作，只替换当前智能体
                cf_actions = actions.unsqueeze(1).repeat(
                    1, self.num_cfcql_samples, 1, 1
                )  # [batch, num_samples, n_agents, action_dim]
                
                # 替换当前智能体的动作为随机采样的动作
                cf_actions[:, :, agent_idx, :] = random_actions.view(
                    batch_size, self.num_cfcql_samples, self.action_dim
                )
                
                # 展平以进行 Q 值计算
                cf_actions_flat = cf_actions.view(
                    batch_size * self.num_cfcql_samples, 
                    self.n_agents * self.action_dim
                )
                
                # 复制观测和轨迹条件
                obs_flat_expanded = obs_flat.unsqueeze(1).repeat(
                    1, self.num_cfcql_samples, 1
                ).view(batch_size * self.num_cfcql_samples, -1)
                
                trajectory_flat_expanded = trajectory_flat.unsqueeze(1).repeat(
                    1, self.num_cfcql_samples, 1
                ).view(batch_size * self.num_cfcql_samples, -1)
                
                # 计算 Q 值
                q_input_cf = torch.cat([
                    obs_flat_expanded, 
                    cf_actions_flat, 
                    trajectory_flat_expanded
                ], dim=-1)
                
                q_cf = [self.q_function[i](q_input_cf) for i in range(self.n_target_q_functions)]
                q_cf = torch.stack(q_cf, dim=0).mean(0)  # [batch*num_samples, 1]
                q_cf = q_cf.view(batch_size, self.num_cfcql_samples, 1)
                
                ood_q_values.append(q_cf)
            
            # 对所有智能体的 OOD Q 值取平均
            ood_q_values = torch.stack(ood_q_values, dim=0)  # [n_agents, batch, num_samples, 1]
            
            # 使用 LogSumExp 进行聚合（CFCQL 的核心）
            ood_q_logsumexp = torch.logsumexp(
                ood_q_values / self.cfcql_lse_temp, 
                dim=2
            ) * self.cfcql_lse_temp  # [n_agents, batch, 1]
            
            # 对所有智能体取平均
            ood_q_logsumexp = ood_q_logsumexp.mean(0)  # [batch, 1]
            
        else:
            # 3. 标准 OOD 动作采样（所有智能体同时随机）
            if self.discrete_action:
                # 离散动作：生成随机 one-hot 向量
                random_action_indices = torch.randint(
                    0, self.action_dim,
                    (batch_size * self.num_cfcql_samples, self.n_agents),
                    device=device
                )
                random_actions = F.one_hot(random_action_indices, self.action_dim).float()
            else:
                # 连续动作：uniform 采样
                random_actions = torch.FloatTensor(
                    batch_size * self.num_cfcql_samples,
                    self.n_agents,
                    self.action_dim
                ).uniform_(-1, 1).to(device)  # [batch*num_samples, n_agents, action_dim]
            
            random_actions_flat = random_actions.view(
                batch_size * self.num_cfcql_samples,
                self.n_agents * self.action_dim
            )
            
            # 复制观测和轨迹条件
            obs_flat_expanded = obs_flat.unsqueeze(1).repeat(
                1, self.num_cfcql_samples, 1
            ).view(batch_size * self.num_cfcql_samples, -1)
            
            trajectory_flat_expanded = trajectory_flat.unsqueeze(1).repeat(
                1, self.num_cfcql_samples, 1
            ).view(batch_size * self.num_cfcql_samples, -1)
            
            # 计算 Q 值
            q_input_ood = torch.cat([
                obs_flat_expanded,
                random_actions_flat,
                trajectory_flat_expanded
            ], dim=-1)
            
            q_ood = [self.q_function[i](q_input_ood) for i in range(self.n_target_q_functions)]
            q_ood = torch.stack(q_ood, dim=0).mean(0)  # [batch*num_samples, 1]
            q_ood = q_ood.view(batch_size, self.num_cfcql_samples, 1)
            
            # 使用 LogSumExp 进行聚合
            ood_q_logsumexp = torch.logsumexp(
                q_ood / self.cfcql_lse_temp,
                dim=1
            ) * self.cfcql_lse_temp  # [batch, 1]
        
        # 4. 计算保守项：OOD Q 值 - 真实 Q 值
        conservative_penalty = (ood_q_logsumexp - q_real).mean()
        
        # 5. 返回信息
        info = {
            'cfcql_penalty': conservative_penalty.item(),
            'q_real_mean': q_real.mean().item(),
            'q_ood_mean': ood_q_logsumexp.mean().item(),
        }
        
        return conservative_penalty, info

    def q_learning_loss(self, obs, actions, rewards, next_obs, next_actions, dones, trajectory_conditions, history_trajectory=None):

        
        batch_size = obs.shape[0]
        device = obs.device

        obs_last = obs
        actions_last = actions
        next_obs_last = next_obs
        next_actions_last = next_actions
        rewards_last = rewards
        dones_last = dones

        # Use all agents data directly
        obs_flat = obs_last.view(batch_size, -1)
        actions_flat = actions_last.view(batch_size, -1)
        next_obs_flat = next_obs_last.view(batch_size, -1)
        next_actions_flat = next_actions_last.view(batch_size, -1)
        trajectory_flat = trajectory_conditions.view(batch_size, -1)

        # Compute current Q-values (with trajectory encoding)
        q_input = torch.cat([obs_flat, actions_flat, trajectory_flat], dim=-1)
        q_current = [self.q_function[i](q_input) for i in range(self.n_target_q_functions)]
        
        # Compute target Q-values
        with torch.no_grad():
            if history_trajectory is not None and self.history_horizon > 0:
                current_step = torch.cat([obs_last, actions_last], dim=-1).unsqueeze(1)
                if history_trajectory.shape[1] >= self.history_horizon:
                    updated_history = torch.cat([history_trajectory[:, 1:, :, :], current_step], dim=1)
                else:
                    updated_history = torch.cat([history_trajectory, current_step], dim=1)
                next_trajectory_conditions = self.encode_trajectory(updated_history)
                next_trajectory_flat = next_trajectory_conditions.view(batch_size, -1)
            else:
                next_trajectory_flat = trajectory_flat
            
            next_q_input = torch.cat([next_obs_flat, next_actions_flat, next_trajectory_flat], dim=-1)
            next_q = [self.target_q_functions[i](next_q_input).detach() for i in range(self.n_target_q_functions)]
            q_nexts = torch.stack(next_q, dim=0)
            q_mean = q_nexts.mean(dim=0)
            q_std = q_nexts.std(dim=0)
            
            if self.use_lcb:
                effective_beta = self.beta * 0.05 if self.q_pretraining_mode else self.beta
                next_q_value = q_mean - effective_beta * q_std
            else:
                next_q_value = q_mean
            
            # Removed clamping for next_q_value to allow natural learning
            
            reward_scalar = rewards_last.view(batch_size, -1).mean(dim=-1, keepdim=True)
            # Removed clamping for reward_scalar to allow natural learning
            done_scalar = dones_last.view(batch_size, -1).any(dim=-1, keepdim=True)
            target_q = reward_scalar + self.discount * next_q_value * (1 - done_scalar.float())
            # Removed clamping for target_q to allow natural learning
        
        # Standard TD loss
        q_loss = [F.mse_loss(q_current[i], target_q) for i in range(self.n_target_q_functions)]
        q_loss = sum(q_loss) / self.n_target_q_functions
        
        # Add CFCQL conservative penalty (enabled in both pretraining and main training)
        if self.use_cfcql:
            conservative_penalty, cfcql_info = self.compute_cfcql_conservative_penalty(
                obs_last, actions_last, trajectory_conditions
            )
            # Use full CFCQL alpha even during pretraining to prevent Q overestimation
            q_loss = q_loss + self.cfcql_alpha * conservative_penalty
        
        return q_loss
    
        
    def pattern_q_learning_loss(self, obs, rewards, dones, history_trajectory, returns_label=None):
        """Pattern Q-learning loss for value function training"""
        
        batch_size = obs.shape[0]
        device = obs.device
        cond = {"history_trajectory": history_trajectory}

        # Use actual returns_label from data (no conditional sampling bias)
        # This allows Q-function to learn from all trajectories with their true labels
        condition_returns = returns_label if returns_label is not None else torch.ones((batch_size, 1), device=device)

        # Encode trajectory for each agent and average the conditions
        obs_last = obs
        rewards_last = rewards
        dones_last = dones

        obs_flat = obs_last.view(batch_size, -1)
        actions, pattern_latents, trajectory_conditions = self.conditional_sample(
            cond,
            obs=obs_last,
            returns=condition_returns,
            return_diffusion=True,
            verbose=False,
            # Apply diffusion-chain span masking ONLY for critic/pattern_q robustness
            mask_pattern_chain=True,
        )
        
        # 对于离散动作，将 logits 转换为 one-hot 以匹配 Q 函数的训练分布
        if self.discrete_action:
            # argmax 确定性取概率最大的动作，转为 one-hot
            with torch.no_grad():
                action_indices = actions.argmax(dim=-1)  # [batch, n_agents]
                actions = F.one_hot(action_indices, self.action_dim).float()
        
        actions_flat = actions.view(batch_size, -1)
        pattern_latents_flat = pattern_latents.view(batch_size, -1).detach()

        trajectory_conditions = trajectory_conditions.view(batch_size, -1).detach()
        q_input = torch.cat([obs_flat, actions_flat, trajectory_conditions], dim=-1)
        pattern_q_input = torch.cat([obs_flat, pattern_latents_flat, trajectory_conditions], dim=-1)

        q_current = self.pattern_q_function(pattern_q_input)
        q_label = [self.q_function[i](q_input).detach() for i in range(self.n_target_q_functions)]
        q_label = torch.stack(q_label, dim=0)
        q_label = q_label.mean(dim=0) - self.beta * q_label.std(dim=0)
        q_loss = F.mse_loss(q_current, q_label)
        return q_loss
        

    def policy_optimization_loss(self, obs, actions, history_trajectory, agent_idx=None, returns_label=None):
        """Policy optimization loss: maximize Q(s, π(s)) + diversity loss"""
        
        batch_size = obs.shape[0]
        device = obs.device
        
        # Always use high-quality condition (1.0) for policy optimization
        # This ensures training is consistent with inference (which also uses 1.0)
        condition_returns = torch.ones((batch_size,1),device=device)
        
        # In decentralized mode, compute loss for each agent separately
        if self.decentralized:
            cond = {"history_trajectory": history_trajectory}

            if self.use_pattern_q_for_policy:
                # Current method: Use pattern_q_function
                # Enable gradients for policy optimization
                agent_actions, pattern_latents, trajectory_conditions = self.conditional_sample(
                    cond, obs=obs, returns=condition_returns, return_diffusion=True, enable_grad=True
                )

                policy_actions = agent_actions
                policy_actions_latents = pattern_latents

                # Flatten for Q-function input  
                obs_flat = obs.view(batch_size, -1)
                pattern_latents_flat = policy_actions_latents.view(batch_size, -1)
                trajectory_condition_flat = trajectory_conditions.view(batch_size, -1).detach()
                
                # Compute current Q-values using pattern_q_function
                pattern_q_input = torch.cat([obs_flat, pattern_latents_flat, trajectory_condition_flat], dim=1)
                pattern_q_value = self.pattern_q_function(pattern_q_input)
                
                # Clamp Q-values to prevent gradient explosion
                pattern_q_value = torch.clamp(pattern_q_value, -10, 20)
                
                policy_loss = -pattern_q_value.mean() + 1e-8
            
            else:
                # Ablation method: Use pretrained q_function directly
                # Enable gradients for policy optimization
                agent_actions = self.conditional_sample(
                    cond, obs=obs, returns=condition_returns, return_diffusion=False, enable_grad=True
                )
                
                # Manually encode trajectory conditions
                trajectory_conditions_list = []
                for idx in range(self.n_agents):
                    traj_cond = self.encode_trajectory(cond["history_trajectory"], agent_idx=idx)
                    trajectory_conditions_list.append(traj_cond)
                trajectory_conditions = torch.stack(trajectory_conditions_list, dim=1)

                policy_actions = agent_actions

                # Flatten for Q-function input
                obs_flat = obs.view(batch_size, -1)
                actions_flat = policy_actions.view(batch_size, -1)
                trajectory_condition_flat = trajectory_conditions.view(batch_size, -1).detach()
                
                # Compute Q-values using pretrained q_function (ensemble average)
                q_input = torch.cat([obs_flat, actions_flat, trajectory_condition_flat], dim=-1)
                q_values = [self.q_function[i](q_input) for i in range(self.n_target_q_functions)]
                q_values_stack = torch.stack(q_values, dim=0)  # [n_q, batch, 1]
                
                # Use mean of Q functions (or optionally LCB)
                q_mean = q_values_stack.mean(dim=0)  # [batch, 1]
                
                # Clamp Q-values to prevent gradient explosion
                q_value = torch.clamp(q_mean, -10, 20)
                
                policy_loss = -q_value.mean() + 1e-8

        return policy_loss

    def loss(
        self,
        x: torch.Tensor,  # Full trajectory
        actions: torch.Tensor,  # Actions only
        history_trajectory: torch.Tensor,  # Historical trajectory
        cond: Dict[str, torch.Tensor],
        observations: Optional[torch.Tensor] = None,  # Observations only
        rewards: Optional[torch.Tensor] = None,
        next_observations: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
        returns: Optional[torch.Tensor] = None,
        returns_label: Optional[torch.Tensor] = None,  
        env_ts: Optional[torch.Tensor] = None,
        attention_masks: Optional[torch.Tensor] = None,
        agent_idx: Optional[int] = None,  # New parameter for decentralized training
        loss_masks: Optional[torch.Tensor] = None,  # 保持兼容性，但不使用
        **kwargs,
    ):
        """Compute total offline RL loss"""
        
        batch_size = len(x)
        actions = actions[:, -1, :, :].squeeze(1)  # [batch, n_agents, action_dim]
        observations = observations[:, -1, :, :].squeeze(1)  # [batch, n_agents, obs_dim]
        
        # Per-agent supervision target
        per_agent_actions = actions  # [batch, n_agents, action_dim]
        
        # Encode historical trajectory for conditioning
        trajectory_conditions = []
        for agent_idx in range(self.n_agents):
            trajectory_condition = self.encode_trajectory(history_trajectory, agent_idx=agent_idx)
            trajectory_conditions.append(trajectory_condition)
        trajectory_condition = torch.stack(trajectory_conditions, dim=1).view(batch_size, self.n_agents, -1)

        # Use returns_label for conditioning if available, otherwise use returns
        condition_returns = returns_label if returns_label is not None else returns

        # 预训练和主训练都计算扩散损失（随机时间步采样 + 加噪 + 预测噪声）
            t = torch.randint(
                0, self.noise_scheduler.config.num_train_timesteps,
                (batch_size,), device=x.device,
            ).long()
            diffusion_loss, coord_loss_p, p_info = self.p_losses(
                per_agent_actions, trajectory_condition, t,
                condition_returns, env_ts, attention_masks, current_obs=observations,
            )

        # Initialize total loss and coord loss
        total_loss = diffusion_loss  # 修复：应该加上 diffusion_loss（主训练时为0）
        total_coord_loss = coord_loss_p
        info = {
            "diffusion_loss": diffusion_loss.item() if torch.is_tensor(diffusion_loss) else diffusion_loss,
        }
        
        if self.use_behavior_cloning:
            # Per-agent BC loss only (with conditional sampling)
            # 修改：behavioral_cloning_loss 现在返回两个值（bc_loss, coord_loss）
            bc_loss, coord_loss_bc = self.behavioral_cloning_loss(
                observations, actions, trajectory_condition, 
                current_obs=observations, returns_label=returns_label
            )
            total_loss += self.bc_weight * bc_loss
            total_coord_loss = total_coord_loss + coord_loss_bc
            info["bc_loss"] = bc_loss.item() if torch.is_tensor(bc_loss) else bc_loss
        
        # 新增：加入协调损失
        if self.coordination_dim > 0:
            total_loss += self.coord_weight * total_coord_loss
            info["coord_loss"] = total_coord_loss.item() if torch.is_tensor(total_coord_loss) else total_coord_loss

        return total_loss, info
    
    def update_target_network(self, tau: float = 0.005):
        """Soft update of target Q-network"""
        for i in range(self.n_target_q_functions):
            for target_param, param in zip(self.target_q_functions[i].parameters(), self.q_function[i].parameters()):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    # Removed update_target_network_simple - using unified target network update
    
    def get_action(self, obs, history_trajectory=None, deterministic=False, agent_idx=None, returns=None):
        """Get action from current policy
        
        Args:
            obs: [batch_size, n_agents, obs_dim] (centralized) or [batch_size, obs_dim] (decentralized)
            history_trajectory: Historical trajectory for conditioning  
            deterministic: Whether to use deterministic sampling
            agent_idx: If provided, only return action for this agent (decentralized execution)
            returns: [batch_size, 1] return values for conditioning (optional)
        """
        with torch.no_grad():
            batch_size = obs.shape[0]
            device = obs.device
            cond = {"history_trajectory": history_trajectory}
            actions = self.conditional_sample(cond, obs, returns=returns, verbose=False)
            return actions

    
    def forward(self, cond, *args, **kwargs):
        """Generate actions using the complete pipeline"""
        return self.conditional_sample(cond, *args, **kwargs)
    
    def set_ddim_scheduler(self, n_ddim_steps: int = 15):
        """Set DDIM scheduler for faster sampling"""
        self.ddim_noise_scheduler = DDIMScheduler(
            num_train_timesteps=self.n_timesteps,
            clip_sample=True,
            prediction_type="epsilon",
            beta_schedule="squaredcos_cap_v2",
        )
        self.ddim_noise_scheduler.set_timesteps(n_ddim_steps)
        self.use_ddim_sample = True


    def compute_q_loss(self, x, actions, history_trajectory, cond, observations=None, 
                      rewards=None, next_observations=None, next_actions=None, dones=None, returns=None, 
                      env_ts=None, attention_masks=None, **kwargs):
        """Compute Q-learning loss for all agents together (centralized) - with trajectory encoding and CFCQL"""
        
        batch_size = len(x)
        obs_last = observations[:, -1]  # [batch, n_agents, obs_dim]

        # Q-learning loss if we have next states and rewards
        q_loss = torch.tensor(0.0, device=x.device)
        info = {}
        
        if next_observations is not None and rewards is not None and dones is not None:
            next_obs_last = next_observations[:, -1]
            rewards_last = rewards[:, -1]  # [batch, n_agents, 1]
            dones_last = dones[:, -1]  # [batch, n_agents, 1]
            actions_last = actions[:, -1]  # [batch, n_agents, action_dim]
            next_actions = next_actions[:, -1]  # [batch, n_agents, action_dim]
            
            # Get trajectory conditions from VAE encoder
            trajectory_conditions = self.encode_trajectory(history_trajectory)  # [batch, n_agents, trajectory_latent_dim]
            
            # Compute unified Q-learning loss with CFCQL
            # 🔥 Pass history_trajectory for proper next-state trajectory encoding
            q_loss = self.q_learning_loss(
                obs_last, actions_last, rewards_last, next_obs_last, next_actions, dones_last, 
                trajectory_conditions, history_trajectory=history_trajectory
            )
            
            # Individual per-agent joint-action Q-loss removed
            
            info["q_loss"] = q_loss.item() if torch.is_tensor(q_loss) else q_loss
            
            # Add CFCQL statistics
            if self.use_cfcql:
                with torch.no_grad():
                    _, cfcql_info = self.compute_cfcql_conservative_penalty(
                        obs_last, actions_last, trajectory_conditions
                    )
                    info.update(cfcql_info)
        else:
            info["q_loss"] = 0.0
        
        return q_loss, info

    def compute_pattern_q_loss(self, x, rewards, dones, history_trajectory, cond, observations=None, returns_label=None, **kwargs):
        """Compute pattern Q-learning loss for all agents together (centralized)"""
        rewards = rewards[:, -1]  # [batch, n_agents, 1]
        dones = dones[:, -1]  # [batch, n_agents, 1]
        observations = observations[:, -1]  # [batch, n_agents, obs_dim]
        # Compute pattern Q-learning loss for all agents (centralized, with conditional sampling)
        pattern_q_loss = self.pattern_q_learning_loss(
            observations, rewards, dones, history_trajectory, returns_label=returns_label
        )
        
        # [DEBUG] Print loss value
        if torch.rand(1).item() < 0.01:
             print(f"[DEBUG] raw pattern_q_loss: {pattern_q_loss.item()}")

        info = {}
        info["pattern_q_loss"] = pattern_q_loss.item() if torch.is_tensor(pattern_q_loss) else pattern_q_loss
        return pattern_q_loss, info

    def compute_policy_loss(self, x, actions, history_trajectory, cond, observations=None, 
                           rewards=None, next_observations=None, dones=None, returns=None, 
                           returns_label=None, env_ts=None, attention_masks=None, **kwargs):
        """Compute policy optimization loss for all agents together (centralized)"""
        
        batch_size = len(x)
    
        # Extract last timestep data (not t0)
        if len(observations.shape) == 4:  # [batch, horizon, n_agents, obs_dim]
            obs_last = observations[:, -1]  # [batch, n_agents, obs_dim]
        else:
            obs_last = observations
        
        # Policy optimization loss
        info = {}
        
        actions_last = actions[:, -1]  # [batch, n_agents, action_dim]

        # Compute policy optimization loss for all agents (centralized, with conditional sampling)
        policy_loss = self.policy_optimization_loss(obs_last, actions_last, history_trajectory, returns_label=returns_label)
        info["policy_loss"] = policy_loss.item() if torch.is_tensor(policy_loss) else policy_loss
        
        return self.policy_weight * policy_loss, info

    def compute_q_and_policy_losses(self, x, actions, history_trajectory, cond, observations=None, 
                                   rewards=None, next_observations=None, dones=None, returns=None, 
                                   returns_label=None, env_ts=None, attention_masks=None, **kwargs):
        """Compute Q-learning and policy optimization losses for all agents together (centralized)"""
        
        # [DEBUG] Print flag status occasionally (e.g. based on random chance to avoid spam)
        if torch.rand(1).item() < 0.01:
            print(f"[DEBUG] use_pattern_q_for_policy: {self.use_pattern_q_for_policy}")

        # Compute pattern_q loss only if using pattern_q for policy optimization
        if self.use_pattern_q_for_policy:
            pattern_q_loss_weighted, pattern_q_info = self.compute_pattern_q_loss(
                x, rewards, dones, history_trajectory, cond, observations, 
                returns_label=returns_label, **kwargs
            )
        else:
            # Skip pattern_q training in ablation mode
            pattern_q_loss_weighted = torch.tensor(0.0, device=x.device)
            pattern_q_info = {"pattern_q_loss": 0.0}
        
        # Compute policy loss
        policy_loss_weighted, policy_info = self.compute_policy_loss(
            x, actions, history_trajectory, cond, observations,
            rewards, next_observations, dones, returns, returns_label,
            env_ts, attention_masks, **kwargs
        )
        
        # Combine info
        info = {**pattern_q_info, **policy_info}
        return pattern_q_loss_weighted, policy_loss_weighted, info

    def to(self, device):
        """Move model to device and ensure all Q functions are also moved"""
        # Call parent class to method first
        super().to(device)
        
        # Move all Q functions to the same device
        for i in range(self.n_target_q_functions):
            self.q_function[i] = self.q_function[i].to(device)
            self.target_q_functions[i] = self.target_q_functions[i].to(device)
        self.pattern_q_function = self.pattern_q_function.to(device)
        
        # Also move trajectory encoder if it exists
        if hasattr(self, 'trajectory_encoder'):
            self.trajectory_encoder = self.trajectory_encoder.to(device)
            
        return self
