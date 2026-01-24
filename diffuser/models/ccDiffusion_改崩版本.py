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
from diffuser.models.backbone import TrajectoryEncoder, PatternEncoder, VAETrajectoryEncoder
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
        
        # Trajectory encoder for conditioning
        # For trajectory encoding, always use the full action space dimension
        # even for discrete actions, since we'll handle the conversion inside
        # In training, we always pass full trajectory with all agents, so use centralized input_dim
        # self.trajectory_encoder = TrajectoryEncoder(
        #     observation_dim=observation_dim,
        #     action_dim=action_dim,  # Always use full action space
        #     history_horizon=max(history_horizon, 1),
        #     n_agents=n_agents,
        #     hidden_dim=hidden_dim,
        #     latent_dim=trajectory_latent_dim,
        #     decentralized=False,  # Always use centralized mode for training
        #     # Sequence model parameters
        #     sequence_model=kwargs.get('trajectory_sequence_model', 'transformer'),
        #     num_layers=kwargs.get('trajectory_num_layers', 2),
        #     num_heads=kwargs.get('trajectory_num_heads', 8),
        #     dropout=kwargs.get('trajectory_dropout', 0.1),
        # )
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
        
        # Store discrete_action flag for proper action handling
        self.discrete_action = kwargs.get('discrete_action', False)
        
        # Use the provided diffusion backbone model
        self.model = model
        
        # Set returns_condition on the backbone model
        if hasattr(self.model, 'returns_condition'):
            self.model.returns_condition = returns_condition
        
        # Calculate proper input dimensions for Q-function
        # Q-function always sees all agents' data for proper value evaluation
        # even in decentralized execution mode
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

    
    def _move_q_functions_to_device(self):
        """Move all Q functions to the same device as the main model"""
        if hasattr(self, 'model') and self.model is not None:
            # Get device from the main model
            device = next(self.model.parameters()).device
            for i in range(self.n_target_q_functions):
                self.q_function[i] = self.q_function[i].to(device)
                self.target_q_functions[i] = self.target_q_functions[i].to(device)
            self.pattern_q_function = self.pattern_q_function.to(device)
            
            # 不冻结Q函数参数，保持梯度传播，但通过训练器控制是否更新
            # Q函数参数保持 requires_grad=True，让梯度能够传播到扩散模型
            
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
    ):
        """Get diffusion model output"""
        
        # Concatenate latents with trajectory condition
        # x: [batch, n_agents, action_dim]
        # trajectory_condition: [batch, n_agents, trajectory_latent_dim]
        # model_input: [batch, n_agents, action_dim + trajectory_latent_dim]
        model_input = torch.cat([x, trajectory_condition], dim=-1)
        
        # Get model output
        if self.returns_condition and returns is not None:
            epsilon_cond = self.model(
                model_input, t, returns=returns, env_timestep=env_timestep,
                attention_masks=attention_masks, use_dropout=False,
                current_obs=current_obs,
            )
            epsilon = epsilon_cond
            # epsilon_uncond = self.model(
            #     model_input, t, returns=returns, env_timestep=env_timestep,
            #     attention_masks=attention_masks, force_dropout=True,
            #     current_obs=current_obs,
            # )
            # epsilon = epsilon_uncond + self.condition_guidance_w * (
            #     epsilon_cond - epsilon_uncond
            # )
        else:
            epsilon = self.model(
                model_input, t, env_timestep=env_timestep,
                attention_masks=attention_masks, use_dropout=use_dropout,
                force_dropout=force_dropout, current_obs=current_obs,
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
        return_stepwise_actions: bool = False,  # 新增：是否返回每一步的动作
        agent_idx: Optional[int] = None,  # New parameter for decentralized mode
        enable_grad: bool = False,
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
            
            if return_stepwise_actions:
                stepwise_actions = [x]  # 记录每一步的动作
                
            timesteps = scheduler.timesteps
            
            progress = utils.Progress(len(timesteps)) if verbose else utils.Silent()
            for t in timesteps:
                ts = torch.full((batch_size,), t, device=device, dtype=torch.long)
                model_output = self.get_model_output(
                    x, ts, trajectory_condition, returns, env_ts, attention_masks, current_obs=obs
                )
                
                x = scheduler.step(model_output, t, x).prev_sample
                
                progress.update({"t": t})
                if return_diffusion:
                    diffusion.append(x)
                
                if return_stepwise_actions:
                    stepwise_actions.append(x)  # 记录每一步的动作
                    
            progress.close()
            # Per-agent actions
            actions = x
            
            if return_diffusion and return_stepwise_actions:
                diffusion = torch.stack(diffusion, dim=1)
                stepwise_actions = torch.stack(stepwise_actions, dim=1)
                
                # Process each agent separately through pattern encoder
                pattern_latents_list = []
                for agent_idx in range(self.n_agents):
                    agent_diffusion = diffusion[:, :, agent_idx, :]  # [batch, seq, action_dim]
                    agent_pattern_latent = self.pattern_encoder(agent_diffusion)  # [batch, latent_dim]
                    pattern_latents_list.append(agent_pattern_latent)
                
                # Stack to get [batch, n_agents, latent_dim]
                pattern_latents = torch.stack(pattern_latents_list, dim=1)
                return actions, pattern_latents, trajectory_condition, stepwise_actions
            elif return_diffusion:
                diffusion = torch.stack(diffusion, dim=1)
                # Process each agent separately through pattern encoder
                pattern_latents_list = []
                for agent_idx in range(self.n_agents):
                    agent_diffusion = diffusion[:, :, agent_idx, :]  # [batch, seq, action_dim]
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
        """Compute diffusion losses"""
        # x_start are per-agent actions: [batch, n_agents, action_dim]
        noise = torch.randn_like(x_start)
        
        x_noisy = self.noise_scheduler.add_noise(x_start, noise, t)
        x_noisy = self.data_encoder(x_noisy)
        
        epsilon = self.get_model_output(
            x_noisy, t, trajectory_condition, returns, env_ts, attention_masks, current_obs=current_obs
        )
        
        if not self.predict_epsilon:
            epsilon = self.data_encoder(epsilon)
            
        assert noise.shape == epsilon.shape

        if self.predict_epsilon:
            loss = F.mse_loss(epsilon, noise)
        else:
            loss = F.mse_loss(epsilon, x_start)
        
        info = {"diffusion_loss": loss.item()}
            
        return loss, info

    
    def behavioral_cloning_loss(self, obs, actions, trajectory_condition, current_obs=None):
        """Behavioral cloning loss to stay close to data distribution"""
        # Generate actions from current policy (with gradients enabled)
        # Since we already have encoded trajectory_condition, we'll do the sampling manually
        batch_size = actions.shape[0]
        device = actions.device
        target_actions = actions

        # Enable gradients for BC loss
        with torch.enable_grad():
            shape = (batch_size, self.n_agents, self.action_dim)

            if self.use_ddim_sample:
                scheduler = self.ddim_noise_scheduler
            else:
                scheduler = self.noise_scheduler
                
            x = torch.randn(shape, device=device)
            timesteps = scheduler.timesteps
            
            for t in timesteps:
                ts = torch.full((batch_size,), t, device=device, dtype=torch.long)
                model_output = self.get_model_output(
                    x, ts, trajectory_condition, None, None, None, current_obs=current_obs
                )
                x = scheduler.step(model_output, t, x).prev_sample
            generated_actions = x
            
        bc_loss = F.mse_loss(generated_actions, target_actions)
        
        return bc_loss
    
    # def joint_behavioral_cloning_loss(self, obs, actions, trajectory_condition):
    #     """Deprecated: joint BC removed under per-agent outputs."""
    #     return self.behavioral_cloning_loss(obs, actions, trajectory_condition)
    
    def q_learning_loss(self, obs, actions, rewards, next_obs, next_actions, dones, history_trajectory):
        """Q-learning loss for value function training"""
        
        batch_size = obs.shape[0]
        device = obs.device
        cond = {"history_trajectory": history_trajectory}
        
        # Encode trajectory for each agent and average the conditions
        trajectory_conditions = []
        pattern_latents_list = []
        for agent_idx in range(self.n_agents):
            agent_condition = self.encode_trajectory(history_trajectory, agent_idx=agent_idx)
            trajectory_conditions.append(agent_condition)
        trajectory_conditions = torch.stack(trajectory_conditions, dim=1).view(batch_size, -1).detach()

        obs_last = obs
        actions_last = actions
        next_obs_last = next_obs
        rewards_last = rewards
        dones_last = dones

        # Use all agents data directly
        obs_flat = obs_last.view(batch_size, -1)
        actions_flat = actions_last.view(batch_size, -1)
        next_obs_flat = next_obs_last.view(batch_size, -1)

        # Compute current Q-values
        q_input = torch.cat([obs_flat, actions_flat, trajectory_conditions], dim=-1)
        q_current = [self.q_function[i](q_input) for i in range(self.n_target_q_functions)]
        
        # Compute target Q-values with improved target policy
        with torch.no_grad():
            # Create updated trajectory for next state
            current_step = torch.cat([obs_last, actions_last], dim=-1)  # [batch, n_agents, obs_dim + action_dim]
            current_step = current_step.unsqueeze(1)  # [batch, 1, n_agents, obs_dim + action_dim]
            
            # Update trajectory by appending current step and removing oldest if needed
            updated_trajectory = torch.cat([history_trajectory, current_step], dim=1)  # [batch, horizon+1, n_agents, obs_dim + action_dim]
            if updated_trajectory.shape[1] > self.history_horizon:
                updated_trajectory = updated_trajectory[:, -self.history_horizon:]
            
            # Generate next actions with temperature sampling for better exploration
            next_cond = {"history_trajectory": updated_trajectory}
            actions_next_flat = next_actions.view(batch_size, -1)

            # Concatenate actions and average pool conditions
            next_conditions_list = []
            for agent_idx in range(self.n_agents):
                next_agent_condition = self.encode_trajectory(updated_trajectory, agent_idx=agent_idx)
                next_conditions_list.append(next_agent_condition)
            
            next_trajectory_condition = torch.stack(next_conditions_list, dim=1).view(batch_size, -1)
            next_q_input = torch.cat([next_obs_flat, actions_next_flat, next_trajectory_condition], dim=1)
            next_q = [self.target_q_functions[i](next_q_input).detach() for i in range(self.n_target_q_functions)]
            q_nexts = torch.stack(next_q, dim=0)  # [ensemble_size, batch_size]
            q_mean = q_nexts.mean(dim=0)
            q_std = q_nexts.std(dim=0)
            lcb = q_mean - self.beta * q_std
            # Process rewards and dones
            reward_scalar = rewards_last.view(batch_size, -1).mean(dim=-1, keepdim=True)  # (batch_size, 1)
            done_scalar = dones_last.view(batch_size, -1).any(dim=-1, keepdim=True)       # (batch_size, 1)
            target_q = reward_scalar + self.discount * lcb * (1 - done_scalar.float())
        
        q_loss = [F.mse_loss(q_current[i], target_q) for i in range(self.n_target_q_functions)]
        q_loss = sum(q_loss) / self.n_target_q_functions
        return q_loss

    # Removed q_learning_loss_simple - using unified Q-function with trajectory encoding

    def q_learning_loss(self, obs, actions, rewards, next_obs, next_actions, dones, trajectory_conditions):
        """Unified Q-learning loss with trajectory encoding (for both pretraining and main training)"""
        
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
            next_q_input = torch.cat([next_obs_flat, next_actions_flat, trajectory_flat], dim=-1)
            next_q = [self.target_q_functions[i](next_q_input).detach() for i in range(self.n_target_q_functions)]
            q_nexts = torch.stack(next_q, dim=0)  # [ensemble_size, batch_size]
            q_mean = q_nexts.mean(dim=0)
            q_std = q_nexts.std(dim=0)
            lcb = q_mean - self.beta * q_std
            # Process rewards and dones
            reward_scalar = rewards_last.view(batch_size, -1).mean(dim=-1, keepdim=True)  # (batch_size, 1)
            done_scalar = dones_last.view(batch_size, -1).any(dim=-1, keepdim=True)       # (batch_size, 1)
            target_q = reward_scalar + self.discount * lcb * (1 - done_scalar.float())
        
        q_loss = [F.mse_loss(q_current[i], target_q) for i in range(self.n_target_q_functions)]
        q_loss = sum(q_loss) / self.n_target_q_functions
        return q_loss
    
    def individual_q_learning_loss(self, obs, actions, rewards, next_obs, next_actions, dones, trajectory_conditions):
        """Deprecated: individual Q loss for per-agent joint actions is removed."""
        return torch.tensor(0.0, device=obs.device)
        
    def pattern_q_learning_loss(self, obs, rewards, dones, history_trajectory):
        """已废弃：不再需要训练pattern_q_function，直接使用pretrained_q计算Q值提升"""
        return torch.tensor(0.0, device=obs.device)
        

    def policy_optimization_loss(self, obs, actions, history_trajectory, agent_idx=None):
        """Policy optimization loss: 使用放大的Q值提升信号指导策略优化"""
        
        batch_size = obs.shape[0]
        device = obs.device
        cond = {"history_trajectory": history_trajectory}

        # 生成动作和每一步的动作
        agent_actions, pattern_latents, trajectory_conditions, stepwise_actions = self.conditional_sample(
            cond, obs=obs, return_diffusion=True, return_stepwise_actions=True, enable_grad=True
        )

        # 计算每一步的Q值提升，过tanh后累加
        obs_flat = obs.view(batch_size, -1)
        trajectory_flat = trajectory_conditions.view(batch_size, -1)
        
        n_steps = stepwise_actions.shape[1]  # 去噪步数
        total_q_improvement = None  # 使用None初始化，确保梯度传播
        prev_q_value = None
        
        for step in range(n_steps):
            step_actions = stepwise_actions[:, step, :, :]  # [batch, n_agents, action_dim]
            step_actions_flat = step_actions.view(batch_size, -1)
            step_q_input = torch.cat([obs_flat, step_actions_flat, trajectory_flat], dim=-1)
            
            # 方案2：移除detach，但冻结Q函数参数（保持梯度流）
            step_q = [self.q_function[i](step_q_input) for i in range(self.n_target_q_functions)]
            step_q = torch.stack(step_q, dim=0).mean(dim=0)  # 不使用.detach()
            
            if prev_q_value is not None:
                q_improvement = step_q - prev_q_value  # [batch, 1]
                # 方案1：放大Q值提升信号（改回100倍）
                q_improvement_scaled = q_improvement * 100.0  # 放大100倍
                q_improvement_tanh = torch.tanh(q_improvement_scaled)  # [batch, 1]
                
                if total_q_improvement is None:
                    total_q_improvement = q_improvement_tanh
                else:
                    total_q_improvement = total_q_improvement + q_improvement_tanh  # 避免就地操作
            
            prev_q_value = step_q
        
        # 如果没有Q值提升（只有一步），返回0但保持梯度
        if total_q_improvement is None:
            total_q_improvement = torch.zeros(batch_size, 1, device=device, requires_grad=True)
        
        # 直接使用Q值提升的tanh累加和作为策略优化的目标
        policy_loss = -total_q_improvement.mean()
        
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

        # Compute diffusion loss
        t = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (batch_size,), device=x.device,
        ).long()

        # Compute diffusion loss on per-agent actions
        diffusion_loss, info = self.p_losses(
            per_agent_actions, trajectory_condition, t,
            returns, env_ts, attention_masks, current_obs=observations,
        )

        # Initialize total loss
        total_loss = diffusion_loss
        info = {}
        
        if self.use_behavior_cloning:
            # Per-agent BC loss only
            bc_loss = self.behavioral_cloning_loss(observations, actions, trajectory_condition, current_obs=observations)
            total_loss += self.bc_weight * bc_loss
            info["bc_loss"] = bc_loss.item() if torch.is_tensor(bc_loss) else bc_loss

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
        """Compute Q-learning loss for all agents together (centralized) - with trajectory encoding for main training"""
        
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
            
            # Compute unified Q-learning loss with trajectory encoding
            q_loss = self.q_learning_loss(
                obs_last, actions_last, rewards_last, next_obs_last, next_actions, dones_last, trajectory_conditions
            )
            
            # Individual per-agent joint-action Q-loss removed
            
            info["q_loss"] = q_loss.item() if torch.is_tensor(q_loss) else q_loss
        else:
            info["q_loss"] = 0.0
        
        return q_loss, info

    def compute_pattern_q_loss(self, x, rewards, dones, history_trajectory, cond, observations=None, **kwargs):
        """已废弃：不再需要pattern_q损失，直接使用pretrained_q计算Q值提升"""
        info = {}
        info["pattern_q_loss"] = 0.0
        return torch.tensor(0.0, device=x.device), info

    def compute_policy_loss(self, x, actions, history_trajectory, cond, observations=None, 
                           rewards=None, next_observations=None, dones=None, returns=None, 
                           env_ts=None, attention_masks=None, **kwargs):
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

        # Compute policy optimization loss for all agents (centralized)
        policy_loss = self.policy_optimization_loss(obs_last, actions_last, history_trajectory)
        info["policy_loss"] = policy_loss.item() if torch.is_tensor(policy_loss) else policy_loss
        
        return self.policy_weight * policy_loss, info

    def compute_q_and_policy_losses(self, x, actions, history_trajectory, cond, observations=None, 
                                   rewards=None, next_observations=None, dones=None, returns=None, 
                                   env_ts=None, attention_masks=None, **kwargs):
        """Compute Q-learning and policy optimization losses for all agents together (centralized)"""
        
        # Compute Q loss
        pattern_q_loss_weighted, pattern_q_info = self.compute_pattern_q_loss(x, rewards, dones, history_trajectory, cond, observations, **kwargs)
        # Compute policy loss
        policy_loss_weighted, policy_info = self.compute_policy_loss(x, actions, history_trajectory, cond, observations,
                                                                    rewards, next_observations, dones, returns,
                                                                    env_ts, attention_masks, **kwargs)
        
        # Combine info
        info = {**pattern_q_info, **policy_info}
        pattern_q_loss_weighted = torch.tensor(0.0, device=x.device)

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
