"""
CCDiffusion - Centralized Cooperative Diffusion for Multi-Agent RL
重构版本：模块化设计，职责清晰
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import numpy as np
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

import diffuser.utils as utils
from diffuser.models.helpers import Losses, apply_conditioning
from diffuser.models.backbone import TrajectoryEncoder, PatternEncoder, VAETrajectoryEncoder
from diffuser.models.decision_transformer import DecisionTransformer

# Import modular components
from diffuser.models.cc_q_functions import QFunctionManager
from diffuser.models.cc_losses import LossManager
from diffuser.models.cc_samplers import DiffusionSampler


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
        joint_bc_weight: float = 0.5,
        q_weight: float = 1.0,
        individual_q_weight: float = 0.3,
        policy_weight: float = 0.1,
        diversity_weight: float = 0.1,
        # Model architecture parameters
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
        **kwargs,
    ):
        super().__init__()
        
        # Basic parameters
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
        
        # Store parameters
        self.discrete_action = kwargs.get('discrete_action', False)
        self.discount = kwargs.get('discount', 0.99)
        self.n_ddim_steps = kwargs.get('n_ddim_steps', 15)
        self.target_update_freq = kwargs.get('target_update_freq', 10)
        self.target_update_tau = kwargs.get('target_update_tau', 0.5)
        self.n_target_q_functions = kwargs.get('n_target_q_functions', 2)
        self.action_latent_dim = action_latent_dim
        
        # Loss weights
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
        
        # Q pretraining flag
        self.q_pretraining_mode = False
        
        # Diffusion parameters
        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon
        self.beta = kwargs.get('beta', 0.1)
        self.use_lcb = kwargs.get('use_lcb', True)
        self.data_encoder = data_encoder
        
        # ========== 编码器模块 ==========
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
        
        # ========== 扩散模型骨干 ==========
        self.model = model
        if hasattr(self.model, 'returns_condition'):
            self.model.returns_condition = returns_condition
        
        # ========== 初始化模块化组件 ==========
        
        # 1. Q函数管理器
        q_input_dim = observation_dim * n_agents + action_dim * n_agents + trajectory_latent_dim * n_agents
        pattern_q_input_dim = observation_dim * n_agents + pattern_latent_dim * n_agents + trajectory_latent_dim * n_agents
        
        self.q_manager = QFunctionManager(
            q_input_dim=q_input_dim,
            pattern_q_input_dim=pattern_q_input_dim,
            hidden_dim=hidden_dim,
            n_target_q_functions=self.n_target_q_functions,
            q_dropout=q_dropout,
            use_cfcql=use_cfcql,
            cfcql_alpha=cfcql_alpha,
            num_cfcql_samples=num_cfcql_samples,
            cfcql_lse_temp=cfcql_lse_temp,
            use_counterfactual=use_counterfactual,
            n_agents=n_agents,
            action_dim=action_dim,
        )
        
        # 2. 损失管理器
        self.loss_manager = LossManager(
            model=self,
            q_manager=self.q_manager,
            discount=self.discount,
            beta=self.beta,
            use_lcb=self.use_lcb,
            history_horizon=history_horizon,
        )
        
        # 3. 采样器
        self.sampler = DiffusionSampler(
            model=self,
            n_timesteps=n_timesteps,
            use_ddim_sample=use_ddim_sample,
            n_ddim_steps=self.n_ddim_steps,
            clip_denoised=clip_denoised,
            predict_epsilon=predict_epsilon,
        )
        
        # 同步噪声调度器（向后兼容）
        self.noise_scheduler = self.sampler.noise_scheduler
        self.use_ddim_sample = use_ddim_sample
        if self.use_ddim_sample:
            self.ddim_noise_scheduler = self.sampler.ddim_noise_scheduler
        
        # 确保所有Q函数在同一设备上
        self._move_q_functions_to_device()
    
    def _move_q_functions_to_device(self):
        """Move all Q functions to the same device as the main model"""
        if hasattr(self, 'model') and self.model is not None:
            device = next(self.model.parameters()).device
            if hasattr(self, 'q_manager'):
                self.q_manager = self.q_manager.to(device)
            if hasattr(self, 'trajectory_encoder'):
                self.trajectory_encoder = self.trajectory_encoder.to(device)
    
    # ========== 编码相关方法 ==========
    
    def encode_trajectory(self, trajectory, agent_idx=None):
        """
        统一编码历史轨迹，不包含当前观测
        Args:
            trajectory: [batch, history_horizon, n_agents, action_dim + obs_dim]
            agent_idx: 如果指定，只返回该智能体的编码
        Returns:
            x: [batch, n_agents, trajectory_latent_dim] 或 [batch, trajectory_latent_dim]
        """
        action_dim = self.action_dim
        obs_dim = self.observation_dim
        actions = trajectory[..., :action_dim]
        obs = trajectory[..., action_dim:action_dim + obs_dim]
        
        x = self.trajectory_encoder.get_embeddings(obs, actions)
        
        if agent_idx is not None:
            x = x[:, agent_idx, :]
        
        return x
    
    def get_model_output(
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
        model_input = torch.cat([x, trajectory_condition], dim=-1)
        
        if self.returns_condition and returns is not None:
            epsilon = self.model(
                model_input, t, returns=returns, env_timestep=env_timestep,
                attention_masks=attention_masks, use_dropout=False,
                current_obs=current_obs,
            )
        else:
            epsilon = self.model(
                model_input, t, env_timestep=env_timestep,
                attention_masks=attention_masks, use_dropout=use_dropout,
                force_dropout=force_dropout, current_obs=current_obs,
            )
        
        return epsilon
    
    # ========== 采样相关方法（代理到sampler） ==========
    
    def conditional_sample(self, cond, obs=None, returns=None, env_ts=None, 
                          attention_masks=None, verbose=False, return_diffusion=False,
                          agent_idx=None, enable_grad=False):
        """条件采样 - 代理到DiffusionSampler"""
        return self.sampler.conditional_sample(
            cond, obs, returns, env_ts, attention_masks, 
            verbose, return_diffusion, agent_idx, enable_grad
        )
    
    def get_action(self, obs, history_trajectory=None, deterministic=False, 
                   agent_idx=None, returns=None):
        """获取动作 - 代理到DiffusionSampler"""
        return self.sampler.get_action(obs, history_trajectory, deterministic, agent_idx, returns)
    
    def set_ddim_scheduler(self, n_ddim_steps: int = 15):
        """设置DDIM调度器"""
        self.sampler.set_ddim_scheduler(n_ddim_steps)
        self.ddim_noise_scheduler = self.sampler.ddim_noise_scheduler
        self.use_ddim_sample = True
    
    # ========== 损失计算方法（代理到loss_manager） ==========
    
    def p_losses(self, x_start, trajectory_condition, t, returns=None, env_ts=None,
                 attention_masks=None, current_obs=None):
        """扩散损失 - 代理到LossManager"""
        return self.loss_manager.compute_diffusion_loss(
            x_start, trajectory_condition, t, returns, env_ts, attention_masks, current_obs
        )
    
    def behavioral_cloning_loss(self, obs, actions, trajectory_condition, current_obs=None):
        """BC损失 - 代理到LossManager"""
        return self.loss_manager.compute_bc_loss(obs, actions, trajectory_condition, current_obs)
    
    def q_learning_loss(self, obs, actions, rewards, next_obs, next_actions, dones,
                       trajectory_conditions, history_trajectory=None):
        """Q学习损失 - 代理到LossManager"""
        return self.loss_manager.compute_q_learning_loss(
            obs, actions, rewards, next_obs, next_actions, dones,
            trajectory_conditions, history_trajectory, self.q_pretraining_mode
        )
    
    def pattern_q_learning_loss(self, obs, rewards, dones, history_trajectory):
        """模式Q学习损失 - 代理到LossManager"""
        return self.loss_manager.compute_pattern_q_learning_loss(
            obs, rewards, dones, history_trajectory
        )
    
    def policy_optimization_loss(self, obs, actions, history_trajectory, agent_idx=None):
        """策略优化损失 - 代理到LossManager"""
        return self.loss_manager.compute_policy_optimization_loss(
            obs, actions, history_trajectory, agent_idx
        )
    
    def compute_cfcql_conservative_penalty(self, obs, actions, trajectory_conditions):
        """CFCQL保守项 - 代理到QFunctionManager"""
        return self.q_manager.compute_cfcql_conservative_penalty(obs, actions, trajectory_conditions)
    
    # ========== 高层接口方法 ==========
    
    def loss(
        self,
        x: torch.Tensor,
        actions: torch.Tensor,
        history_trajectory: torch.Tensor,
        cond: Dict[str, torch.Tensor],
        observations: Optional[torch.Tensor] = None,
        rewards: Optional[torch.Tensor] = None,
        next_observations: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
        returns: Optional[torch.Tensor] = None,
        env_ts: Optional[torch.Tensor] = None,
        attention_masks: Optional[torch.Tensor] = None,
        agent_idx: Optional[int] = None,
        loss_masks: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """计算总离线RL损失"""
        batch_size = len(x)
        actions = actions[:, -1, :, :].squeeze(1)
        observations = observations[:, -1, :, :].squeeze(1)
        
        per_agent_actions = actions
        
        # 编码历史轨迹
        trajectory_conditions = []
        for agent_idx in range(self.n_agents):
            trajectory_condition = self.encode_trajectory(history_trajectory, agent_idx=agent_idx)
            trajectory_conditions.append(trajectory_condition)
        trajectory_condition = torch.stack(trajectory_conditions, dim=1).view(batch_size, self.n_agents, -1)

        # 计算扩散损失
        t = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (batch_size,), device=x.device,
        ).long()

        diffusion_loss, info = self.p_losses(
            per_agent_actions, trajectory_condition, t,
            returns, env_ts, attention_masks, current_obs=observations,
        )

        total_loss = diffusion_loss
        info = {}
        
        if self.use_behavior_cloning:
            bc_loss = self.behavioral_cloning_loss(observations, actions, trajectory_condition, current_obs=observations)
            total_loss += self.bc_weight * bc_loss
            info["bc_loss"] = bc_loss.item() if torch.is_tensor(bc_loss) else bc_loss

        return total_loss, info
    
    def compute_q_loss(self, x, actions, history_trajectory, cond, observations=None, 
                      rewards=None, next_observations=None, next_actions=None, dones=None, 
                      returns=None, env_ts=None, attention_masks=None, **kwargs):
        """计算Q学习损失（包含CFCQL）"""
        batch_size = len(x)
        obs_last = observations[:, -1]

        q_loss = torch.tensor(0.0, device=x.device)
        info = {}
        
        if next_observations is not None and rewards is not None and dones is not None:
            next_obs_last = next_observations[:, -1]
            rewards_last = rewards[:, -1]
            dones_last = dones[:, -1]
            actions_last = actions[:, -1]
            next_actions = next_actions[:, -1]
            
            trajectory_conditions = self.encode_trajectory(history_trajectory)
            
            q_loss = self.q_learning_loss(
                obs_last, actions_last, rewards_last, next_obs_last, next_actions, dones_last, 
                trajectory_conditions, history_trajectory=history_trajectory
            )
            
            info["q_loss"] = q_loss.item() if torch.is_tensor(q_loss) else q_loss
            
            if self.use_cfcql:
                with torch.no_grad():
                    _, cfcql_info = self.compute_cfcql_conservative_penalty(
                        obs_last, actions_last, trajectory_conditions
                    )
                    info.update(cfcql_info)
        else:
            info["q_loss"] = 0.0
        
        return q_loss, info

    def compute_pattern_q_loss(self, x, rewards, dones, history_trajectory, cond, 
                              observations=None, **kwargs):
        """计算模式Q学习损失"""
        rewards = rewards[:, -1]
        dones = dones[:, -1]
        observations = observations[:, -1]
        
        pattern_q_loss = self.pattern_q_learning_loss(observations, rewards, dones, history_trajectory)
        info = {"pattern_q_loss": pattern_q_loss.item() if torch.is_tensor(pattern_q_loss) else pattern_q_loss}
        return pattern_q_loss, info

    def compute_policy_loss(self, x, actions, history_trajectory, cond, observations=None, 
                           rewards=None, next_observations=None, dones=None, returns=None, 
                           env_ts=None, attention_masks=None, **kwargs):
        """计算策略优化损失"""
        batch_size = len(x)
    
        if len(observations.shape) == 4:
            obs_last = observations[:, -1]
        else:
            obs_last = observations
        
        info = {}
        actions_last = actions[:, -1]

        policy_loss = self.policy_optimization_loss(obs_last, actions_last, history_trajectory)
        info["policy_loss"] = policy_loss.item() if torch.is_tensor(policy_loss) else policy_loss
        
        return self.policy_weight * policy_loss, info

    def compute_q_and_policy_losses(self, x, actions, history_trajectory, cond, observations=None, 
                                   rewards=None, next_observations=None, dones=None, returns=None, 
                                   env_ts=None, attention_masks=None, **kwargs):
        """计算Q学习和策略优化损失"""
        pattern_q_loss_weighted, pattern_q_info = self.compute_pattern_q_loss(
            x, rewards, dones, history_trajectory, cond, observations, **kwargs
        )
        policy_loss_weighted, policy_info = self.compute_policy_loss(
            x, actions, history_trajectory, cond, observations,
            rewards, next_observations, dones, returns,
            env_ts, attention_masks, **kwargs
        )
        
        info = {**pattern_q_info, **policy_info}
        return pattern_q_loss_weighted, policy_loss_weighted, info
    
    def update_target_network(self, tau: float = 0.005):
        """软更新目标Q网络 - 代理到QFunctionManager"""
        self.q_manager.update_target_networks(tau)
    
    def forward(self, cond, *args, **kwargs):
        """前向传播 - 生成动作"""
        return self.conditional_sample(cond, *args, **kwargs)
    
    def to(self, device):
        """移动模型到设备"""
        super().to(device)
        
        # 移动所有子模块
        if hasattr(self, 'q_manager'):
            self.q_manager = self.q_manager.to(device)
        if hasattr(self, 'trajectory_encoder'):
            self.trajectory_encoder = self.trajectory_encoder.to(device)
        if hasattr(self, 'pattern_encoder'):
            self.pattern_encoder = self.pattern_encoder.to(device)
            
        return self
    
    # ========== 向后兼容的辅助方法 ==========
    
    def _extract_individual_actions(self, x):
        """向后兼容：每个智能体的动作已经是分离的"""
        return x

