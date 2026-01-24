"""
Loss computation module for CCDiffusion
Handles all loss function calculations
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class LossManager:
    """
    管理所有损失函数的计算
    包括：扩散损失、BC损失、Q学习损失、策略损失等
    """
    
    def __init__(
        self,
        model,  # CCDiffusion model instance
        q_manager,  # QFunctionManager instance
        discount: float = 0.99,
        beta: float = 0.1,
        use_lcb: bool = True,
        history_horizon: int = 10,
    ):
        self.model = model
        self.q_manager = q_manager
        self.discount = discount
        self.beta = beta
        self.use_lcb = use_lcb
        self.history_horizon = history_horizon
    
    def compute_diffusion_loss(
        self,
        x_start: torch.Tensor,
        trajectory_condition: torch.Tensor,
        t: torch.Tensor,
        returns: Optional[torch.Tensor] = None,
        env_ts: Optional[torch.Tensor] = None,
        attention_masks: Optional[torch.Tensor] = None,
        current_obs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """计算扩散损失（p_losses）"""
        # x_start are per-agent actions: [batch, n_agents, action_dim]
        noise = torch.randn_like(x_start)
        
        x_noisy = self.model.noise_scheduler.add_noise(x_start, noise, t)
        x_noisy = self.model.data_encoder(x_noisy)
        
        epsilon = self.model.get_model_output(
            x_noisy, t, trajectory_condition, returns, env_ts, attention_masks, current_obs=current_obs
        )
        
        if not self.model.predict_epsilon:
            epsilon = self.model.data_encoder(epsilon)
            
        assert noise.shape == epsilon.shape

        if self.model.predict_epsilon:
            loss = F.mse_loss(epsilon, noise)
        else:
            loss = F.mse_loss(epsilon, x_start)
        
        info = {"diffusion_loss": loss.item()}
            
        return loss, info
    
    def compute_bc_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        trajectory_condition: torch.Tensor,
        current_obs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """行为克隆损失 - 保持接近数据分布"""
        batch_size = actions.shape[0]
        device = actions.device
        target_actions = actions

        # Enable gradients for BC loss
        with torch.enable_grad():
            shape = (batch_size, self.model.n_agents, self.model.action_dim)

            if self.model.use_ddim_sample:
                scheduler = self.model.ddim_noise_scheduler
            else:
                scheduler = self.model.noise_scheduler
                
            x = torch.randn(shape, device=device)
            timesteps = scheduler.timesteps
            
            for t in timesteps:
                ts = torch.full((batch_size,), t, device=device, dtype=torch.long)
                model_output = self.model.get_model_output(
                    x, ts, trajectory_condition, None, None, None, current_obs=current_obs
                )
                x = scheduler.step(model_output, t, x).prev_sample
            generated_actions = x
            
        bc_loss = F.mse_loss(generated_actions, target_actions)
        
        return bc_loss
    
    def compute_q_learning_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        next_actions: torch.Tensor,
        dones: torch.Tensor,
        trajectory_conditions: torch.Tensor,
        history_trajectory: Optional[torch.Tensor] = None,
        q_pretraining_mode: bool = False,
    ) -> torch.Tensor:
        """Q学习损失（包含CFCQL）"""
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
        q_current = self.q_manager.compute_q_values(obs_flat, actions_flat, trajectory_flat)
        
        # Compute target Q-values
        with torch.no_grad():
            if history_trajectory is not None and self.history_horizon > 0:
                current_step = torch.cat([obs_last, actions_last], dim=-1).unsqueeze(1)
                if history_trajectory.shape[1] >= self.history_horizon:
                    updated_history = torch.cat([history_trajectory[:, 1:, :, :], current_step], dim=1)
                else:
                    updated_history = torch.cat([history_trajectory, current_step], dim=1)
                next_trajectory_conditions = self.model.encode_trajectory(updated_history)
                next_trajectory_flat = next_trajectory_conditions.view(batch_size, -1)
            else:
                next_trajectory_flat = trajectory_flat
            
            q_nexts = self.q_manager.compute_target_q_values(
                next_obs_flat, next_actions_flat, next_trajectory_flat
            )
            q_mean = q_nexts.mean(dim=0)
            q_std = q_nexts.std(dim=0)
            
            if self.use_lcb:
                effective_beta = self.beta * 0.05 if q_pretraining_mode else self.beta
                next_q_value = q_mean - effective_beta * q_std
            else:
                next_q_value = q_mean
            
            reward_scalar = rewards_last.view(batch_size, -1).mean(dim=-1, keepdim=True)
            done_scalar = dones_last.view(batch_size, -1).any(dim=-1, keepdim=True)
            target_q = reward_scalar + self.discount * next_q_value * (1 - done_scalar.float())
        
        # Standard TD loss
        q_loss = [F.mse_loss(q_current[i], target_q) for i in range(self.q_manager.n_target_q_functions)]
        q_loss = sum(q_loss) / self.q_manager.n_target_q_functions
        
        # Add CFCQL conservative penalty (enabled in both pretraining and main training)
        if self.q_manager.use_cfcql:
            conservative_penalty, cfcql_info = self.q_manager.compute_cfcql_conservative_penalty(
                obs_last, actions_last, trajectory_conditions
            )
            q_loss = q_loss + self.q_manager.cfcql_alpha * conservative_penalty
        
        return q_loss
    
    def compute_pattern_q_learning_loss(
        self,
        obs: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        history_trajectory: torch.Tensor,
    ) -> torch.Tensor:
        """模式Q学习损失 - 用于价值函数训练"""
        batch_size = obs.shape[0]
        device = obs.device
        cond = {"history_trajectory": history_trajectory}

        obs_last = obs
        rewards_last = rewards
        dones_last = dones

        obs_flat = obs_last.view(batch_size, -1)
        actions, pattern_latents, trajectory_conditions = self.model.conditional_sample(
            cond, obs=obs_last, return_diffusion=True, verbose=False
        )
        actions_flat = actions.view(batch_size, -1)
        pattern_latents_flat = pattern_latents.view(batch_size, -1).detach()

        trajectory_conditions = trajectory_conditions.view(batch_size, -1).detach()
        q_input = torch.cat([obs_flat, actions_flat, trajectory_conditions], dim=-1)
        
        # Compute pattern Q value
        q_current = self.q_manager.compute_pattern_q_value(
            obs_flat, pattern_latents_flat, trajectory_conditions
        )
        
        # Get Q label from main Q functions
        q_label = [self.q_manager.q_function[i](q_input).detach() 
                   for i in range(self.q_manager.n_target_q_functions)]
        q_label = torch.stack(q_label, dim=0)
        q_label = q_label.mean(dim=0) - self.beta * q_label.std(dim=0)
        
        q_loss = F.mse_loss(q_current, q_label)
        return q_loss
    
    def compute_policy_optimization_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        history_trajectory: torch.Tensor,
        agent_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """策略优化损失：最大化 Q(s, π(s))"""
        batch_size = obs.shape[0]
        device = obs.device
        
        # Collect all agent actions first
        cond = {"history_trajectory": history_trajectory}

        # Enable gradients for policy optimization
        agent_actions, pattern_latents, trajectory_conditions = self.model.conditional_sample(
            cond, obs=obs, return_diffusion=True, enable_grad=True
        )

        policy_actions = agent_actions
        policy_actions_latents = pattern_latents

        # Flatten for Q-function input  
        obs_flat = obs.view(batch_size, -1)
        pattern_latents_flat = policy_actions_latents.view(batch_size, -1)
        trajectory_condition_flat = trajectory_conditions.view(batch_size, -1).detach()
        
        # Compute current Q-values
        pattern_q_value = self.q_manager.compute_pattern_q_value(
            obs_flat, pattern_latents_flat, trajectory_condition_flat
        ).detach()
        
        # Clamp Q-values to prevent gradient explosion
        pattern_q_value = torch.clamp(pattern_q_value, -10, 20)
        
        policy_loss = -pattern_q_value.mean() + 1e-8

        return policy_loss





