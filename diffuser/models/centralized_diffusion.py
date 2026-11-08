"""
Centralized CCDiffusion - Complete Teacher Model
集中式CCDiffusion - 完整的Teacher模型

关键特点：
1. 复用CCDiffusion的所有功能（VAE、Q-learning、BC等）
2. 使用CentralizedDiffusionBackbone作为骨干网络
3. 轨迹编码是全局的（concatenate所有agent的latent）
4. 训练方式与Student完全一致，只是网络架构不同
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

# Import from ccDiffusion
from diffuser.models.ccDiffusion import CCDiffusion


class CentralizedCCDiffusion(CCDiffusion):
    """
    集中式CCDiffusion - Teacher模型
    
    继承CCDiffusion的所有功能，只修改：
    1. 使用CentralizedDiffusionBackbone
    2. 轨迹编码方式（全局拼接）
    3. 其他loss、训练逻辑完全相同
    """
    agent_share_parameters = True
    
    def __init__(
        self,
        model,  # Pre-built CentralizedDiffusionBackbone
        n_agents: int,
        horizon: int,
        history_horizon: int,
        observation_dim: int,
        action_dim: int,
        trajectory_latent_dim: int = 128,
        **kwargs,
    ):
        """
        初始化集中式CCDiffusion
        
        注意：这里的trajectory_latent_dim是单个agent的维度
        实际使用时会拼接成 n_agents * trajectory_latent_dim
        """
        # 调用父类初始化（会初始化VAE、Q函数等）
        super().__init__(
            model=model,
            n_agents=n_agents,
            horizon=horizon,
            history_horizon=history_horizon,
            observation_dim=observation_dim,
            action_dim=action_dim,
            trajectory_latent_dim=trajectory_latent_dim,
            **kwargs
        )
        
        # 标记为集中式
        self.is_centralized = True
        
        # 全局轨迹latent维度
        self.global_trajectory_latent_dim = n_agents * trajectory_latent_dim
        
        print(f"[CentralizedCCDiffusion] Initialized with:")
        print(f"  - n_agents: {n_agents}")
        print(f"  - per-agent trajectory_latent_dim: {trajectory_latent_dim}")
        print(f"  - global trajectory_latent_dim: {self.global_trajectory_latent_dim}")
        print(f"  - Backbone type: {type(model).__name__}")
        
        # 重新创建pattern_q_function，使用正确的全局trajectory维度
        # 父类使用: obs*n_agents + pattern*n_agents + traj*n_agents
        # 集中式应该: obs*n_agents + pattern*n_agents + global_traj (已经是n_agents*traj)
        pattern_latent_dim = kwargs.get('pattern_latent_dim', 64)
        hidden_dim_q = kwargs.get('hidden_dim', 256)
        
        # 正确的pattern_q_input维度
        correct_pattern_q_input_dim = (observation_dim * n_agents + 
                                       pattern_latent_dim * n_agents + 
                                       self.global_trajectory_latent_dim)  # 不再乘以n_agents！
        
        print(f"  - Recreating pattern_q_function with input_dim: {correct_pattern_q_input_dim}")
        print(f"    (obs: {observation_dim * n_agents} + pattern: {pattern_latent_dim * n_agents} + global_traj: {self.global_trajectory_latent_dim})")
        
        # 重新创建pattern_q_function
        self.pattern_q_function = nn.Sequential(
            nn.Linear(correct_pattern_q_input_dim, hidden_dim_q),
            nn.BatchNorm1d(hidden_dim_q),
            nn.Mish(),
            nn.Linear(hidden_dim_q, hidden_dim_q),
            nn.BatchNorm1d(hidden_dim_q),
            nn.Mish(),
            nn.Linear(hidden_dim_q, 1),
        )
        
        # 同样重新创建q_function和target_q_functions
        correct_q_input_dim = (observation_dim * n_agents + 
                               action_dim * n_agents + 
                               self.global_trajectory_latent_dim)  # 不再乘以n_agents！
        
        print(f"  - Recreating q_function with input_dim: {correct_q_input_dim}")
        print(f"    (obs: {observation_dim * n_agents} + action: {action_dim * n_agents} + global_traj: {self.global_trajectory_latent_dim})")
        
        n_target_q_functions = kwargs.get('n_target_q_functions', 5)
        q_dropout = kwargs.get('q_dropout', 0.1)
        
        # 使用 nn.ModuleList 来正确注册模块
        self.q_function = nn.ModuleList([
            nn.Sequential(
                nn.Linear(correct_q_input_dim, hidden_dim_q),
                nn.BatchNorm1d(hidden_dim_q),
                nn.Mish(),
                nn.Dropout(q_dropout),
                nn.Linear(hidden_dim_q, hidden_dim_q),
                nn.BatchNorm1d(hidden_dim_q),
                nn.Mish(),
                nn.Dropout(q_dropout),
                nn.Linear(hidden_dim_q, 1),
            )
            for _ in range(n_target_q_functions)
        ])
        
        self.target_q_functions = nn.ModuleList([
            nn.Sequential(
                nn.Linear(correct_q_input_dim, hidden_dim_q),
                nn.BatchNorm1d(hidden_dim_q),
                nn.Mish(),
                nn.Dropout(q_dropout),
                nn.Linear(hidden_dim_q, hidden_dim_q),
                nn.BatchNorm1d(hidden_dim_q),
                nn.Mish(),
                nn.Dropout(q_dropout),
                nn.Linear(hidden_dim_q, 1),
            )
            for _ in range(n_target_q_functions)
        ])
        
        # 初始化target network
        for i, target_q_function in enumerate(self.target_q_functions):
            target_q_function.load_state_dict(self.q_function[i].state_dict())
    
    def encode_trajectory_global(self, history_trajectory, agent_idx=None):
        """
        全局轨迹编码：拼接所有agent的trajectory latent
        
        这是与Decentralized版本的关键区别！
        
        Args:
            history_trajectory: [batch, history_horizon, n_agents, obs+action]
            agent_idx: 忽略（集中式看全局）
            
        Returns:
            global_condition: [batch, n_agents, global_trajectory_latent_dim]
                每个agent都能看到全局信息（所有agent的trajectory latent拼接）
        """
        batch_size = history_trajectory.shape[0]
        
        # 为每个agent编码（使用父类的VAE encoder）
        trajectory_latents = []
        for idx in range(self.n_agents):
            # 使用父类的encode_trajectory方法
            agent_latent = super().encode_trajectory(history_trajectory, agent_idx=idx)
            # agent_latent: [batch, trajectory_latent_dim]
            trajectory_latents.append(agent_latent)
        
        # 拼接所有agent的latent -> 全局信息
        global_latent = torch.cat(trajectory_latents, dim=-1)  # [batch, n_agents * trajectory_latent_dim]
        
        # 复制给每个agent（因为diffusion backbone期望 [batch, n_agents, latent_dim]）
        global_condition = global_latent.unsqueeze(1).expand(-1, self.n_agents, -1)
        # global_condition: [batch, n_agents, global_trajectory_latent_dim]
        
        return global_condition
    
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
        """
        获取模型输出（重写以使用全局轨迹条件）
        
        Args:
            x: [batch, n_agents, action_dim] - noisy actions
            t: [batch] - timestep
            trajectory_condition: [batch, n_agents, global_trajectory_latent_dim] - 全局条件
            current_obs: [batch, n_agents, obs_dim] - 当前观测
            
        Returns:
            epsilon: [batch, n_agents, action_dim] - predicted noise
        """
        # 拼接action和全局trajectory condition
        model_input = torch.cat([x, trajectory_condition], dim=-1)
        # model_input: [batch, n_agents, action_dim + global_trajectory_latent_dim]
        
        # 调用CentralizedDiffusionBackbone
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
    
    def conditional_sample(
        self,
        cond: Dict[str, torch.Tensor],
        obs=None,
        returns: Optional[torch.Tensor] = None,
        env_ts: Optional[torch.Tensor] = None,
        attention_masks: Optional[torch.Tensor] = None,
        verbose: bool = False,
        return_diffusion: bool = False,
        agent_idx: Optional[int] = None,  # 忽略（集中式）
        enable_grad: bool = False,
    ):
        """
        集中式条件采样（使用全局轨迹信息）
        
        与父类的关键区别：使用encode_trajectory_global而不是per-agent编码
        """
        batch_size = cond["history_trajectory"].shape[0]
        context_manager = torch.enable_grad() if enable_grad else torch.no_grad()
        
        with context_manager:
            # 使用全局轨迹编码
            trajectory_condition = self.encode_trajectory_global(cond["history_trajectory"])
            # trajectory_condition: [batch, n_agents, global_trajectory_latent_dim]
            
            shape = (batch_size, self.n_agents, self.action_dim)
            device = trajectory_condition.device
            
            scheduler = self.ddim_noise_scheduler if self.use_ddim_sample else self.noise_scheduler
            x = torch.randn(shape, device=device)
            
            if enable_grad:
                x.requires_grad_(True)
            
            if return_diffusion:
                diffusion = [x]
            
            timesteps = scheduler.timesteps
            
            for t in timesteps:
                ts = torch.full((batch_size,), t, device=device, dtype=torch.long)
                model_output = self.get_model_output(
                    x, ts, trajectory_condition, returns, env_ts, attention_masks, current_obs=obs
                )
                x = scheduler.step(model_output, t, x).prev_sample
                
                if return_diffusion:
                    diffusion.append(x)
            
            actions = x
            
            if return_diffusion:
                diffusion = torch.stack(diffusion, dim=1)
                # Process pattern latents
                pattern_latents_list = []
                for agent_idx in range(self.n_agents):
                    agent_diffusion = diffusion[:, :, agent_idx, :]
                    agent_pattern_latent = self.pattern_encoder(agent_diffusion)
                    pattern_latents_list.append(agent_pattern_latent)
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
        """
        计算扩散损失（使用全局轨迹条件）
        
        完全兼容父类接口，只是trajectory_condition是全局的
        """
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
        """
        总损失计算（使用全局轨迹编码）
        
        与父类完全相同的loss组合，只是trajectory编码方式不同
        """
        batch_size = len(x)
        actions = actions[:, -1, :, :].squeeze(1)  # [batch, n_agents, action_dim]
        observations = observations[:, -1, :, :].squeeze(1)  # [batch, n_agents, obs_dim]
        
        per_agent_actions = actions  # [batch, n_agents, action_dim]
        
        # 使用全局轨迹编码
        trajectory_condition = self.encode_trajectory_global(history_trajectory)
        # trajectory_condition: [batch, n_agents, global_trajectory_latent_dim]
        
        # Compute diffusion loss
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
        
        # Behavior cloning loss（如果启用）
        if self.use_behavior_cloning:
            bc_loss = self.behavioral_cloning_loss(observations, actions, trajectory_condition, current_obs=observations)
            total_loss += self.bc_weight * bc_loss
            info["bc_loss"] = bc_loss.item() if torch.is_tensor(bc_loss) else bc_loss
        
        return total_loss, info
    
    def compute_pattern_q_loss(self, x, rewards, dones, history_trajectory, cond, observations=None, **kwargs):
        """
        重写pattern Q loss以处理全局轨迹条件
        """
        batch_size = len(x)
        rewards = rewards[:, -1]  # [batch, n_agents, 1]
        dones = dones[:, -1]  # [batch, n_agents, 1]
        observations = observations[:, -1]  # [batch, n_agents, obs_dim]
        
        obs_flat = observations.view(batch_size, -1)
        
        # 确保cond中有history_trajectory
        if "history_trajectory" not in cond:
            cond = {"history_trajectory": history_trajectory}
        
        # 使用全局轨迹编码进行采样
        actions, pattern_latents, trajectory_conditions = self.conditional_sample(
            cond, obs=observations, return_diffusion=True, verbose=False
        )
        
        actions_flat = actions.view(batch_size, -1)
        pattern_latents_flat = pattern_latents.view(batch_size, -1).detach()
        
        # trajectory_conditions是[batch, n_agents, global_latent_dim]
        # 因为全局条件对所有agent相同，只取第一个agent的条件
        trajectory_conditions_flat = trajectory_conditions[:, 0, :].detach()  # [batch, global_latent_dim]
        
        # 拼接用于Q函数输入
        q_input = torch.cat([obs_flat, actions_flat, trajectory_conditions_flat], dim=-1)
        pattern_q_input = torch.cat([obs_flat, pattern_latents_flat, trajectory_conditions_flat], dim=-1)
        
        q_current = self.pattern_q_function(pattern_q_input)
        q_label = [self.q_function[i](q_input).detach() for i in range(self.n_target_q_functions)]
        q_label = torch.stack(q_label, dim=0)
        q_label = q_label.mean(dim=0) - self.beta * q_label.std(dim=0)
        q_loss = F.mse_loss(q_current, q_label)
        
        info = {"pattern_q_loss": q_loss.item() if torch.is_tensor(q_loss) else q_loss}
        return q_loss, info
    
    def compute_policy_loss(self, x, actions, history_trajectory, cond, observations=None, 
                           rewards=None, next_observations=None, dones=None, returns=None, 
                           env_ts=None, attention_masks=None, **kwargs):
        """
        重写policy loss以处理全局轨迹条件
        """
        batch_size = len(x)
        
        if len(observations.shape) == 4:
            obs_last = observations[:, -1]
        else:
            obs_last = observations
        
        actions_last = actions[:, -1]
        
        info = {}
        
        # 确保cond中有history_trajectory
        if "history_trajectory" not in cond:
            cond = {"history_trajectory": history_trajectory}
        
        # 使用全局轨迹编码进行policy optimization
        obs_flat = obs_last.view(batch_size, -1)
        
        # 获取policy actions和pattern latents
        policy_actions, policy_actions_latents, trajectory_conditions = self.conditional_sample(
            cond, obs=obs_last, return_diffusion=True, enable_grad=True
        )
        
        pattern_latents_flat = policy_actions_latents.view(batch_size, -1)
        # trajectory_conditions是[batch, n_agents, global_latent_dim]，取第一个agent的条件
        trajectory_condition_flat = trajectory_conditions[:, 0, :].detach()  # [batch, global_latent_dim]
        
        # Compute Q-value
        pattern_q_input = torch.cat([obs_flat, pattern_latents_flat, trajectory_condition_flat], dim=1)
        pattern_q_value = self.pattern_q_function(pattern_q_input).detach()
        
        # Clamp Q-values
        pattern_q_value = torch.clamp(pattern_q_value, -10, 20)
        
        policy_loss = -pattern_q_value.mean() + 1e-8
        info["policy_loss"] = policy_loss.item() if torch.is_tensor(policy_loss) else policy_loss
        
        return self.policy_weight * policy_loss, info


    def compute_q_loss(self, x, actions, history_trajectory, cond, observations=None, 
                      rewards=None, next_observations=None, next_actions=None, dones=None, returns=None, 
                      env_ts=None, attention_masks=None, **kwargs):
        """
        重写Q loss以处理全局轨迹条件
        """
        batch_size = len(x)
        obs_last = observations[:, -1]  # [batch, n_agents, obs_dim]
        
        q_loss = torch.tensor(0.0, device=x.device)
        info = {}
        
        if next_observations is not None and rewards is not None and dones is not None:
            next_obs_last = next_observations[:, -1]
            rewards_last = rewards[:, -1]
            dones_last = dones[:, -1]
            actions_last = actions[:, -1]
            next_actions_last = next_actions[:, -1]
            
            # 使用全局轨迹编码
            trajectory_conditions = self.encode_trajectory_global(history_trajectory)
            
            # Q-learning loss
            q_loss = self.q_learning_loss(
                obs_last, actions_last, rewards_last, next_obs_last, next_actions_last, dones_last, 
                trajectory_conditions, history_trajectory=history_trajectory
            )
            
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


# 测试代码
if __name__ == "__main__":
    print("=== 测试 CentralizedCCDiffusion ===")
    
    from diffuser.models.centralized_backbone import CentralizedDiffusionBackbone
    
    # 参数
    batch_size = 4
    n_agents = 3
    action_dim = 2
    observation_dim = 16
    trajectory_latent_dim = 64
    history_horizon = 2
    horizon = 1
    
    # 创建Centralized Backbone
    backbone = CentralizedDiffusionBackbone(
        action_dim=action_dim,
        trajectory_latent_dim=n_agents * trajectory_latent_dim,  # 全局维度
        horizon=horizon,
        n_agents=n_agents,
        hidden_dim=128,
        n_layers=3,
        returns_condition=True,
        observation_dim=observation_dim,
        use_attention=True,
    )
    
    # 创建Centralized CCDiffusion
    model = CentralizedCCDiffusion(
        model=backbone,
        n_agents=n_agents,
        horizon=horizon,
        history_horizon=history_horizon,
        observation_dim=observation_dim,
        action_dim=action_dim,
        trajectory_latent_dim=trajectory_latent_dim,
        n_timesteps=100,
        returns_condition=True,
        use_ddim_sample=True,
        n_ddim_steps=15,
    )
    
    # 测试输入
    history_trajectory = torch.randn(batch_size, history_horizon, n_agents, observation_dim + action_dim)
    obs = torch.randn(batch_size, n_agents, observation_dim)
    returns = torch.randn(batch_size, 1)
    
    # 测试conditional_sample
    cond = {"history_trajectory": history_trajectory}
    actions = model.conditional_sample(cond, obs=obs, returns=returns)
    
    print(f"Input history_trajectory shape: {history_trajectory.shape}")
    print(f"Input obs shape: {obs.shape}")
    print(f"Output actions shape: {actions.shape}")
    assert actions.shape == (batch_size, n_agents, action_dim)
    
    print("✅ 测试通过！")

