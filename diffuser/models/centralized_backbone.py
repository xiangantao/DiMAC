"""
Centralized Diffusion Backbone for Teacher Model
集中式扩散骨干网络 - 用于Teacher模型

核心特点：
1. 全局信息处理：看到所有agent的obs和trajectory
2. 建模agent间协调：使用Transformer处理联合动作
3. 输出格式兼容：仍然输出 [batch, n_agents, action_dim]
4. 复用现有架构的所有功能（returns condition, obs condition等）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class CentralizedDiffusionBackbone(nn.Module):
    """
    集中式Diffusion Backbone - Teacher Model
    
    关键设计：
    - 使用Transformer建模agent之间的交互（关键！）
    - 全局轨迹编码：看到所有agent的trajectory
    - 支持所有现有功能：returns_condition, obs_condition等
    - 输出格式与Decentralized完全兼容
    
    与DiffusionBackbone的区别：
    1. 不是per-agent独立层，而是用Transformer建模交互
    2. 轨迹条件是全局拼接的（n_agents * trajectory_latent_dim）
    3. 可以学习最优的agent协调策略
    """
    agent_share_parameters = True  # 集中式，参数共享
    
    def __init__(
        self,
        action_dim: int,
        trajectory_latent_dim: int,
        horizon: int,
        n_agents: int,
        hidden_dim: int = 256,
        n_layers: int = 4,
        time_embed_dim: int = 32,
        returns_condition: bool = False,
        observation_dim: int = None,
        use_attention: bool = True,  # 强制使用Transformer（集中式的核心）
    ):
        super().__init__()
        self.action_dim = action_dim
        self.trajectory_latent_dim = trajectory_latent_dim
        self.horizon = horizon
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.returns_condition = returns_condition
        self.observation_dim = observation_dim
        self.use_attention = use_attention
        
        # 注意：这里的trajectory_latent_dim应该是全局的（n_agents * 原始latent_dim）
        # 在CCDiffusion中会处理这个拼接
        
        # Time embedding（与DiffusionBackbone保持一致）
        self.time_mlp = nn.Linear(1, time_embed_dim)
        
        # Returns conditioning
        if self.returns_condition:
            self.returns_mlp = nn.Linear(1, time_embed_dim)
            self.mask_dist = torch.distributions.Bernoulli(probs=0.1)
        
        # Current observation conditioning（per-agent）
        if self.observation_dim is not None:
            self.obs_mlp = nn.Linear(observation_dim, time_embed_dim)
        
        # 核心：使用Transformer建模agent交互
        # 输入投影：per-agent (action + trajectory_condition) -> hidden_dim
        self.input_proj = nn.Linear(action_dim + trajectory_latent_dim, hidden_dim)
        
        # Transformer Encoder（建模agent之间的协调）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=max(4, hidden_dim // 32),  # 动态调整head数量
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # 输出投影：hidden_dim -> action_dim (per-agent)
        self.output_proj = nn.Linear(hidden_dim, action_dim)
    
    def forward(
        self,
        x,
        t,
        returns=None,
        env_timestep=None,
        attention_masks=None,
        use_dropout=True,
        force_dropout=False,
        current_obs=None,
        **kwargs
    ):
        """
        前向传播（完全兼容DiffusionBackbone的接口）
        
        Args:
            x: [batch, n_agents, action_dim + trajectory_latent_dim]
               注意：trajectory_latent_dim已经是全局的（n_agents * 原始latent）
            t: [batch] timestep
            returns: [batch, 1] return conditioning (optional)
            current_obs: [batch, n_agents, obs_dim] current observation (optional)
            
        Returns:
            output: [batch, n_agents, action_dim] - per-agent actions
        """
        # 类型转换（与DiffusionBackbone保持一致）
        x = x.float()
        t = t.float()
        if returns is not None:
            returns = returns.float()
        if current_obs is not None:
            current_obs = current_obs.float()
        
        batch_size, n_agents, input_dim = x.shape
        assert n_agents == self.n_agents, f"Expected {self.n_agents} agents, got {n_agents}"
        
        # Time embedding（与DiffusionBackbone保持一致）
        t_emb = self.time_mlp(t.unsqueeze(-1))  # [batch, time_embed_dim]
        
        # Returns conditioning（与DiffusionBackbone保持一致）
        if self.returns_condition:
            if returns is not None and not force_dropout:
                returns_scalar = returns.float().view(returns.shape[0], -1).mean(dim=-1, keepdim=True)
                
                # Ensure returns_scalar is always [batch, 1]
                if returns_scalar.shape[-1] != 1:
                    returns_scalar = returns_scalar.mean(dim=-1, keepdim=True)
                
                returns_emb = self.returns_mlp(returns_scalar.float())
                
                # Training时随机dropout（CFG）
                if self.training:
                    mask = self.mask_dist.sample((batch_size,)).to(returns.device)
                    returns_emb = returns_emb * mask.unsqueeze(-1)
            else:
                returns_emb = torch.zeros(batch_size, self.time_embed_dim, device=x.device)
            
            t_emb = t_emb + returns_emb
        
        # Current observation conditioning（per-agent，与DiffusionBackbone保持一致）
        if current_obs is not None and self.observation_dim is not None:
            # current_obs: [batch, n_agents, obs_dim]
            obs_emb = self.obs_mlp(current_obs)  # [batch, n_agents, time_embed_dim]
        else:
            obs_emb = None
        
        # 输入投影：per-agent
        x_per_agent = self.input_proj(x)  # [batch, n_agents, hidden_dim]
        
        # 添加时间条件（广播到每个agent）
        time_condition = t_emb.unsqueeze(1).expand(-1, n_agents, -1)  # [batch, n_agents, time_embed_dim]
        
        # 添加观测条件（如果有）
        if obs_emb is not None:
            # 合并time和obs条件（拼接或相加，这里用相加以节省维度）
            # 如果维度不匹配，需要投影
            if self.time_embed_dim == self.hidden_dim:
                x_per_agent = x_per_agent + time_condition + obs_emb
            else:
                # 需要投影到hidden_dim
                combined_condition = time_condition + obs_emb  # [batch, n_agents, time_embed_dim]
                # 简单处理：通过线性层投影
                if not hasattr(self, 'condition_proj'):
                    self.condition_proj = nn.Linear(self.time_embed_dim, self.hidden_dim).to(x.device)
                condition_projected = self.condition_proj(combined_condition)
                x_per_agent = x_per_agent + condition_projected
        else:
            # 只有time条件
            if self.time_embed_dim == self.hidden_dim:
                x_per_agent = x_per_agent + time_condition
            else:
                if not hasattr(self, 'condition_proj'):
                    self.condition_proj = nn.Linear(self.time_embed_dim, self.hidden_dim).to(x.device)
                condition_projected = self.condition_proj(time_condition)
                x_per_agent = x_per_agent + condition_projected
        
        # Transformer处理（核心：建模agent之间的交互）
        x_transformed = self.transformer(x_per_agent)  # [batch, n_agents, hidden_dim]
        
        # 输出投影：per-agent actions
        output = self.output_proj(x_transformed)  # [batch, n_agents, action_dim]
        
        return output


if __name__ == "__main__":
    # 测试代码
    print("=== 测试 CentralizedDiffusionBackbone ===")
    
    batch_size = 4
    n_agents = 3
    action_dim = 2
    trajectory_latent_dim = 64
    observation_dim = 16
    horizon = 1
    
    # 创建模型（使用Attention版本）
    model_attn = CentralizedDiffusionBackbone(
        action_dim=action_dim,
        trajectory_latent_dim=trajectory_latent_dim,
        horizon=horizon,
        n_agents=n_agents,
        hidden_dim=128,
        n_layers=3,
        returns_condition=True,
        observation_dim=observation_dim,
        use_attention=True,
    )
    
    # 创建测试输入
    x = torch.randn(batch_size, n_agents, action_dim + trajectory_latent_dim)
    t = torch.randint(0, 100, (batch_size,))
    returns = torch.randn(batch_size, 1)
    current_obs = torch.randn(batch_size, n_agents, observation_dim)
    
    # 前向传播
    output_attn = model_attn(x, t, returns=returns, current_obs=current_obs)
    print(f"Input shape: {x.shape}")
    print(f"Output shape (Attention): {output_attn.shape}")
    assert output_attn.shape == (batch_size, n_agents, action_dim)
    
    # 创建模型（使用MLP版本）
    model_mlp = CentralizedDiffusionBackbone(
        action_dim=action_dim,
        trajectory_latent_dim=trajectory_latent_dim,
        horizon=horizon,
        n_agents=n_agents,
        hidden_dim=128,
        n_layers=3,
        returns_condition=True,
        observation_dim=observation_dim,
        use_attention=False,
    )
    
    output_mlp = model_mlp(x, t, returns=returns, current_obs=current_obs)
    print(f"Output shape (MLP): {output_mlp.shape}")
    assert output_mlp.shape == (batch_size, n_agents, action_dim)
    
    print("✅ 测试通过！")

