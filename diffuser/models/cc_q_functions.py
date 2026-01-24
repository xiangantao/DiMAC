"""
Q-function management module for CCDiffusion
Handles all Q-network related operations including CFCQL
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional


class QFunctionManager(nn.Module):
    """
    管理所有Q函数相关的网络和计算
    包括：Q网络、目标Q网络、模式Q网络、CFCQL计算
    """
    
    def __init__(
        self,
        q_input_dim: int,
        pattern_q_input_dim: int,
        hidden_dim: int,
        n_target_q_functions: int = 2,
        q_dropout: float = 0.1,
        # CFCQL parameters
        use_cfcql: bool = True,
        cfcql_alpha: float = 5.0,
        num_cfcql_samples: int = 10,
        cfcql_lse_temp: float = 1.0,
        use_counterfactual: bool = True,
        n_agents: int = 3,
        action_dim: int = 2,
    ):
        super().__init__()
        
        self.n_target_q_functions = n_target_q_functions
        self.use_cfcql = use_cfcql
        self.cfcql_alpha = cfcql_alpha
        self.num_cfcql_samples = num_cfcql_samples
        self.cfcql_lse_temp = cfcql_lse_temp
        self.use_counterfactual = use_counterfactual
        self.n_agents = n_agents
        self.action_dim = action_dim
        
        # Build Q-functions
        self.q_function = nn.ModuleList([
            self._build_q_network(q_input_dim, hidden_dim, q_dropout)
            for _ in range(n_target_q_functions)
        ])
        
        # Build target Q-functions
        self.target_q_functions = nn.ModuleList([
            self._build_q_network(q_input_dim, hidden_dim, q_dropout)
            for _ in range(n_target_q_functions)
        ])
        
        # Initialize target networks with same weights
        for i in range(n_target_q_functions):
            self.target_q_functions[i].load_state_dict(self.q_function[i].state_dict())
        
        # Build pattern Q-function
        self.pattern_q_function = self._build_pattern_q_network(
            pattern_q_input_dim, hidden_dim
        )
    
    def _build_q_network(self, input_dim: int, hidden_dim: int, dropout: float) -> nn.Module:
        """构建单个Q网络"""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Mish(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Mish(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
    
    def _build_pattern_q_network(self, input_dim: int, hidden_dim: int) -> nn.Module:
        """构建模式Q网络"""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )
    
    def compute_q_values(
        self, 
        obs_flat: torch.Tensor, 
        actions_flat: torch.Tensor, 
        trajectory_flat: torch.Tensor
    ) -> List[torch.Tensor]:
        """计算当前Q值（所有Q网络）"""
        q_input = torch.cat([obs_flat, actions_flat, trajectory_flat], dim=-1)
        q_values = [self.q_function[i](q_input) for i in range(self.n_target_q_functions)]
        return q_values
    
    def compute_target_q_values(
        self,
        next_obs_flat: torch.Tensor,
        next_actions_flat: torch.Tensor,
        next_trajectory_flat: torch.Tensor
    ) -> torch.Tensor:
        """计算目标Q值（使用目标网络）"""
        with torch.no_grad():
            next_q_input = torch.cat([next_obs_flat, next_actions_flat, next_trajectory_flat], dim=-1)
            next_q = [self.target_q_functions[i](next_q_input).detach() 
                     for i in range(self.n_target_q_functions)]
            q_nexts = torch.stack(next_q, dim=0)
        return q_nexts
    
    def compute_pattern_q_value(
        self,
        obs_flat: torch.Tensor,
        pattern_latents_flat: torch.Tensor,
        trajectory_flat: torch.Tensor
    ) -> torch.Tensor:
        """计算模式Q值"""
        pattern_q_input = torch.cat([obs_flat, pattern_latents_flat, trajectory_flat], dim=-1)
        return self.pattern_q_function(pattern_q_input)
    
    def compute_cfcql_conservative_penalty(
        self, 
        obs: torch.Tensor, 
        actions: torch.Tensor, 
        trajectory_conditions: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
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
    
    def update_target_networks(self, tau: float = 0.005):
        """软更新目标Q网络"""
        for i in range(self.n_target_q_functions):
            for target_param, param in zip(
                self.target_q_functions[i].parameters(), 
                self.q_function[i].parameters()
            ):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

