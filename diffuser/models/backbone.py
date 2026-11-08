import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn
from typing import Dict, Optional, Tuple
import numpy as np
import diffuser.utils as utils
from diffuser.models.helpers import Losses, apply_conditioning
from diffuser.models.decision_transformer import DecisionTransformer
import math


class PatternEncoder(nn.Module):
    """LSTM-based sequence model for encoding action patterns

        功能：将动作序列编码为潜在表示
        输入：动作序列 [batch_size, seq_len, action_dim]
        输出：编码后的潜在表示 [batch_size, latent_dim]
    """
    
    def __init__(
        self,
        action_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # Input projection
        self.input_proj = nn.Linear(action_dim, hidden_dim)
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Output dimension depends on bidirectional setting
        lstm_output_dim = hidden_dim
        
        # Output projection to latent dimension
        self.output_proj = nn.Linear(lstm_output_dim, latent_dim)
        
    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, action_dim] - sequence of actions
            
        Returns:
            latent: [batch_size, latent_dim] - encoded pattern representation
        """
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_proj(x)  # [batch_size, seq_len, hidden_dim]
        
        # LSTM encoding
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: [batch_size, seq_len, hidden_dim * (2 if bidirectional else 1)]
        final_hidden = h_n[-1]  # [batch_size, hidden_dim]
        
        # Project to latent dimension
        latent = self.output_proj(final_hidden)  # [batch_size, latent_dim]
        
        return latent


# ============ 新增：协调模块 ============

class FeatureEncoder(nn.Module):
    """编码 (obs, action) 为特征向量，用于协调机制"""
    
    def __init__(self, observation_dim, action_dim, hidden_dim=128, feature_dim=64):
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.feature_dim = feature_dim
        
        self.encoder = nn.Sequential(
            nn.Linear(observation_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, feature_dim),
        )
    
    def forward(self, obs, action):
        """
        Args:
            obs: [batch, n_agents, obs_dim]
            action: [batch, n_agents, action_dim]
        Returns:
            features: [batch, n_agents, feature_dim]
        """
        x = torch.cat([obs, action], dim=-1)
        return self.encoder(x)


class CrossAttentionAggregator(nn.Module):
    """通过Cross-Attention聚合其他agent的特征，实现协调"""
    
    def __init__(self, feature_dim=64, n_heads=4, dropout=0.1):
        super().__init__()
        self.feature_dim = feature_dim
        
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(feature_dim)
    
    def forward(self, features):
        """
        Args:
            features: [batch, n_agents, feature_dim]
        Returns:
            coordinated_features: [batch, n_agents, feature_dim]
        """
        # 每个agent对所有agent做attention（包括自己）
        # Query, Key, Value 都是 features
        attn_output, _ = self.attention(features, features, features)
        return self.norm(attn_output + features)  # 残差连接


class CoordinationPredictor(nn.Module):
    """用单个agent的信息预测协调特征（推理时使用）"""
    
    def __init__(self, observation_dim, action_dim, trajectory_latent_dim, 
                 time_embed_dim=32, hidden_dim=128, feature_dim=64):
        super().__init__()
        self.feature_dim = feature_dim
        
        # 时间嵌入
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.Mish(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        
        # 主网络：输入 = obs + action + trajectory_cond + time_emb
        input_dim = observation_dim + action_dim + trajectory_latent_dim + time_embed_dim
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, feature_dim),
        )
    
    def forward(self, obs, tau, action, t):
        """
        Args:
            obs: [batch, n_agents, obs_dim]
            tau: [batch, n_agents, trajectory_latent_dim]
            action: [batch, n_agents, action_dim]
            t: [batch] 时间步
        Returns:
            predicted_features: [batch, n_agents, feature_dim]
        """
        batch_size, n_agents, _ = obs.shape
        device = obs.device
        
        # 时间嵌入
        t_float = t.float().unsqueeze(-1)  # [batch, 1]
        t_emb = self.time_mlp(t_float)  # [batch, time_embed_dim]
        t_emb = t_emb.unsqueeze(1).expand(-1, n_agents, -1)  # [batch, n_agents, time_embed_dim]
        
        # 拼接所有输入
        x = torch.cat([obs, tau, action, t_emb], dim=-1)
        
        return self.predictor(x)

# ============ 协调模块结束 ============


class LSTMDecoder(nn.Module):
    """LSTM-based decoder for reconstructing trajectory sequences from latent representations
    
        功能：将潜在表示解码回轨迹序列
        输入：轨迹潜在表示 [batch, n_agents, trajectory_latent_dim]
        输出：重建的轨迹序列 [batch, history_horizon, n_agents, output_dim]
    """
    
    def __init__(
        self,
        trajectory_latent_dim: int,
        hidden_dim: int,
        history_horizon: int,
        output_dim: int,  # obs_dim + action_dim
        n_agents: int = 1,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.trajectory_latent_dim = trajectory_latent_dim
        self.hidden_dim = hidden_dim
        self.history_horizon = history_horizon
        self.output_dim = output_dim
        self.n_agents = n_agents
        self.num_layers = num_layers
        
        # 潜在表示到隐藏状态的映射
        self.latent_to_hidden = nn.Linear(trajectory_latent_dim, hidden_dim)
        
        # LSTM解码器
        self.lstm = nn.LSTM(
            input_size=output_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        
        # 隐藏状态到输出的映射
        self.hidden_to_output = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, trajectory_latent):
        """
        Args:
            trajectory_latent: [batch, n_agents, trajectory_latent_dim] - 轨迹潜在表示
            
        Returns:
            reconstructed: [batch, history_horizon, n_agents, output_dim] - 重建的轨迹序列
        """
        batch_size, n_agents, latent_dim = trajectory_latent.shape
        
        # 为每个智能体单独解码
        agent_reconstructions = []
        
        for agent_idx in range(n_agents):
            # 获取单个智能体的潜在表示
            agent_latent = trajectory_latent[:, agent_idx, :]  # [batch, latent_dim]
            
            # 初始化隐藏状态
            h_0 = self.latent_to_hidden(agent_latent)  # [batch, hidden_dim]
            c_0 = torch.zeros_like(h_0)
            
            # 逐步生成序列
            agent_outputs = []
            h_t = h_0
            c_t = c_0
            
            for t in range(self.history_horizon):
                # 使用前一步的输出作为输入（自回归）
                if t == 0:
                    input_t = torch.zeros(batch_size, self.output_dim, 
                                        device=trajectory_latent.device, dtype=trajectory_latent.dtype)
                else:
                    input_t = agent_outputs[-1]
                
                # LSTM前向传播
                # LSTM期望的隐藏状态格式: (num_layers, batch_size, hidden_size)
                h_t_expanded = h_t.unsqueeze(0)  # [1, batch_size, hidden_size]
                c_t_expanded = c_t.unsqueeze(0)  # [1, batch_size, hidden_size]
                
                # 如果LSTM有多层，需要扩展隐藏状态并确保连续性
                if self.num_layers > 1:
                    h_t_expanded = h_t_expanded.expand(self.num_layers, -1, -1).contiguous()
                    c_t_expanded = c_t_expanded.expand(self.num_layers, -1, -1).contiguous()
                else:
                    h_t_expanded = h_t_expanded.contiguous()
                    c_t_expanded = c_t_expanded.contiguous()
                
                output_t, (h_t_new, c_t_new) = self.lstm(input_t.unsqueeze(1), (h_t_expanded, c_t_expanded))
                output_t = output_t.squeeze(1)  # [batch, hidden_dim]
                
                # 更新隐藏状态，只保留最后一层的状态
                h_t = h_t_new[-1]  # [batch, hidden_dim]
                c_t = c_t_new[-1]  # [batch, hidden_dim]
                
                # 映射到输出
                output_t = self.hidden_to_output(output_t)  # [batch, output_dim]
                agent_outputs.append(output_t)
            
            # 堆叠为完整序列
            agent_reconstruction = torch.stack(agent_outputs, dim=1)  # [batch, history_horizon, output_dim]
            agent_reconstructions.append(agent_reconstruction)
        
        # 合并所有智能体的重建结果
        reconstructed = torch.stack(agent_reconstructions, dim=2)  # [batch, history_horizon, n_agents, output_dim]
        return reconstructed


class VAETrajectoryEncoder(nn.Module):
    """VAE-based trajectory encoder using DecisionTransformer as encoder and LSTM as decoder

        功能：使用VAE框架对轨迹进行编码和解码
        结构：
            编码器：使用DecisionTransformer将状态和动作序列编码为潜在表示
            VAE组件：均值网络和方差网络，用于生成潜在空间的分布参数
            解码器：使用LSTMDecoder从潜在表示重建轨迹
            损失函数：包括重建损失和KL散度损失
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        history_horizon: int,
        n_agents: int,
        trajectory_latent_dim: int = 64,
        hidden_dim: int = 128,
        beta: float = 1.0,  # KL divergence weight
        **kwargs
    ):
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.history_horizon = history_horizon
        self.n_agents = n_agents
        self.trajectory_latent_dim = trajectory_latent_dim
        self.hidden_dim = hidden_dim
        self.beta = beta
        
        # 使用DecisionTransformer作为编码器
        self.encoder = DecisionTransformer(
            state_dim=observation_dim,
            act_dim=action_dim,
            max_ep_len=history_horizon,
            n_head=kwargs.get('trajectory_num_heads', 4),
            n_layer=kwargs.get('trajectory_num_layers', 2),
            dropout=kwargs.get('trajectory_dropout', 0.1),
            n_embd=trajectory_latent_dim,
            hidden_size=trajectory_latent_dim,
        )
        
        # 使用LSTM作为解码器
        self.decoder = LSTMDecoder(
            trajectory_latent_dim=trajectory_latent_dim,
            hidden_dim=hidden_dim,
            history_horizon=history_horizon,
            output_dim=observation_dim + action_dim,
            n_agents=n_agents,
            num_layers=kwargs.get('decoder_num_layers', 2),
            dropout=kwargs.get('decoder_dropout', 0.1),
        )
        
        # VAE的均值和方差网络
        self.mu_net = nn.Linear(trajectory_latent_dim, trajectory_latent_dim)
        self.logvar_net = nn.Linear(trajectory_latent_dim, trajectory_latent_dim)
        
    def encode(self, trajectory, agent_idx=None):
        """
        Encode trajectory to latent representation
        Args:
            trajectory: [batch, history_horizon, n_agents, obs_dim + action_dim]
            agent_idx: Index of agent for decentralized mode
        Returns:
            mu: [batch, n_agents, trajectory_latent_dim] - 均值
            logvar: [batch, n_agents, trajectory_latent_dim] - 对数方差
        """
        batch_size = trajectory.shape[0]
        
        # 使用DecisionTransformer编码
        if agent_idx is not None:
            # 单代理模式
            agent_trajectory = trajectory[:, :, agent_idx, :]  # [batch, history_horizon, obs_dim + action_dim]
            obs = agent_trajectory[..., :self.observation_dim]
            actions = agent_trajectory[..., self.observation_dim:]
            latent = self.encoder.get_embeddings(obs, actions)  # [batch, trajectory_latent_dim]
            
            # 扩展到所有代理
            # csx疑问：这里所有代理的轨迹的潜在表示都是相同的，都来自agent_idx指定的那个代理，是不是有问题？
            latent = latent.unsqueeze(1).expand(-1, self.n_agents, -1)  # [batch, n_agents, trajectory_latent_dim]
        else:
            # 多代理模式
            latents = []
            for agent_idx in range(self.n_agents):
                agent_trajectory = trajectory[:, :, agent_idx, :]
                obs = agent_trajectory[..., :self.observation_dim]
                actions = agent_trajectory[..., self.observation_dim:]
                agent_latent = self.encoder.get_embeddings(obs, actions)
                latents.append(agent_latent)
            latent = torch.stack(latents, dim=1)  # [batch, n_agents, trajectory_latent_dim]
        
        # 计算均值和方差
        mu = self.mu_net(latent)
        logvar = self.logvar_net(latent)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick for VAE"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """
        Decode latent representation to trajectory
        Args:
            z: [batch, n_agents, trajectory_latent_dim] - 潜在表示
        Returns:
            reconstructed: [batch, history_horizon, n_agents, obs_dim + action_dim] - 重建轨迹
        """
        return self.decoder(z)
    
    def forward(self, trajectory, agent_idx=None):
        """
        VAE forward pass
        Args:
            trajectory: [batch, history_horizon, n_agents, obs_dim + action_dim]
            agent_idx: Index of agent for decentralized mode
        Returns:
            mu: [batch, n_agents, trajectory_latent_dim]
            logvar: [batch, n_agents, trajectory_latent_dim]
            z: [batch, n_agents, trajectory_latent_dim]
            reconstructed: [batch, history_horizon, n_agents, obs_dim + action_dim]
        """
        mu, logvar = self.encode(trajectory, agent_idx)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decode(z)
        
        return mu, logvar, z, reconstructed
    
    def get_embeddings(self, obs, actions):
        """
        Get trajectory embeddings (for compatibility with existing code)
        This method maintains the same interface as the original encoder
        """
        # 处理多智能体轨迹数据
        batch_size, seq_len, n_agents, obs_dim = obs.shape
        batch_size, seq_len, n_agents, action_dim = actions.shape
        
        # 为每个智能体单独编码，然后合并
        agent_embeddings = []
        for agent_idx in range(n_agents):
            agent_obs = obs[:, :, agent_idx, :]  # [batch, seq_len, obs_dim]
            agent_actions = actions[:, :, agent_idx, :]  # [batch, seq_len, action_dim]
            
            # 使用DecisionTransformer编码单个智能体
            agent_embedding = self.encoder.get_embeddings(agent_obs, agent_actions)
            agent_embeddings.append(agent_embedding)
        
        # 合并所有智能体的嵌入
        combined_embeddings = torch.stack(agent_embeddings, dim=1)  # [batch, n_agents, embedding_dim]
        return combined_embeddings
    
    def vae_loss(self, original_trajectory, reconstructed_trajectory, mu, logvar):
        """
        Compute VAE loss
        Args:
            original_trajectory: [batch, history_horizon, n_agents, obs_dim + action_dim]
            reconstructed_trajectory: [batch, history_horizon, n_agents, obs_dim + action_dim]
            mu: [batch, n_agents, trajectory_latent_dim]
            logvar: [batch, n_agents, trajectory_latent_dim]
        Returns:
            total_loss: Total VAE loss
            reconstruction_loss: Reconstruction loss
            kl_loss: KL divergence loss
        """
        # 重建损失
        reconstruction_loss = F.mse_loss(reconstructed_trajectory, original_trajectory)
        
        # KL散度损失
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # 总损失
        total_loss = reconstruction_loss + self.beta * kl_loss
        
        return total_loss, reconstruction_loss, kl_loss


class TrajectoryEncoder(nn.Module):
    """Sequence model for encoding historical trajectory sequences

        PS：chx的旧版轨迹编码器，已废弃！！！
        PS：chx的旧版轨迹编码器，已废弃！！！
        PS：chx的旧版轨迹编码器，已废弃！！！

        功能：将历史轨迹序列编码为压缩表示
        支持的模型：LSTM、GRU、Transformer
        输入：轨迹数据 [batch, history_horizon, n_agents, obs_dim + action_dim]
        输出：潜在表示 [batch, latent_dim]
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        history_horizon: int,
        n_agents: int,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        decentralized: bool = False,
        sequence_model: str = "transformer",  # "lstm", "gru", "transformer"
        num_layers: int = 2,
        num_heads: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.history_horizon = history_horizon
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.decentralized = decentralized
        self.sequence_model = sequence_model

        input_dim = observation_dim + action_dim

        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Sequence model
        if sequence_model == "lstm":
            self.sequence_encoder = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=True
            )
            # LSTM is bidirectional, so output size is 2 * hidden_dim
            sequence_output_dim = hidden_dim * 2
            
        elif sequence_model == "gru":
            self.sequence_encoder = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=True
            )
            # GRU is bidirectional, so output size is 2 * hidden_dim
            sequence_output_dim = hidden_dim * 2
            
        elif sequence_model == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                batch_first=True
            )
            self.sequence_encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers
            )
            sequence_output_dim = hidden_dim
            
        else:
            raise ValueError(f"Unsupported sequence model: {sequence_model}")
        
        # Output projection to latent dimension
        self.output_proj = nn.Sequential(
            nn.Linear(sequence_output_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        # Positional encoding for transformer (use fixed sinusoidal encoding)
        if sequence_model == "transformer":
            position = torch.arange(history_horizon).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, hidden_dim, 2) * (-math.log(10000.0) / hidden_dim))
            pe = torch.zeros(1, history_horizon, hidden_dim)
            pe[0, :, 0::2] = torch.sin(position * div_term)
            pe[0, :, 1::2] = torch.cos(position * div_term)
            self.register_buffer('pos_encoding', pe)
        
    def _encode_sequence_input(self, sequence_input):
        """Encode a single agent's history sequence."""
        sequence_input = sequence_input.float()

        # Input projection: [batch, seq_len, hidden_dim]
        x = self.input_proj(sequence_input)
        if self.sequence_model == "transformer":
            # Add positional encoding
            seq_len = x.shape[1]
            if seq_len <= self.history_horizon:
                x = x + self.pos_encoding[:, :seq_len, :]
            
            # Transformer encoding
            encoded = self.sequence_encoder(x)  # [batch, seq_len, hidden_dim]
            
            pooled = encoded.mean(dim=1)  # [batch, hidden_dim]
            
        elif self.sequence_model in ["lstm", "gru"]:
            # RNN encoding
            encoded, _ = self.sequence_encoder(x)  # [batch, seq_len, hidden_dim * 2]
            
            # Use the last hidden state (or could use mean/max pooling)
            pooled = encoded[:, -1, :]  # [batch, hidden_dim * 2]
        
        # Project to latent dimension
        latent = self.output_proj(pooled)  # [batch, latent_dim]
        
        return latent

    def forward(self, trajectory, agent_idx=None):
        """
        Encode historical trajectory sequence to compressed representation.
        trajectory:
            [batch, history_horizon, n_agents, obs_dim + action_dim] or
            [batch, history_horizon, obs_dim + action_dim]
        """
        if trajectory.dim() == 3:
            return self._encode_sequence_input(trajectory)

        if agent_idx is not None:
            return self._encode_sequence_input(trajectory[:, :, agent_idx, :])

        agent_latents = []
        for idx in range(trajectory.shape[2]):
            agent_latents.append(self._encode_sequence_input(trajectory[:, :, idx, :]))
        return torch.stack(agent_latents, dim=1)

    def get_embeddings(self, obs, actions):
        """
        Match the interface expected by the diffusion model:
            obs: [batch, history_horizon, n_agents, observation_dim]
            actions: [batch, history_horizon, n_agents, action_dim]
        """
        trajectory = torch.cat([obs, actions], dim=-1)
        return self.forward(trajectory)


class DiffusionBackbone(nn.Module):
    """
    Simplified diffusion backbone model for generating action latents
    This is a lightweight version that works directly with latent space

    输入：
        x：动作和轨迹条件 [batch, n_agents, action_dim + trajectory_latent_dim]
        t：时间步
        可选的回报和观测条件
        coordination_features：协调特征 [batch, n_agents, coordination_dim]（新增）
    输出：处理后的输出 [batch, n_agents, action_dim]
        特点：
        为每个智能体维护独立的参数
        支持时间嵌入、回报条件和观测条件
        支持协调特征条件（新增）
        多层处理结构，每层包含MLP、层归一化和dropout
    """
    agent_share_parameters = False  # 改为False，每个agent独立参数
    
    def __init__(
        self,
        action_dim: int,
        trajectory_latent_dim: int,
        horizon: int,
        n_agents: int,
        hidden_dim: int = 256,
        n_layers: int = 4,
        time_embed_dim: int = 32,
        decentralized: bool = False,  # New parameter for decentralized mode
        returns_condition: bool = False,  # Add returns conditioning support
        observation_dim: int = None,  # Add observation dimension for current_obs conditioning
        coordination_dim: int = 0,  # 新增：协调特征维度，0表示不使用
    ):
        super().__init__()
        self.action_dim = action_dim
        self.trajectory_latent_dim = trajectory_latent_dim
        self.horizon = horizon
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.decentralized = decentralized
        self.returns_condition = returns_condition
        self.observation_dim = observation_dim
        self.coordination_dim = coordination_dim  # 新增
        
        # Input dimension: per-agent action + trajectory condition
        # action_dim is the dimension for a single agent's action
        input_dim = action_dim + trajectory_latent_dim  ##xat改，改回每个代理预测自己的动作
        
        # Time embedding for each agent
        self.time_mlp = nn.Linear(1, time_embed_dim)

        
        # Returns conditioning for each agent
        if self.returns_condition:
            self.returns_mlp = nn.Linear(1, time_embed_dim)
            self.mask_dist = torch.distributions.Bernoulli(probs=0.9)  # Fixed: 0.9 prob to keep returns (CFG)
        
        # Current observation conditioning
        if self.observation_dim is not None:
            self.obs_mlp = nn.Linear(observation_dim, time_embed_dim)
        
        # 新增：协调特征投影
        if self.coordination_dim > 0:
            self.coord_mlp = nn.Linear(coordination_dim, time_embed_dim)
        
        # Input projection for each agent
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Independent processing layers for each agent
        # MLP input: hidden_dim + time_embed_dim + time_embed_dim + time_embed_dim (time + obs + coord conditions)
        # 新增：coordination condition 增加一个 time_embed_dim
        mlp_input_dim = hidden_dim + time_embed_dim + time_embed_dim + (time_embed_dim if coordination_dim > 0 else 0)
        self.agent_layers = nn.ModuleList([
            nn.ModuleList([
                nn.ModuleDict({
                    'mlp': nn.Sequential(
                        nn.Linear(mlp_input_dim, hidden_dim),
                        nn.LeakyReLU(),
                    ),
                    'layer_norm': nn.LayerNorm(hidden_dim),
                    'dropout': nn.Dropout(0.1)
                }) for _ in range(n_layers)
            ]) for _ in range(n_agents)
        ])
        
        # Output projection for each agent - now outputs only its own action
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
        coordination_features=None,  # 新增：协调特征
        **kwargs
    ):
        """
        Forward pass through diffusion backbone
        x: [batch, n_agents, action_dim + trajectory_latent_dim] for independent agent processing
        t: [batch] timestep
        returns: [batch, 1] return values for conditioning (optional)
        current_obs: [batch, n_agents, obs_dim] current observation for conditioning (optional)
        coordination_features: [batch, n_agents, coordination_dim] 协调特征 (optional, 新增)
        """
        # Ensure input is float32 to match model weights
        x = x.float()
        t = t.float()
        if returns is not None:
            returns = returns.float()
        if current_obs is not None:
            current_obs = current_obs.float()
        if coordination_features is not None:
            coordination_features = coordination_features.float()
            
        batch_size, n_agents, input_dim = x.shape
        
        # Process each agent independently
        outputs = []

        t_emb = self.time_mlp(t.unsqueeze(-1))  # [batch, time_embed_dim]
        
        # Returns conditioning
        if self.returns_condition:
            if returns is not None and not force_dropout:
                returns_scalar = returns.float().view(returns.shape[0], -1).mean(dim=-1, keepdim=True)  # [batch, 1]
                
                # Ensure returns_scalar is always [batch, 1]
                if returns_scalar.shape[-1] != 1:
                    returns_scalar = returns_scalar.mean(dim=-1, keepdim=True)
                
                # Compute returns embedding for this agent
                returns_emb = self.returns_mlp(returns_scalar.float())
                
                # During training, randomly drop out returns with probability 0.1 for CFG
                if self.training:
                    mask = self.mask_dist.sample((batch_size,)).to(returns.device)
                    # mask is 1 with prob 0.9 (keep returns), 0 with prob 0.1 (drop returns)
                    returns_emb = returns_emb * mask.unsqueeze(-1)
            else:
                # Zero out returns embedding when force_dropout or returns is None
                returns_emb = torch.zeros(batch_size, self.time_embed_dim, device=x.device)
        
            t_emb = t_emb + returns_emb
        
        # Current observation conditioning
        if current_obs is not None and self.observation_dim is not None:
            # current_obs: [batch, n_agents, obs_dim]
            # 为每个智能体单独处理观测
            obs_emb = self.obs_mlp(current_obs)  # [batch, n_agents, time_embed_dim]
            # 存储每个智能体的观测嵌入，稍后在循环中使用
            agent_obs_embs = obs_emb  # [batch, n_agents, time_embed_dim]
        
        # 新增：协调特征条件
        if coordination_features is not None and self.coordination_dim > 0:
            coord_emb = self.coord_mlp(coordination_features)  # [batch, n_agents, time_embed_dim]
            agent_coord_embs = coord_emb

        for agent_idx in range(n_agents):
            # Extract agent-specific input
            agent_x = x[:, agent_idx:agent_idx+1, :]  # [batch, 1, input_dim]

            agent_x = self.input_proj(agent_x)  # [batch, 1, hidden_dim]
            
            # Time condition (global for all agents)
            time_condition = t_emb.unsqueeze(1)  # [batch, 1, time_embed_dim]
            
            # Observation condition (per-agent specific)
            if current_obs is not None and self.observation_dim is not None:
                obs_condition = agent_obs_embs[:, agent_idx:agent_idx+1, :]  # [batch, 1, time_embed_dim]
            else:
                obs_condition = torch.zeros_like(time_condition)  # [batch, 1, time_embed_dim]
            
            # 新增：协调特征条件 (per-agent specific)
            if coordination_features is not None and self.coordination_dim > 0:
                coord_condition = agent_coord_embs[:, agent_idx:agent_idx+1, :]  # [batch, 1, time_embed_dim]
            else:
                coord_condition = None
            
            # Apply independent processing layers for this agent
            for layer in self.agent_layers[agent_idx]: ##xat改：obs_condition与time_condition concat起来 不是加起来
                # Concatenate all conditions: [agent_x, time_condition, obs_condition, coord_condition]
                if coord_condition is not None:
                    mlp_input = torch.cat([agent_x, time_condition, obs_condition, coord_condition], dim=-1)
                else:
                    mlp_input = torch.cat([agent_x, time_condition, obs_condition], dim=-1)
                agent_x = layer['layer_norm'](agent_x + layer['dropout'](layer['mlp'](mlp_input)))
            
            # Output projection for this agent - now outputs only its own action
            agent_output = self.output_proj(agent_x)  # [batch, 1, action_dim]
            outputs.append(agent_output)
        
        # Concatenate all agent outputs
        output = torch.cat(outputs, dim=1)  # [batch, n_agents, action_dim]
        #xat改：output,正规的joint actions，每个代理预测自己的动作
        return output 



# =========================
# 测试代码
# =========================
if __name__ == "__main__":
    import torch
    
    print("=== 测试多智能体轨迹建模组件 ===")
    
    # 设置测试参数
    batch_size = 512
    history_horizon = 5
    n_agents = 3
    observation_dim = 16
    action_dim = 2
    trajectory_latent_dim = 64
    pattern_latent_dim = 128
    
    print(f"测试配置:")
    print(f"  批次大小: {batch_size}")
    print(f"  历史长度: {history_horizon}")
    print(f"  智能体数量: {n_agents}")
    print(f"  观测维度: {observation_dim}")
    print(f"  动作维度: {action_dim}")
    print(f"  轨迹潜在维度: {trajectory_latent_dim}")
    print(f"  模式潜在维度: {pattern_latent_dim}")
    print()
    
    # 1. 测试PatternEncoder
    print("1. 测试PatternEncoder...")
    pattern_encoder = PatternEncoder(
        action_dim=action_dim,
        hidden_dim=64,
        latent_dim=pattern_latent_dim,
        num_layers=2,
        dropout=0.1,
        bidirectional=False
    )
    
    # 模拟单个智能体的动作序列输入 [batch_size, seq_len, action_dim]
    actions_seq = torch.randn(batch_size, history_horizon, action_dim)
    pattern_latent = pattern_encoder(actions_seq)
    print(f"   输入动作序列形状: {actions_seq.shape}")
    print(f"   输出模式潜在表示形状: {pattern_latent.shape}")
    print()
    
    # 2. 测试VAETrajectoryEncoder
    print("2. 测试VAETrajectoryEncoder...")
    vae_encoder = VAETrajectoryEncoder(
        observation_dim=observation_dim,
        action_dim=action_dim,
        history_horizon=history_horizon,
        n_agents=n_agents,
        trajectory_latent_dim=trajectory_latent_dim,
        hidden_dim=64,
        beta=1.0,
        trajectory_num_heads=4,
        trajectory_num_layers=2,
        trajectory_dropout=0.1,
        decoder_num_layers=2,
        decoder_dropout=0.1
    )
    
    # 模拟轨迹输入 [batch, history_horizon, n_agents, obs_dim + action_dim]
    trajectory_input = torch.randn(batch_size, history_horizon, n_agents, observation_dim + action_dim)
    
    # 前向传播
    mu, logvar, z, reconstructed = vae_encoder(trajectory_input)
    print(f"   输入轨迹形状: {trajectory_input.shape}")
    print(f"   编码均值形状: {mu.shape}")
    print(f"   编码方差形状: {logvar.shape}")
    print(f"   潜在表示形状: {z.shape}")
    print(f"   重建轨迹形状: {reconstructed.shape}")
    
    # 测试VAE损失
    total_loss, recon_loss, kl_loss = vae_encoder.vae_loss(trajectory_input, reconstructed, mu, logvar)
    print(f"   VAE总损失: {total_loss.item():.4f}")
    print()
    
    # 3. 测试DiffusionBackbone
    print("3. 测试DiffusionBackbone...")
    diffusion_backbone = DiffusionBackbone(
        action_dim=action_dim,
        trajectory_latent_dim=trajectory_latent_dim,
        horizon=1,
        n_agents=n_agents,
        hidden_dim=128,
        n_layers=2,
        time_embed_dim=32,
        decentralized=False,
        returns_condition=True,
        observation_dim=observation_dim
    )
    
    # 使用VAE编码器的潜在表示作为扩散模型的条件
    # 模拟扩散模型输入 [batch, n_agents, action_dim + trajectory_latent_dim]
    input_dim = action_dim + trajectory_latent_dim
    diffusion_input = torch.randn(batch_size, n_agents, input_dim)
    t = torch.randint(0, 100, (batch_size,))  # 时间步
    returns = torch.randn(batch_size, 1)  # 回报
    current_obs = torch.randn(batch_size, n_agents, observation_dim)  # 当前观测
    

    # 前向传播
    diffusion_output = diffusion_backbone(x=diffusion_input, t=t, returns=returns, current_obs=current_obs)
    print(f"   扩散模型输入形状: {diffusion_input.shape}")
    print(f"   时间步形状: {t.shape}")
    print(f"   回报形状: {returns.shape}")
    print(f"   当前观测形状: {current_obs.shape}")
    print(f"   扩散模型输出形状: {diffusion_output.shape}")
    print()
    
    print("=== 所有组件测试完成 ===")
