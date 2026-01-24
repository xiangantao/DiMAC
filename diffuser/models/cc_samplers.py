"""
Diffusion sampler module for CCDiffusion
Handles sampling and denoising operations
"""
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

import diffuser.utils as utils


class DiffusionSampler:
    """
    管理扩散模型的采样过程
    包括：DDPM采样、DDIM采样、条件采样
    """
    
    def __init__(
        self,
        model,  # CCDiffusion model instance
        n_timesteps: int = 1000,
        use_ddim_sample: bool = True,
        n_ddim_steps: int = 15,
        clip_denoised: bool = False,
        predict_epsilon: bool = True,
    ):
        self.model = model
        self.n_timesteps = int(n_timesteps)
        self.use_ddim_sample = use_ddim_sample
        self.n_ddim_steps = n_ddim_steps
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon
        
        # Initialize DDPM scheduler
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.n_timesteps,
            clip_sample=True,
            prediction_type="epsilon",
            beta_schedule="squaredcos_cap_v2",
        )
        
        # Initialize DDIM scheduler if needed
        if self.use_ddim_sample:
            self.set_ddim_scheduler(n_ddim_steps=n_ddim_steps)
    
    def set_ddim_scheduler(self, n_ddim_steps: int = 15):
        """设置DDIM调度器以实现更快的采样"""
        self.ddim_noise_scheduler = DDIMScheduler(
            num_train_timesteps=self.n_timesteps,
            clip_sample=True,
            prediction_type="epsilon",
            beta_schedule="squaredcos_cap_v2",
        )
        self.ddim_noise_scheduler.set_timesteps(n_ddim_steps)
        self.use_ddim_sample = True
        self.n_ddim_steps = n_ddim_steps
    
    def conditional_sample(
        self,
        cond: Dict[str, torch.Tensor],
        obs: Optional[torch.Tensor] = None,
        returns: Optional[torch.Tensor] = None,
        env_ts: Optional[torch.Tensor] = None,
        attention_masks: Optional[torch.Tensor] = None,
        verbose: bool = False,
        return_diffusion: bool = False,
        agent_idx: Optional[int] = None,
        enable_grad: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        条件采样 - 基于历史轨迹和当前观测生成动作
        
        Args:
            cond: 包含 "history_trajectory" 的字典
            obs: 当前观测
            returns: 回报条件（可选）
            env_ts: 环境时间步（可选）
            attention_masks: 注意力掩码（可选）
            verbose: 是否显示进度
            return_diffusion: 是否返回完整扩散过程
            agent_idx: 智能体索引（可选，用于去中心化模式）
            enable_grad: 是否启用梯度
            
        Returns:
            actions: 生成的动作
            如果 return_diffusion=True，还会返回 (pattern_latents, trajectory_condition)
        """
        batch_size = cond["history_trajectory"].shape[0]
        
        # Use context manager to control gradients
        context_manager = torch.enable_grad() if enable_grad else torch.no_grad()
        
        with context_manager:
            if "history_trajectory" in cond:
                # 统一编码历史轨迹，不包含当前观测
                trajectory_conditions = []
                for agent_idx in range(self.model.n_agents):
                    trajectory_condition = self.model.encode_trajectory(
                        cond["history_trajectory"], agent_idx=agent_idx
                    )
                    trajectory_conditions.append(trajectory_condition)
                trajectory_condition = torch.stack(trajectory_conditions, dim=1)  # [batch, n_agents, trajectory_latent_dim]
                batch_size = cond["history_trajectory"].shape[0]
            
                shape = (batch_size, self.model.n_agents, self.model.action_dim)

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
                model_output = self.model.get_model_output(
                    x, ts, trajectory_condition, returns, env_ts, attention_masks, current_obs=obs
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
                # Process each agent separately through pattern encoder
                pattern_latents_list = []
                for agent_idx in range(self.model.n_agents):
                    agent_diffusion = diffusion[:, :, agent_idx, :]  # [batch, seq, action_dim]
                    agent_pattern_latent = self.model.pattern_encoder(agent_diffusion)  # [batch, latent_dim]
                    pattern_latents_list.append(agent_pattern_latent)
                
                # Stack to get [batch, n_agents, latent_dim]
                pattern_latents = torch.stack(pattern_latents_list, dim=1)
                return actions, pattern_latents, trajectory_condition
            else:
                return actions
    
    def get_action(
        self,
        obs: torch.Tensor,
        history_trajectory: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        agent_idx: Optional[int] = None,
        returns: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        获取动作（推理时使用）
        
        Args:
            obs: [batch_size, n_agents, obs_dim] 观测
            history_trajectory: 历史轨迹
            deterministic: 是否使用确定性采样
            agent_idx: 智能体索引（去中心化执行时使用）
            returns: 回报条件（可选）
            
        Returns:
            actions: [batch_size, n_agents, action_dim] 生成的动作
        """
        with torch.no_grad():
            batch_size = obs.shape[0]
            device = obs.device
            cond = {"history_trajectory": history_trajectory}
            actions = self.conditional_sample(cond, obs, returns=returns, verbose=False)
            return actions





