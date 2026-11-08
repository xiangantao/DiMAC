import torch
import numpy as np
from ml_logger import logger
from .training import Trainer
from torch.utils.data import random_split  # csx改：导入数据集划分工具
from torch.utils.data.dataloader import DataLoader  # csx改：导入数据加载器
from tqdm import tqdm

class CCRLTrainer(Trainer):
    """
    Trainer for offline reinforcement learning using diffusion models
    This trainer only uses static datasets without environment interaction
    """
    
    def __init__(
        self,
        diffusion_model,
        dataset,
        renderer=None,
        target_update_freq=100,    # Target network update frequency
        val_split=0.2,  # csx改：验证集比例，默认20%
        **kwargs
    ):
        # 提取Q函数相关的参数，避免传递给父类
        q_weight_decay = float(kwargs.pop('q_weight_decay', 1e-4))  # 确保是浮点数
        q_dropout = float(kwargs.pop('q_dropout', 0.1))  # 确保是浮点数
        pattern_q_warmup_steps = kwargs.pop('pattern_q_warmup_steps', None)
        pattern_q_warmup_repeat = kwargs.pop('pattern_q_warmup_repeat', True)
        process_policy_decay_start = int(kwargs.pop('process_policy_decay_start', -1))
        process_policy_decay_factor = float(kwargs.pop('process_policy_decay_factor', 1.0))
        
        # 提取learning_rate参数（可能以不同名称传入）
        learning_rate = kwargs.get('learning_rate', kwargs.get('train_lr', 2e-5))
        
        super().__init__(diffusion_model, dataset, renderer, **kwargs)
        
        # 保存Q函数相关参数
        self.q_weight_decay = q_weight_decay
        self.q_dropout = q_dropout
        
        # 保存learning_rate以便后续使用
        self.learning_rate = learning_rate
        
        self.model = diffusion_model
        self.renderer = renderer
        self.target_update_freq = target_update_freq
        self.target_update_tau = kwargs.get('target_update_tau', 0.005)
        # 设备优先级：显式 device > Trainer 已解析的 train_device（可能是 npu:0）
        # 旧代码在这里硬编码 cuda/cpu，会把 run_scripts 选好的 npu 覆盖掉
        if kwargs.get('device') is not None:
            self.device = kwargs['device']
        elif not hasattr(self, 'device'):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.val_freq = kwargs.get('eval_freq', 500)  # 保存验证频率
        self.batch_size = kwargs.get('train_batch_size', 64)  # 保存批次大小
        
        # csx改：仅在dataset有效时执行数据集划分
        if dataset is not None:
            # csx改：划分训练集和验证集
            dataset_size = len(dataset)
            val_size = int(dataset_size * val_split)
            train_size = dataset_size - val_size
            
            # 划分数据集
            self.train_dataset, self.val_dataset = random_split(
                dataset, [train_size, val_size],
                generator=torch.Generator().manual_seed(42)  # 固定随机种子，确保可复现
            )
            
            # 创建训练集和验证集数据加载器
            self.train_dataloader = DataLoader(
                self.train_dataset, 
                batch_size=self.batch_size, 
                shuffle=True,
                drop_last=True
            )
            self.val_dataloader = DataLoader(
                self.val_dataset, 
                batch_size=self.batch_size, 
                shuffle=False,
                drop_last=True
            )
            
            # 初始化数据加载器迭代器
            self.train_loader_iter = iter(self.train_dataloader)
            self.val_loader_iter = iter(self.val_dataloader)
        else:
            # 评估模式下无需数据集划分
            self.train_dataloader = None
            self.val_dataloader = None
            self.train_loader_iter = None
            self.val_loader_iter = None
        
        # Separate optimizers for different components
        if hasattr(self.model, 'q_function'):
            # Unified Q-optimizer (used for both pretraining and main training)
            self.q_optimizer = torch.optim.Adam(
                [param for qf in self.model.q_function for param in qf.parameters()],
                lr=self.q_lr,
                weight_decay=self.q_weight_decay  # 使用保存的L2正则化系数
            )
            self.pattern_q_optimizer = torch.optim.Adam(
                self.model.pattern_q_function.parameters(), 
                lr=self.q_pattern_lr,
                weight_decay=self.q_weight_decay  # 使用保存的L2正则化系数
            )
            
            # Re-initialize self.optimizer to exclude Q-function parameters
            # This ensures Q functions are ONLY updated by their dedicated optimizers
            q_function_params = set()
            for qf in self.model.q_function:
                for param in qf.parameters():
                    q_function_params.add(id(param))
            for param in self.model.pattern_q_function.parameters():
                q_function_params.add(id(param))
            
            # Also exclude target Q functions
            if hasattr(self.model, 'target_q_functions'):
                for target_qf in self.model.target_q_functions:
                    for param in target_qf.parameters():
                        q_function_params.add(id(param))
            
            # Filter out Q-function parameters from self.optimizer
            policy_params = [p for p in self.model.parameters() if id(p) not in q_function_params]
            self.optimizer = torch.optim.Adam(policy_params, lr=self.learning_rate)
            
        else:
            self.q_optimizer = None
            self.pattern_q_optimizer = None
            
        # csx改：初始化训练和验证损失记录
        self.train_losses = []
        self.val_losses = []
        self.pattern_q_warmup_steps = pattern_q_warmup_steps
        self.pattern_q_warmup_repeat = pattern_q_warmup_repeat
        self._pattern_q_warmup_done = False
        self.base_policy_weight = float(getattr(self.model, 'policy_weight', 1.0))
        self.process_policy_decay_start = process_policy_decay_start
        self.process_policy_decay_factor = process_policy_decay_factor

    def _set_effective_policy_weight(self, step: int) -> float:
        effective_policy_weight = self.base_policy_weight
        if (
            self.process_policy_decay_start >= 0
            and step >= self.process_policy_decay_start
        ):
            effective_policy_weight = self.base_policy_weight * self.process_policy_decay_factor
        self.model.policy_weight = effective_policy_weight
        return effective_policy_weight

    def pretrain_coordination(self, n_train_steps):
        """预训练协调模块 + 扩散模型（带协调条件）- 只用高质量数据
        
        同时训练：
        1. feature_encoder: 编码 (obs, action) 特征
        2. cross_attention: 聚合其他agent的特征
        3. coordination_predictor: 预测协调特征
        4. diffusion backbone: 学会用协调特征去噪
        """
        # 检查是否启用了协调模块
        if not hasattr(self.model, 'coordination_dim') or self.model.coordination_dim <= 0:
            logger.print("Coordination module not enabled, skipping pretrain_coordination()")
            return
        
        self.model.train()
        
        # 协调模块参数
        coord_params = (
            list(self.model.feature_encoder.parameters()) +
            list(self.model.cross_attention.parameters()) +
            list(self.model.coordination_predictor.parameters())
        )
        
        # 去噪网络参数
        denoise_params = list(self.model.model.parameters())
        
        # 统一优化器
        all_params = coord_params + denoise_params
        optimizer = torch.optim.Adam(all_params, lr=1e-4)
        
        logger.print(f"Starting coordination + diffusion pretraining for {n_train_steps} steps")
        logger.print("Using HIGH QUALITY data only (returns_label == 1.0)")
        
        for step_idx in range(n_train_steps):
            try:
                batch = next(self.train_loader_iter)
            except StopIteration:
                self.train_loader_iter = iter(self.train_dataloader)
                batch = next(self.train_loader_iter)
            batch = self.batch_to_device(batch)
            
            # ============ 过滤：只用高质量数据 ============
            if 'returns_label' in batch:
                high_quality_mask = (batch['returns_label'].squeeze() == 1.0)
                
                # 跳过没有高质量样本的batch
                if high_quality_mask.sum() == 0:
                    continue
                
                # 过滤batch
                batch = {
                    k: v[high_quality_mask] if isinstance(v, torch.Tensor) and v.size(0) == high_quality_mask.size(0) else v
                    for k, v in batch.items()
                }
            # ============================================
            
            batch_size = batch['observations'].shape[0]
            obs = batch['observations'][:, -1]  # [batch, n_agents, obs_dim]
            expert_actions = batch['actions'][:, -1]  # [batch, n_agents, action_dim]
            
            # 随机时间步
            t = torch.randint(0, self.model.n_timesteps, (batch_size,), device=self.device)
            
            # 专家动作加噪
            noise = torch.randn_like(expert_actions)
            x_noisy = self.model.noise_scheduler.add_noise(expert_actions, noise, t)
            
            # 轨迹条件（冻结的VAE）
            with torch.no_grad():
                trajectory_cond = self.model.encode_trajectory(batch['history_trajectory'])
            
            # ============ 计算协调特征 ============
            # 编码特征
            features = self.model.feature_encoder(obs, x_noisy)
            fs_real = self.model.cross_attention(features)
            
            # 预测协调特征
            fs_pred = self.model.coordination_predictor(obs, trajectory_cond, x_noisy, t)
            
            # 协调损失（不detach fs_real，让cross_attention被训练）
            coord_loss = torch.nn.functional.mse_loss(fs_pred, fs_real)
            
            # ============ 计算扩散损失（带协调条件） ============
            # 使用预测的协调特征进行去噪（保持训练-推理一致）
            model_input = torch.cat([x_noisy, trajectory_cond], dim=-1)
            epsilon_pred = self.model.model(
                model_input, t,
                current_obs=obs,
                coordination_features=fs_pred,
            )
            
            # 扩散损失
            diffusion_loss = torch.nn.functional.mse_loss(epsilon_pred, noise)
            
            # ============ 总损失 ============
            total_loss = diffusion_loss + self.model.coord_weight * coord_loss
            
            # 更新
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            optimizer.step()
            
            if step_idx % 100 == 0:
                logger.print(
                    f"Coord+Diff pretrain {step_idx}/{n_train_steps}, "
                    f"diff_loss: {diffusion_loss.item():.4f}, coord_loss: {coord_loss.item():.4f}"
                )
        
        logger.print("Coordination + Diffusion pretraining completed")

    def pretrain_q_function(self, n_train_steps):
        """Pretrain Q-function with improved stability and diagnostics"""
        # Ensure model is in training mode
        self.model.train()
        
        # 🔥 Enable pretraining mode - uses reduced beta for faster learning
        self.model.q_pretraining_mode = True
        logger.print("Q pretraining mode enabled (using reduced beta for stability)")
        
        # 🔥 Collect initial statistics for diagnostics
        logger.print("=" * 60)
        logger.print("Q Pretraining Diagnostics")
        logger.print("=" * 60)
        
        try:
            diag_batch = next(self.train_loader_iter)
        except StopIteration:
            self.train_loader_iter = iter(self.train_dataloader)
            diag_batch = next(self.train_loader_iter)
        diag_batch = self.batch_to_device(diag_batch)
        
        # Log reward statistics
        rewards = diag_batch['rewards'][:, -1]
        logger.print(f"Reward stats: mean={rewards.mean():.4f}, std={rewards.std():.4f}, "
                    f"min={rewards.min():.4f}, max={rewards.max():.4f}")
        
        # Log initial Q values
        with torch.no_grad():
            traj_cond = self.model.encode_trajectory(diag_batch['history_trajectory'])
            obs_flat = diag_batch['observations'][:, -1].view(len(diag_batch['observations']), -1)
            actions_flat = diag_batch['actions'][:, -1].view(len(diag_batch['actions']), -1)
            traj_flat = traj_cond.view(len(traj_cond), -1)
            q_input = torch.cat([obs_flat, actions_flat, traj_flat], dim=-1)
            initial_q = self.model.q_function[0](q_input)
            logger.print(f"Initial Q values: mean={initial_q.mean():.4f}, std={initial_q.std():.4f}")
        
        logger.print("=" * 60)
        
        # Track best loss for early stopping indicator
        best_q_loss = float('inf')
        losses_history = []
        
        for step_idx in range(n_train_steps):
            try:
                warmup_batch = next(self.train_loader_iter)
            except StopIteration:
                self.train_loader_iter = iter(self.train_dataloader)
                warmup_batch = next(self.train_loader_iter)
            warmup_batch = self.batch_to_device(warmup_batch)
            
            # 🔥 Filter: Only use high-quality data (returns_label=1.0) for Q pretraining
            if 'returns_label' in warmup_batch:
                # Filter batches with returns_label=1.0 (high quality, normalized from 100)
                high_quality_mask = (warmup_batch['returns_label'].squeeze() == 1.0)
                
                # Skip batch if no high-quality samples
                if high_quality_mask.sum() == 0:
                    continue
                
                # Filter the batch to keep only high-quality samples
                warmup_batch = {
                    k: v[high_quality_mask] if isinstance(v, torch.Tensor) and v.size(0) == high_quality_mask.size(0) else v
                    for k, v in warmup_batch.items()
                }
            
            # 🔥 Use no_grad for trajectory encoding to prevent VAE interference
            with torch.no_grad():
                trajectory_conditions = self.model.encode_trajectory(warmup_batch['history_trajectory'])
            
            # Use unified Q-learning loss with trajectory encoding
            # 🔥 NOW passing history_trajectory for proper next-state trajectory encoding
            q_loss = self.model.q_learning_loss(
                obs=warmup_batch['observations'][:, -1],
                actions=warmup_batch['actions'][:, -1],
                rewards=warmup_batch['rewards'][:, -1],
                next_obs=warmup_batch['next_observations'][:, -1],
                next_actions=warmup_batch['next_actions'][:, -1],
                dones=warmup_batch['dones'][:, -1],
                trajectory_conditions=trajectory_conditions,
                history_trajectory=warmup_batch['history_trajectory']  # 🔥 NEW: pass raw history
            )
            
            self.q_optimizer.zero_grad()
            q_loss.backward()
            
            # 🔥 Gradient clipping to prevent instability
            torch.nn.utils.clip_grad_norm_(
                [p for qf in self.model.q_function for p in qf.parameters()],
                max_norm=10.0
            )
            
            self.q_optimizer.step()
            
            # Track loss
            losses_history.append(q_loss.item())
            if q_loss.item() < best_q_loss:
                best_q_loss = q_loss.item()
            
            # 🔥 Enhanced logging with diagnostics
            if step_idx % 100 == 0:
                # Calculate recent trend
                recent_losses = losses_history[-100:] if len(losses_history) >= 100 else losses_history
                avg_recent_loss = sum(recent_losses) / len(recent_losses)
                
                logger.print(f"Q pretrain step {step_idx}/{n_train_steps}, "
                           f"Q loss: {q_loss.item():.4f}, "
                           f"avg(last100): {avg_recent_loss:.4f}, "
                           f"best: {best_q_loss:.4f}")
                
                # Additional diagnostics every 500 steps
                if step_idx % 500 == 0 and step_idx > 0:
                    with torch.no_grad():
                        traj_cond = self.model.encode_trajectory(warmup_batch['history_trajectory'])
                        obs_flat = warmup_batch['observations'][:, -1].view(len(warmup_batch['observations']), -1)
                        actions_flat = warmup_batch['actions'][:, -1].view(len(warmup_batch['actions']), -1)
                        traj_flat = traj_cond.view(len(traj_cond), -1)
                        q_input = torch.cat([obs_flat, actions_flat, traj_flat], dim=-1)
                        q_pred = self.model.q_function[0](q_input)
                        logger.print(f"  → Q predictions: mean={q_pred.mean():.4f}, "
                                   f"std={q_pred.std():.4f}, "
                                   f"min={q_pred.min():.4f}, max={q_pred.max():.4f}")
            
            # 目标网络更新：早期版本这里额外乘了 5（频率）和 0.2（tau），
            # 导致 2000 步内目标网络几乎不动，Q 只能学到单步奖励。
            # 现在严格按 YAML 的 target_update_freq / target_update_tau 执行。
            if step_idx % max(1, int(self.target_update_freq)) == 0:
                self.model.update_target_network(tau=self.target_update_tau)

        # 🔥 Disable pretraining mode
        self.model.q_pretraining_mode = False
        logger.print("=" * 60)
        logger.print(f"Q-function pretraining completed. Best loss: {best_q_loss:.4f}")
        logger.print("Q pretraining mode disabled (using full beta for main training)")
        logger.print("=" * 60)

    def pretrain_trajectory_encoder(self, n_train_steps):
        """Legacy entry point kept for compatibility with old scripts."""
        if not hasattr(self.model, "trajectory_encoder"):
            logger.print("No trajectory encoder found; skipping encoder pretraining.")
            return
        if not hasattr(self.model.trajectory_encoder, "vae_loss"):
            logger.print(
                "Trajectory encoder is deterministic; skipping VAE-style pretraining."
            )
            return
        # 确保模型在训练模式
        self.model.train()
        
        # 创建VAE优化器
        vae_optimizer = torch.optim.Adam(
            self.model.trajectory_encoder.parameters(),
            lr=self.model.trajectory_encoder.beta * 0.001  # 使用beta作为学习率缩放
        )
        
        logger.print(f"Starting VAE trajectory encoder pretraining for {n_train_steps} steps")
        
        for step_idx in range(n_train_steps):
            try:
                batch = next(self.train_loader_iter)
            except StopIteration:
                self.train_loader_iter = iter(self.train_dataloader)
                batch = next(self.train_loader_iter)
            batch = self.batch_to_device(batch)
            
            # 获取历史轨迹数据
            history_trajectory = batch['history_trajectory']  # [batch, history_horizon, n_agents, obs_dim + action_dim]
            
            # VAE前向传播
            mu, logvar, z, reconstructed = self.model.trajectory_encoder(history_trajectory)
            
            # 计算VAE损失
            vae_loss, reconstruction_loss, kl_loss = self.model.trajectory_encoder.vae_loss(
                history_trajectory, reconstructed, mu, logvar
            )
            
            # 反向传播
            vae_optimizer.zero_grad()
            vae_loss.backward()
            vae_optimizer.step()
            
            if step_idx % 100 == 0:
                logger.print(f"VAE pretrain step {step_idx}/{n_train_steps}, "
                           f"VAE loss: {vae_loss.item():.4f}, "
                           f"Recon loss: {reconstruction_loss.item():.4f}, "
                           f"KL loss: {kl_loss.item():.4f}")
        
        logger.print("VAE trajectory encoder pretraining completed")
        
        # 冻结编码器参数
        for param in self.model.trajectory_encoder.parameters():
            param.requires_grad = False
        logger.print("Trajectory encoder parameters frozen")

    def train(self, n_train_steps):
        """Training loop for offline RL"""
        # Ensure model is in training mode
        self.model.train()
        
        # VAE轨迹编码器预训练已在主循环前完成
        
        # Initialize epoch tracking
        epoch_losses = []
        epoch_metrics = {}
        
        for step_idx in tqdm(range(n_train_steps)):
            # Initialize for this training step
            step_losses = []  # Store loss for each gradient accumulation step
            step_infos = {}   # Store all metrics for this step
            accumulated_q_loss = None
            effective_policy_weight = self._set_effective_policy_weight(self.step)
            
            # # Q-function warm-up for the first step (原有代码保留)(现在纯行为克隆，这段先不要，浪费时间)
            should_run_pattern_q_warmup = (
                step_idx == 0
                and self.q_optimizer is not None
                and (self.pattern_q_warmup_repeat or not self._pattern_q_warmup_done)
            )
            if should_run_pattern_q_warmup:
                q_warmup_steps = self.pattern_q_warmup_steps
                if q_warmup_steps is None:
                    q_warmup_steps = n_train_steps // 2
                q_warmup_steps = int(q_warmup_steps)
                if q_warmup_steps > 0:
                    for warmup_i in range(q_warmup_steps):
                        try:
                            warmup_batch = next(self.train_loader_iter)
                        except StopIteration:
                            self.train_loader_iter = iter(self.train_dataloader)
                            warmup_batch = next(self.train_loader_iter)
                        warmup_batch = self.batch_to_device(warmup_batch)
                        pattern_q_loss, _ = self.model.compute_pattern_q_loss(**warmup_batch)
                        self.pattern_q_optimizer.zero_grad()
                        pattern_q_loss.backward()
                        self.pattern_q_optimizer.step()
                        if warmup_i % 100 == 0:
                            logger.print(f"Pattern Q warm-up step {warmup_i}/{q_warmup_steps}")
                    logger.print(f"Pattern Q-function warm-up completed after {q_warmup_steps} steps")
                    self.pattern_q_optimizer.zero_grad()
                self._pattern_q_warmup_done = True
            scale_loss_sum = 0    
            for i in range(self.gradient_accumulate_every):
                # csx改：获取训练数据（修改原有数据加载方式，next(迭代器)而不是next(dataloader)）
                # batch = next(self.dataloader)
                # batch = self.batch_to_device(batch)
                try:
                    batch = next(self.train_loader_iter)
                except StopIteration:
                    self.train_loader_iter = iter(self.train_dataloader)
                    batch = next(self.train_loader_iter)
                batch = self.batch_to_device(batch)
                
                # Check if model supports decentralized training
                if hasattr(self.model, 'decentralized') and self.model.decentralized:
                    # Decentralized training: iterate over all agents for individual losses
                    agent_loss_tensors = []
                    batch_infos = {}  # Info for this batch

                    # Compute loss for specific agent (without Q-learning and policy optimization)
                    agent_loss, agent_info = self.model.loss(**batch)
                    scale_agent_loss = agent_loss / self.gradient_accumulate_every
                    scale_loss_sum += scale_agent_loss
                    
                    # 记录行为克隆损失到step_losses，确保后续均值计算有效
                    
                    
                    # # csx改：现在纯行为克隆，这些损失都可以不要，直接把 agent_loss.item() 加到 step_losses 就行
                    # step_losses.append(agent_loss.item())

                    batch_infos = agent_info
                    batch_total_loss = agent_loss

                    
                    # # Compute Q-learning and policy losses for all agents (centralized)
                    pattern_q_loss, policy_loss, q_p_info = self.model.compute_q_and_policy_losses(**batch)
                    
                    # Scale policy loss for gradient accumulation (add to main loss)
                    scale_policy_loss = policy_loss / self.gradient_accumulate_every
                    scale_loss_sum += scale_policy_loss
                    
                    # Accumulate pattern_q_loss separately (will be handled separately)
                    scale_q_loss = pattern_q_loss / self.gradient_accumulate_every
                    if 'pattern_q_loss' not in step_infos:
                        step_infos['pattern_q_loss'] = []
                    step_infos['pattern_q_loss'].append(scale_q_loss.item())
                    
                    # Store scaled Q loss for later backward
                    if i == 0:  # First accumulation step
                        accumulated_q_loss = scale_q_loss
                    else:
                        accumulated_q_loss += scale_q_loss

                    # # Total loss for this batch (only BC loss for logging, policy_loss trains separately)
                    # batch_total_loss += policy_loss  # Commented: policy_loss should not be in total_loss
                    batch_q_loss = pattern_q_loss

                    # # Accumulate Q and policy infos
                    for key, val in q_p_info.items():
                        if key not in batch_infos:
                            batch_infos[key] = []
                        batch_infos[key].append(val)
                    
                    # # Store loss for this batch
                    step_losses.append(batch_total_loss.item())
                    
                    # # Average batch infos across agents and accumulate for this step
                    for key, val_list in batch_infos.items():
                        if key not in step_infos:
                            step_infos[key] = []
                        avg_val = np.mean(val_list)
                        
                        step_infos[key].append(avg_val)

            # Backward for main losses (diffusion + BC + policy)
            self.optimizer.zero_grad()
            scale_loss_sum.backward()

            # Backward for pattern_q_loss before any optimizer step to avoid
            # version mismatch errors on shared modules such as pattern encoders.
            if accumulated_q_loss is not None and accumulated_q_loss.requires_grad:
                self.pattern_q_optimizer.zero_grad()
                accumulated_q_loss.backward()

            # Update main model parameters (policy network only)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()

            # Step pattern Q optimizer after gradients are accumulated.
            if accumulated_q_loss is not None and accumulated_q_loss.requires_grad:
                self.pattern_q_optimizer.step()
                self.pattern_q_optimizer.zero_grad()
            
            # Calculate final metrics for this step
            step_loss = np.mean(step_losses)  # Average loss across gradient accumulation steps
            
            # Average all accumulated infos across gradient accumulation steps
            final_infos = {}
            for key, val_list in step_infos.items():
                final_infos[key] = np.mean(val_list)
            
            # Add total loss to final infos
            final_infos['total_loss'] = step_loss
            final_infos['effective_policy_weight'] = effective_policy_weight
            
            # Collect epoch data
            epoch_losses.append(step_loss)
            for key, val in final_infos.items():
                if key not in epoch_metrics:
                    epoch_metrics[key] = []
                epoch_metrics[key].append(val)
            
            # Target network update (for main Q-function)
            if self.step % self.target_update_freq == 0:
                self.model.update_target_network(tau=self.target_update_tau)
            
            # EMA update
            if self.step % self.update_ema_every == 0:
                self.step_ema()

            # Checkpointing
            if self.step % self.save_freq == 0:
                self.save()

            # Evaluation
            if self.eval_freq > 0 and self.step % self.eval_freq == 0:
                logger.print(f"[ OfflineRLTrainer ] Running evaluation at step {self.step}", color="green")
                if self.evaluator is not None:
                    # Set model to evaluation mode before evaluation
                    self.model.eval()
                    if hasattr(self, 'ema_model'):
                        self.ema_model.eval()
                    
                    self.evaluate()
                    
                    # Set model back to training mode after evaluation
                    self.model.train()
                    
                    logger.print(f"[ OfflineRLTrainer ] Evaluation completed at step {self.step}", color="green")
                else:
                    logger.print(f"[ OfflineRLTrainer ] Warning: evaluator is None, skipping evaluation", color="yellow")

            # Logging
            if self.step % self.log_freq == 0:
                infos_str = " | ".join(
                    [f"{key}: {val:8.4f}" for key, val in final_infos.items()]
                )
                
                full_log = f"{self.step}: {step_loss:8.4f} | {infos_str}"
                    
                logger.print(full_log)
                
                # Log metrics
                metrics = {k: v.detach().item() if torch.is_tensor(v) else v for k, v in final_infos.items()}
                
                logger.log(
                    step=self.step, 
                    loss=step_loss, 
                    **metrics,
                    flush=True
                )

            # Sampling and visualization
            if self.sample_freq and self.step % self.sample_freq == 0:
                # Set model to evaluation mode for sampling
                self.model.eval()
                if hasattr(self, 'ema_model'):
                    self.ema_model.eval()
                
                self.render_samples()
                
                # Set model back to training mode
                self.model.train()

            # csx改：定期进行验证
            # val_freq 由 eval_freq 传入，YAML 里 eval_freq: 0 时为 0，需要跳过以免除零
            if self.val_freq and step_idx % self.val_freq == 0 and step_idx > 0:
                val_loss = self.validate()
                self.val_losses.append(val_loss)
                
                # 记录并打印训练损失和验证损失
                avg_train_loss = np.mean(epoch_losses[-self.val_freq:]) if epoch_losses else 0
                logger.print(f"验证是否过拟合：Step {step_idx}: Train Loss = {avg_train_loss:.4f}, Val Loss = {val_loss:.4f}")
                
                # 检测过拟合：如果验证损失比训练损失高太多，发出警告
                if val_loss > avg_train_loss * 1.5:
                    logger.print(f"⚠️ 可能存在过拟合：训练损失 {avg_train_loss:.4f}, 验证损失 {val_loss:.4f}", color="red")
                
                # 记录到日志
                logger.log(
                    step=step_idx,
                    train_loss=avg_train_loss,
                    val_loss=val_loss,
                    flush=True
                )

            self.step += 1
            
        # Save epoch statistics to CSV
        self._save_epoch_stats_to_csv(epoch_losses, epoch_metrics, n_train_steps)


    
    

    def _save_epoch_stats_to_csv(self, epoch_losses, epoch_metrics, n_train_steps):
        """Save epoch statistics to CSV file"""
        import csv
        import os
        
        # # Calculate averages
        avg_loss = np.mean(epoch_losses)
        avg_metrics = {}
        for key, values in epoch_metrics.items():
            avg_metrics[key] = np.mean(values)
        
        # Create CSV data
        csv_data = {
            'epoch': self.step // n_train_steps,
            **avg_metrics
        }
        
        # CSV file path
        csv_path = os.path.join(self.bucket, logger.prefix, 'epoch_stats.csv')
        
        # Check if file exists to determine if we need to write headers
        file_exists = os.path.exists(csv_path)
        
        # Write to CSV
        with open(csv_path, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=csv_data.keys())
            
            # Write header if this is a new file
            if not file_exists:
                writer.writeheader()
            
            # Write data
            writer.writerow(csv_data)
        
        logger.print(f"Epoch statistics saved to {csv_path}")
        logger.print(f"Epoch {csv_data['epoch']}: Average loss = {avg_loss:.4f}")
    
    def batch_to_device(self, batch):
        """Convert batch to device"""
        if isinstance(batch, dict):
            return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        else:
            return batch.to(self.device)
    
    
    def validate(self):
        """csx改：使用验证集评估模型性能"""
        self.model.eval()  # 设置为评估模式
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():  # 禁用梯度计算
            for batch in self.val_dataloader:
                batch = self.batch_to_device(batch)
                
                # 计算验证损失（与训练损失计算方式一致）
                agent_loss, _ = self.model.loss(**batch)
                pattern_q_loss, policy_loss, _ = self.model.compute_q_and_policy_losses(** batch)
                
                total_loss += (agent_loss + pattern_q_loss + policy_loss).item()
                num_batches += 1
                
                # 限制验证集批次数量，避免验证时间过长
                if num_batches >= 10:
                    break
        
        avg_val_loss = total_loss / num_batches if num_batches > 0 else 0
        self.model.train()  # 恢复训练模式
        return avg_val_loss    
