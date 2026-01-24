import argparse
import os
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import diffuser.utils as utils
from diffuser.utils.launcher_util import build_config_from_dict

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, "r") as spec_file:
        spec_string = spec_file.read()
        exp_specs = yaml.load(spec_string, Loader=yaml.FullLoader)
    return build_config_from_dict(exp_specs)

def main(Config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    utils.set_seed(Config.seed)
    dataset_extra_kwargs = dict()

    # configs that does not exist in old yaml files
    Config.discrete_action = getattr(Config, "discrete_action", False)
    Config.state_loss_weight = getattr(Config, "state_loss_weight", None)
    Config.opponent_loss_weight = getattr(Config, "opponent_loss_weight", None)
    Config.use_seed_dataset = getattr(Config, "use_seed_dataset", False)
    Config.residual_attn = getattr(Config, "residual_attn", True)
    Config.use_temporal_attention = getattr(Config, "use_temporal_attention", True)
    Config.env_ts_condition = getattr(Config, "env_ts_condition", False)
    Config.use_return_to_go = getattr(Config, "use_return_to_go", False)
    Config.joint_inv = getattr(Config, "joint_inv", False)
    Config.use_zero_padding = getattr(Config, "use_zero_padding", True)
    Config.use_inv_dyn = getattr(Config, "use_inv_dyn", True)
    Config.pred_future_padding = getattr(Config, "pred_future_padding", False)
    
    # VAE+Diffusion RL specific configs
    Config.trajectory_latent_dim = getattr(Config, "trajectory_latent_dim", 128)
    Config.vae_weight = getattr(Config, "vae_weight", 1.0)
    Config.rl_learning_rate = getattr(Config, "rl_learning_rate", 3e-4)
    Config.reward_scale = getattr(Config, "reward_scale", 1.0)
    Config.policy_gradient_weight = getattr(Config, "policy_gradient_weight", 1.0)
    Config.value_function_weight = getattr(Config, "value_function_weight", 0.5)
    Config.entropy_weight = getattr(Config, "entropy_weight", 0.01)
    Config.use_value_function = getattr(Config, "use_value_function", True)
    Config.replay_buffer_size = getattr(Config, "replay_buffer_size", 100000)
    Config.target_update_freq = getattr(Config, "target_update_freq", 1000)
    Config.online_training = getattr(Config, "online_training", False)
    Config.rl_warmup_steps = getattr(Config, "rl_warmup_steps", 10000)
    Config.rl_collect_freq = getattr(Config, "rl_collect_freq", 1000)
    Config.rl_collect_steps = getattr(Config, "rl_collect_steps", 100)
    Config.rl_update_freq = getattr(Config, "rl_update_freq", 100)
    Config.offline_rl_weight = getattr(Config, "offline_rl_weight", 1.0)
    Config.online_rl_weight = getattr(Config, "online_rl_weight", 1.0)
    
    if not hasattr(Config, "agent_condition_type"):
        if Config.decentralized_execution:
            Config.agent_condition_type = "single"
        else:
            Config.agent_condition_type = "all"
    
    # 创建日志目录
    log_dir = os.path.join(Config.log_dir, "vae_trajectory_training")
    os.makedirs(log_dir, exist_ok=True)
    
    # 加载数据集
    dataset_config = utils.Config(
        "datasets.VAESequenceDataset",  # Use VAE dataset
        savepath="dataset_config.pkl",
        env_type=Config.env_type,
        env=Config.dataset,
        n_agents=Config.n_agents,
        horizon=Config.horizon,
        history_horizon=Config.history_horizon,
        normalizer=Config.normalizer,
        preprocess_fns=Config.preprocess_fns,
        max_n_episodes=Config.max_n_episodes,
        use_padding=Config.use_padding,
        use_action=Config.use_action,
        discrete_action=Config.discrete_action,
        max_path_length=Config.max_path_length,
        include_returns=Config.returns_condition,
        include_env_ts=Config.env_ts_condition,
        returns_scale=Config.returns_scale,
        discount=Config.discount,
        termination_penalty=Config.termination_penalty,
        agent_share_parameters=utils.config.import_class(
            Config.model
        ).agent_share_parameters,
        use_seed_dataset=Config.use_seed_dataset,
        seed=Config.seed,
        use_inv_dyn=Config.use_inv_dyn,
        decentralized_execution=Config.decentralized_execution,
        use_zero_padding=Config.use_zero_padding,
        agent_condition_type=Config.agent_condition_type,
        pred_future_padding=Config.pred_future_padding,
        **dataset_extra_kwargs,
    )
    
    dataset = dataset_config()
    
    # 创建数据加载器
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    # 控制台终端输出：
    # [ datasets/buffer ] Finalized replay buffer | 12500 episodes
    # [ datasets/buffer ] Fields:
    # observations: (12500, 25, 3, 16)
    # actions: (12500, 25, 3, 2)
    # rewards: (12500, 27, 3, 1)
    # terminals: (12500, 27, 3, 1)
    # timeouts: (12500, 25, 3, 1)
    # normed_observations: (12500, 27, 3, 16)
    # normed_actions: (12500, 27, 3, 2)、
    # csx疑问：为何observations和action的第二个维度（history_horizon）都是25，但是rewards和terminals都是27？
    # GPT解答：这个现象是正常的，在强化学习数据集中经常会遇到这种情况，额外的两个时间步可能包含初始状态的奖励信息（初始奖励）和轨迹结束信息（最终的任务完成奖励）

    
    # 创建VAE轨迹编码器模型
    from diffuser.models.backbone import VAETrajectoryEncoder
    
    # dummy_batch 仅仅用于获取观测和动作维度信息，以初始化模型，后面真正取数据是for循环里的 batch = next(iter(dataloader))
    dummy_batch = next(iter(dataloader))
    observations = dummy_batch["observations"]
    actions = dummy_batch["actions"]
    
    observation_dim = observations.shape[-1]
    action_dim = actions.shape[-1]
    
    model = VAETrajectoryEncoder(
        observation_dim=observation_dim,
        action_dim=action_dim,
        history_horizon=Config.history_horizon,
        n_agents=Config.n_agents,
        trajectory_latent_dim=Config.trajectory_latent_dim,
        hidden_dim=Config.backbone_hidden_dim,
        beta=Config.vae_beta if hasattr(Config, 'vae_beta') else 1.0,
        trajectory_num_heads=Config.trajectory_num_heads,
        trajectory_num_layers=Config.trajectory_num_layers,
        trajectory_dropout=Config.trajectory_dropout,
        decoder_num_layers=Config.decoder_num_layers if hasattr(Config, 'decoder_num_layers') else 2,
        decoder_dropout=Config.decoder_dropout if hasattr(Config, 'decoder_dropout') else 0.1,
    )
    
    model = model.to(Config.device)
    
    # 创建优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.vae_learning_rate)
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, 
        step_size=Config.vae_lr_step_size if hasattr(Config, 'vae_lr_step_size') else 1000, 
        gamma=Config.vae_lr_gamma if hasattr(Config, 'vae_lr_gamma') else 0.9
    )
    
    # 训练循环
    train_losses = []
    reconstruction_losses = []
    kl_losses = []
    
    print(f"开始训练VAE轨迹编码器，共{Config.vae_pretrain_steps}步")
    
    progress_bar = tqdm(range(Config.vae_pretrain_steps))
    for step in progress_bar:
        try:
            batch = next(iter(dataloader))
        except StopIteration:
            # 重新开始数据加载
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=Config.batch_size,
                shuffle=True,
                num_workers=4,
                pin_memory=True
            )
            batch = next(iter(dataloader))
        
        # 准备数据
        observations = batch["observations"].to(Config.device)  # [batch, history_horizon, n_agents, obs_dim]
        actions = batch["actions"].to(Config.device)  # [batch, history_horizon, n_agents, action_dim]
        
        # 组合轨迹数据 [batch, history_horizon, n_agents, obs_dim + action_dim]
        trajectory = torch.cat([observations, actions], dim=-1)
        
        # 前向传播
        optimizer.zero_grad()
        mu, logvar, z, reconstructed = model(trajectory)
        
        # 计算损失
        total_loss, recon_loss, kl_loss = model.vae_loss(trajectory, reconstructed, mu, logvar)
        
        # 反向传播
        total_loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        # 优化步骤
        optimizer.step()
        scheduler.step()
        
        # 记录损失
        train_losses.append(total_loss.item())
        reconstruction_losses.append(recon_loss.item())
        kl_losses.append(kl_loss.item())
        
        # 更新进度条
        progress_bar.set_description(
            f"Total Loss: {total_loss.item():.4f}, "
            f"Recon Loss: {recon_loss.item():.4f}, "
            f"KL Loss: {kl_loss.item():.4f}"
        )
        
        # 定期保存模型和日志
        if (step + 1) % Config.save_freq == 0:
            # 保存模型
            model_save_path = os.path.join(log_dir, f"vae_trajectory_model_step_{step+1}.pt")
            torch.save({
                'step': step + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'total_loss': total_loss.item(),
                'recon_loss': recon_loss.item(),
                'kl_loss': kl_loss.item(),
            }, model_save_path)
            
            # 保存损失日志
            log_save_path = os.path.join(log_dir, f"training_logs_step_{step+1}.txt")
            with open(log_save_path, 'w') as f:
                f.write("Step\tTotal_Loss\tReconstruction_Loss\tKL_Loss\n")
                for i in range(len(train_losses)):
                    f.write(f"{i+1}\t{train_losses[i]:.6f}\t{reconstruction_losses[i]:.6f}\t{kl_losses[i]:.6f}\n")
            
            print(f"\n模型和日志已保存至: {log_dir}")
    
    # 绘制损失曲线
    plot_losses(train_losses, reconstruction_losses, kl_losses, log_dir)
    
    # 保存最终模型
    final_model_path = os.path.join(log_dir, "vae_trajectory_model_final.pt")
    torch.save(model.state_dict(), final_model_path)
    
    # 保存最终日志
    final_log_path = os.path.join(log_dir, "training_logs_final.txt")
    with open(final_log_path, 'w') as f:
        f.write("Step\tTotal_Loss\tReconstruction_Loss\tKL_Loss\n")
        for i in range(len(train_losses)):
            f.write(f"{i+1}\t{train_losses[i]:.6f}\t{reconstruction_losses[i]:.6f}\t{kl_losses[i]:.6f}\n")
    
    print(f"训练完成！最终模型保存至: {final_model_path}")
    print(f"训练日志保存至: {final_log_path}")

def plot_losses(total_losses, recon_losses, kl_losses, log_dir):
    """绘制训练损失曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('VAE Trajectory Encoder Training Losses')
    
    # 总损失
    axes[0, 0].plot(total_losses)
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Steps')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True)
    
    # 重建损失
    axes[0, 1].plot(recon_losses)
    axes[0, 1].set_title('Reconstruction Loss')
    axes[0, 1].set_xlabel('Steps')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].grid(True)
    
    # KL散度损失
    axes[1, 0].plot(kl_losses)
    axes[1, 0].set_title('KL Divergence Loss')
    axes[1, 0].set_xlabel('Steps')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True)
    
    # 所有损失在同一图中
    axes[1, 1].plot(total_losses, label='Total Loss')
    axes[1, 1].plot(recon_losses, label='Reconstruction Loss')
    axes[1, 1].plot(kl_losses, label='KL Loss')
    axes[1, 1].set_title('All Losses')
    axes[1, 1].set_xlabel('Steps')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    loss_plot_path = os.path.join(log_dir, "training_losses.png")
    plt.savefig(loss_plot_path)
    plt.close()
    
    print(f"损失图像已保存至: {loss_plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True, help='Path to config file')
    parser.add_argument('-d', '--device', default='cuda' if torch.cuda.is_available() else 'cpu', 
                        help='Device to use for training')
    parser.add_argument('-l', '--log_dir', default='./logs', help='Directory to save logs and models')
    args = parser.parse_args()
    
    with open(args.config, "r") as spec_file:
        spec_string = spec_file.read()
        exp_specs = yaml.load(spec_string, Loader=yaml.SafeLoader)

    # Extract constants from nested config structure
    if "constants" in exp_specs:
        config_dict = exp_specs["constants"]
    else:
        config_dict = exp_specs
    
    # Add meta_data fields if they exist
    if "meta_data" in exp_specs:
        config_dict.update(exp_specs["meta_data"])
    
    Config = build_config_from_dict(config_dict)
    Config.device = args.device
    Config.log_dir = args.log_dir
    
    # 设置默认参数
    if not hasattr(Config, 'vae_pretrain_steps'):
        Config.vae_pretrain_steps = 1000
    if not hasattr(Config, 'batch_size'):
        Config.batch_size = 64
    if not hasattr(Config, 'save_freq'):
        Config.save_freq = 100
    if not hasattr(Config, 'seed'):
        Config.seed = 42
    
    main(Config)


# CUDA_VISIBLE_DEVICES=0 nohup python run_scripts/pretrain_vae.py --config exp_specs/mpe/tag/cc_mpe_tag_medium_replay.yaml --log_dir vae_checkpoints/cc_mpe_tag_medium_replay/01 > pretrain_vae_01.log 2>&1 &
