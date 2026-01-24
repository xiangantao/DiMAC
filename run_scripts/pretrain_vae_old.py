import argparse
import os
import torch
import yaml
from tqdm import tqdm
import diffuser.utils as utils
from diffuser.utils.launcher_util import build_config_from_dict
import matplotlib.pyplot as plt


def plot_loss_curve(log_file, save_path):
    """读取日志文件并绘制loss曲线"""
    steps = []
    vae_losses = []
    recon_losses = []
    kl_losses = []
    
    with open(log_file, 'r') as f:
        for line in f:
            if 'Step' in line and 'VAE Loss:' in line:
                # 解析日志行，例如: "Step 0: VAE Loss: 0.1382, Recon Loss: 0.1370, KL Loss: 0.0012"
                parts = line.strip().split()
                step = int(parts[1].rstrip(':'))
                vae_loss = float(parts[4].rstrip(','))
                recon_loss = float(parts[7].rstrip(','))
                kl_loss = float(parts[10])
                
                steps.append(step)
                vae_losses.append(vae_loss)
                recon_losses.append(recon_loss)
                kl_losses.append(kl_loss)
    
    # 绘制loss曲线
    plt.figure(figsize=(10, 6))
    plt.plot(steps, vae_losses, label='VAE Loss')
    plt.plot(steps, recon_losses, label='Reconstruction Loss')
    plt.plot(steps, kl_losses, label='KL Loss')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.title('VAE Training Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    
    print(f"Loss curve saved to {save_path}")


def main(Config, checkpoint_dir=None, vae_checkpoint_path=None):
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
    
    # 确定checkpoint保存路径
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(os.getcwd(), 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 创建日志文件
    log_file = os.path.join(checkpoint_dir, 'vae_training.log')
    
    
    # Use VAE-specific dataset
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

    render_config = utils.Config(
        Config.renderer,
        savepath="render_config.pkl",
        env_type=Config.env_type,
        env=Config.dataset,
    )
    data_encoder_config = utils.Config(
        getattr(Config, "data_encoder", "utils.IdentityEncoder"),
        savepath="data_encoder_config.pkl",
    )

    dataset = dataset_config()
    renderer = render_config()
    data_encoder = data_encoder_config()
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim
    action_latent_dim = Config.action_latent_dim

    
    # Create base model config (following train.py pattern)
    model_config = utils.Config(
        Config.model,
        savepath="model_config.pkl",
        n_agents=Config.n_agents,
        # For DiffusionBackbone, we need different parameters than TemporalUnet
        action_dim=action_dim,
        trajectory_latent_dim=Config.trajectory_latent_dim,
        horizon=Config.horizon,
        hidden_dim=getattr(Config, 'backbone_hidden_dim', Config.hidden_dim),
        n_layers=getattr(Config, 'backbone_layers', 4),
        time_embed_dim=getattr(Config, 'time_embed_dim', 128),
        decentralized=getattr(Config, 'decentralized_execution', False),
        returns_condition=getattr(Config, 'returns_condition', False),
        observation_dim=observation_dim,  # Add observation dimension for current_obs conditioning
    )

    diffusion_config = utils.Config(
        Config.diffusion,
        savepath="diffusion_config.pkl",
        device=Config.device,
        n_agents=Config.n_agents,
        horizon=Config.horizon,
        history_horizon=Config.history_horizon,
        observation_dim=dataset.observation_dim,
        action_dim=dataset.action_dim,
        trajectory_latent_dim=Config.trajectory_latent_dim,
        hidden_dim=Config.hidden_dim,
        n_timesteps=Config.n_diffusion_steps,
        clip_denoised=Config.clip_denoised,
        predict_epsilon=Config.predict_epsilon,
        vae_weight=getattr(Config, 'vae_weight', 1.0),
        discount=getattr(Config, 'discount', 0.99),
        returns_condition=getattr(Config, 'returns_condition', False),
        condition_guidance_w=getattr(Config, 'condition_guidance_w', 1.2),
        conservative_weight=getattr(Config, 'conservative_weight', 1.0),
        awac_weight=getattr(Config, 'awac_weight', 1.0),
        use_conservative_loss=getattr(Config, 'use_conservative_loss', True),
        use_behavior_cloning=getattr(Config, 'use_behavior_cloning', True),
        bc_weight=getattr(Config, 'bc_weight', 1.0),
        q_weight=getattr(Config, 'q_weight', 1.0),
        policy_weight=getattr(Config, 'policy_weight', 0.1),
        diversity_weight=getattr(Config, 'diversity_weight', 0.1),
        backbone_layers=getattr(Config, 'backbone_layers', 4),
        backbone_hidden_dim=getattr(Config, 'backbone_hidden_dim', 256),
        pattern_latent_dim=getattr(Config, 'pattern_latent_dim', 64),
        data_encoder=utils.IdentityEncoder(),
        decentralized=getattr(Config, 'decentralized_execution', False),
        discrete_action=getattr(Config, 'discrete_action', False),
        n_ddim_steps=getattr(Config, 'n_ddim_steps', 15),
        action_latent_dim=getattr(Config, 'action_latent_dim', 16),
    )

    model = model_config()
    diffusion = diffusion_config(model)
    
    # Load pretrained VAE checkpoint if specified
    # if vae_checkpoint_path and os.path.exists(vae_checkpoint_path):
    #     print(f"Loading pretrained VAE from {vae_checkpoint_path}")
    #     checkpoint = torch.load(vae_checkpoint_path, map_location=Config.device)
    #     diffusion.trajectory_encoder.load_state_dict(checkpoint['state_dict'])
    #     print("Pretrained VAE loaded successfully")
    # elif vae_checkpoint_path:
    #     print(f"Warning: Specified VAE checkpoint path {vae_checkpoint_path} does not exist")
    
    # Pretrain VAE
    vae_pretrain_steps = getattr(Config, 'vae_pretrain_steps', 1000)
    
    # Create optimizer for VAE
    vae_optimizer = torch.optim.Adam(
        diffusion.trajectory_encoder.parameters(),
        lr=getattr(Config, 'vae_learning_rate', 0.001)
    )
    
    # Create data loader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        drop_last=True,
    )
    loader_iter = iter(dataloader)
    
    print(f"Starting VAE pretraining for {vae_pretrain_steps} steps")
    
    # 打开日志文件
    with open(log_file, 'w') as log_f:
        for step in tqdm(range(vae_pretrain_steps)):
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(dataloader)
                batch = next(loader_iter)
                
            batch = utils.batchify(batch, Config.device)

            # 确保所有张量都在正确的设备上
            for key in batch:
                if torch.is_tensor(batch[key]):
                    batch[key] = batch[key].to(Config.device)
            
            # Get history trajectory
            history_trajectory = batch['history_trajectory']
            
            # Forward pass
            mu, logvar, z, reconstructed = diffusion.trajectory_encoder(history_trajectory)
            
            # Compute loss
            vae_loss, recon_loss, kl_loss = diffusion.trajectory_encoder.vae_loss(
                history_trajectory, reconstructed, mu, logvar
            )
            
            # Backward pass
            vae_optimizer.zero_grad()
            vae_loss.backward()
            vae_optimizer.step()
            
            # 记录日志
            log_message = f"Step {step}: VAE Loss: {vae_loss.item():.4f}, Recon Loss: {recon_loss.item():.4f}, KL Loss: {kl_loss.item():.4f}\n"
            log_f.write(log_message)
            log_f.flush()  # 确保立即写入文件
            
            if step % 100 == 0:
                print(log_message.strip())
        
        # Save VAE checkpoint
        vae_checkpoint_path = os.path.join(checkpoint_dir, "vae_checkpoint.pth")
        torch.save({
            'state_dict': diffusion.trajectory_encoder.state_dict(),
            'config': Config,
            'steps': vae_pretrain_steps,
        }, vae_checkpoint_path)
        
        print(f"VAE pretraining completed. Checkpoint saved to {vae_checkpoint_path}")
    
    # 绘制loss曲线
    loss_curve_path = os.path.join(checkpoint_dir, "vae_loss_curve.png")
    plot_loss_curve(log_file, loss_curve_path)



# nohup python run_scripts/pretrain_vae_old.py -e exp_specs/mpe/tag/cc_mpe_tag_medium_replay.yaml -g 0 -c vae_checkpoints/cc_mpe_tag_medium_replay/01 > pretrain_vae_01.log 2>&1 &

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--experiment", help="experiment specification file")
    parser.add_argument("-g", "--gpu", help="gpu id", type=str, default="0")
    parser.add_argument("-c", "--vae_checkpoint_dir", help="checkpoint save directory", type=str, default=None)
    parser.add_argument("--vae_checkpoint", help="pretrained VAE checkpoint path", type=str, default=None)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    with open(args.experiment, "r") as spec_file:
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
    Config.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(Config)
    
    main(Config, args.vae_checkpoint_dir, args.vae_checkpoint)