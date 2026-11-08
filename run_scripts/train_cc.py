import argparse
import os
from tqdm import tqdm
import diffuser.utils as utils
import torch
import yaml
from diffuser.utils.launcher_util import (
    build_config_from_dict,
    discover_latest_checkpoint_path,
)


def main(Config, RUN):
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
    
    # Process-conditioned diffusion RL specific configs
    Config.trajectory_latent_dim = getattr(Config, "trajectory_latent_dim", 128)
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

    # -----------------------------------------------------------------------------#
    # ---------------------------------- dataset ----------------------------------#
    # -----------------------------------------------------------------------------#
    
    # Dataset with history/current/next fields for process-conditioned training
    dataset_config = utils.Config(
        "datasets.ProcessSequenceDataset",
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
        high_quality_percentile=getattr(Config, 'high_quality_percentile', 35.0),  # 新增：高质量数据百分比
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
    # -----------------------------------------------------------------------------#
    # ------------------------------ model & trainer ------------------------------#
    # -----------------------------------------------------------------------------#
    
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
        coordination_dim=getattr(Config, 'coordination_dim', 0),  # 新增：协调特征维度
    )

    # Create diffusion model config (following train.py pattern)
    diffusion_config = utils.Config(
        Config.diffusion,
        savepath="diffusion_config.pkl",
        n_agents=Config.n_agents,
        horizon=Config.horizon,
        history_horizon=Config.history_horizon,
        observation_dim=observation_dim,
        action_dim=action_dim,
        trajectory_latent_dim=Config.trajectory_latent_dim,
        hidden_dim=Config.hidden_dim,
        n_timesteps=Config.n_diffusion_steps,
        clip_denoised=Config.clip_denoised,
        predict_epsilon=Config.predict_epsilon,
        discount=Config.discount,
        returns_condition=Config.returns_condition,
        condition_guidance_w=Config.condition_guidance_w,
        conservative_weight=getattr(Config, 'conservative_weight', 1.0),
        awac_weight=getattr(Config, 'awac_weight', 1.0),
        use_conservative_loss=getattr(Config, 'use_conservative_loss', True),
        use_behavior_cloning=getattr(Config, 'use_behavior_cloning', True),
        bc_weight=getattr(Config, 'bc_weight', 1.0),
        joint_bc_weight=getattr(Config, 'joint_bc_weight', 0.5),
        q_weight=getattr(Config, 'q_weight', 1.0),  # Weight for Q-learning loss
        individual_q_weight=getattr(Config, 'individual_q_weight', 0.3),
        policy_weight=getattr(Config, 'policy_weight', 0.1),  # Weight for policy optimization loss
        diversity_weight=getattr(Config, 'diversity_weight', 0.1),  # Weight for diversity loss
        backbone_layers=getattr(Config, 'backbone_layers', 4),
        backbone_hidden_dim=getattr(Config, 'backbone_hidden_dim', 256),
        pattern_latent_dim=getattr(Config, 'pattern_latent_dim', 64),
        data_encoder=data_encoder,
        decentralized=getattr(Config, 'decentralized_execution', False),
        discrete_action=getattr(Config, 'discrete_action', False),  # Add discrete_action parameter
        use_ddim_sample=getattr(Config, 'use_ddim_sample', True),
        n_ddim_steps=getattr(Config, 'n_ddim_steps', 15),
        action_latent_dim=getattr(Config, 'action_latent_dim', 16),
        q_dropout=getattr(Config, 'q_dropout', 0.1),  # Add Q-function dropout parameter
        use_pattern_q_for_policy=getattr(Config, 'use_pattern_q_for_policy', False),  # Pass use_pattern_q_for_policy parameter
        use_cfcql=getattr(Config, 'use_cfcql', True),
        cfcql_alpha=getattr(Config, 'cfcql_alpha', 5.0),
        num_cfcql_samples=getattr(Config, 'num_cfcql_samples', 10),
        cfcql_lse_temp=getattr(Config, 'cfcql_lse_temp', 1.0),
        use_counterfactual=getattr(Config, 'use_counterfactual', True),
        target_update_freq=getattr(Config, 'target_update_freq', 10),
        target_update_tau=getattr(Config, 'target_update_tau', 0.5),
        n_target_q_functions=getattr(Config, 'n_target_q_functions', 2),
        beta=getattr(Config, 'beta', 0.1),
        use_lcb=getattr(Config, 'use_lcb', True),
        trajectory_sequence_model=getattr(Config, 'trajectory_sequence_model', 'transformer'),
        trajectory_num_layers=getattr(Config, 'trajectory_num_layers', 2),
        trajectory_num_heads=getattr(Config, 'trajectory_num_heads', 2),
        trajectory_dropout=getattr(Config, 'trajectory_dropout', 0.1),
        pattern_num_layers=getattr(Config, 'pattern_num_layers', 2),
        pattern_dropout=getattr(Config, 'pattern_dropout', 0.1),
        # Q_pattern robustness (critic/pattern_q only): optional diffusion-chain span masking
        qpattern_chain_mask_prob=getattr(Config, "qpattern_chain_mask_prob", 0.0),
        qpattern_chain_mask_min_len=getattr(Config, "qpattern_chain_mask_min_len", 0),
        qpattern_chain_mask_max_len=getattr(Config, "qpattern_chain_mask_max_len", 0),
        qpattern_chain_mask_keep_ends=getattr(Config, "qpattern_chain_mask_keep_ends", True),
        qpattern_chain_mask_fill=getattr(Config, "qpattern_chain_mask_fill", "noise"),
        # Process critic / uncertainty / coalition credit
        use_process_dpc=getattr(Config, "use_process_dpc", True),
        dpc_num_prefixes=getattr(Config, "dpc_num_prefixes", 4),
        dpc_min_prefix_ratio=getattr(Config, "dpc_min_prefix_ratio", 0.2),
        dpc_terminal_weight=getattr(Config, "dpc_terminal_weight", 1.0),
        dpc_td_weight=getattr(Config, "dpc_td_weight", 0.5),
        dpc_rsm_weight=getattr(Config, "dpc_rsm_weight", 0.25),
        dpc_prefix_anchor_weight=getattr(Config, "dpc_prefix_anchor_weight", 0.0),
        use_uncertainty_weighting=getattr(Config, "use_uncertainty_weighting", True),
        uncertainty_mask_samples=getattr(Config, "uncertainty_mask_samples", 4),
        uncertainty_weight_type=getattr(Config, "uncertainty_weight_type", "inverse_var"),
        uncertainty_alpha=getattr(Config, "uncertainty_alpha", 1.0),
        uncertainty_eps=getattr(Config, "uncertainty_eps", 1e-4),
        use_coalition_credit=getattr(Config, "use_coalition_credit", True),
        coalition_pair_samples=getattr(Config, "coalition_pair_samples", 2),
        coalition_pair_weight=getattr(Config, "coalition_pair_weight", 1.0),
        # Paper Eqs. 11-15: replace coalition G by an N(0, I) reference prefix and
        # expand around the full current prefix. `coalition_mask_fill` in old YAML
        # files is still honoured as an alias of `coalition_ref_mode`.
        coalition_expansion=getattr(Config, "coalition_expansion", "full"),
        coalition_ref_mode=getattr(
            Config, "coalition_ref_mode", getattr(Config, "coalition_mask_fill", "noise")
        ),
        use_legal_action_masking=getattr(Config, "use_legal_action_masking", False),
        legal_action_penalty_weight=getattr(Config, "legal_action_penalty_weight", 0.0),
        legal_mask_dpc_chain=getattr(Config, "legal_mask_dpc_chain", False),
        use_structured_smac_action=getattr(Config, "use_structured_smac_action", False),
        smac_n_non_attack_actions=getattr(Config, "smac_n_non_attack_actions", 6),
        smac_mode_loss_weight=getattr(Config, "smac_mode_loss_weight", 0.0),
        smac_target_loss_weight=getattr(Config, "smac_target_loss_weight", 0.0),
        use_shared_smac_target_head=getattr(Config, "use_shared_smac_target_head", False),
        smac_shared_target_weight=getattr(Config, "smac_shared_target_weight", 0.0),
        smac_shared_target_blend=getattr(Config, "smac_shared_target_blend", 0.0),
        smac_retreat_loss_weight=getattr(Config, "smac_retreat_loss_weight", 0.0),
        smac_focus_loss_weight=getattr(Config, "smac_focus_loss_weight", 0.0),
        smac_retreat_health_threshold=getattr(Config, "smac_retreat_health_threshold", 1.0),
        smac_retreat_health_gap=getattr(Config, "smac_retreat_health_gap", 0.0),
        # Legacy coordination branch
        use_legacy_coordination=getattr(Config, "use_legacy_coordination", False),
        coordination_dim=getattr(Config, 'coordination_dim', 0),
        coord_weight=getattr(Config, 'coord_weight', 0.1),
        coord_n_heads=getattr(Config, 'coord_n_heads', 4),
        coord_dropout=getattr(Config, 'coord_dropout', 0.1),
    )

    # Choose trainer based on diffusion type (offline only)
    if Config.diffusion == "models.CCDiffusion":
        trainer_class = utils.CCRLTrainer
        logger.print("Using CCRLTrainer for offline RL training", color="blue")
    else:
        trainer_class = utils.Trainer
        logger.print("Using standard Trainer for offline-only training", color="blue")

    # Configure trainer parameters based on trainer type
    trainer_params = {
        "savepath": "trainer_config.pkl",
        "train_batch_size": Config.batch_size,
        "train_lr": Config.learning_rate,
        "gradient_accumulate_every": Config.gradient_accumulate_every,
        "ema_decay": Config.ema_decay,
        "sample_freq": Config.sample_freq,
        "save_freq": Config.save_freq,
        "log_freq": Config.log_freq,
        "label_freq": int(Config.n_train_steps // Config.n_saves),
        "eval_freq": Config.eval_freq,
        "save_parallel": Config.save_parallel,
        "bucket": logger.root,
        "n_reference": Config.n_reference,
        "train_device": Config.device,
        "save_checkpoints": Config.save_checkpoints,
        "update_ema_every": Config.update_ema_every,
        "q_lr": Config.q_lr,
        "q_pattern_lr": Config.q_pattern_lr,
        "q_pretrain_steps": Config.q_pretrain_steps,
        "q_weight_decay": getattr(Config, 'q_weight_decay', 1e-4),
        "q_dropout": getattr(Config, 'q_dropout', 0.1),
        "pattern_q_warmup_steps": getattr(Config, 'pattern_q_warmup_steps', None),
        "pattern_q_warmup_repeat": getattr(Config, 'pattern_q_warmup_repeat', True),
    }
    
    # Add trainer-specific parameters
    if trainer_class == utils.CCRLTrainer:
        # Offline RL-specific parameters
        trainer_params.update({
            "target_update_freq": getattr(Config, 'target_update_freq', 5),
        })

    trainer_config = utils.Config(trainer_class, **trainer_params)

    evaluator_config = utils.Config(
        Config.evaluator,
        savepath="evaluator_config.pkl",
        verbose=True,
    )

    # -----------------------------------------------------------------------------#
    # -------------------------------- instantiate --------------------------------#
    # -----------------------------------------------------------------------------#

    # Create model first
    model = model_config()
    
    # For OfflineDiffusionRL, we need to pass the model as the first argument
    if Config.diffusion == "models.CCDiffusion":
        # Create OfflineDiffusionRL with the model as the first argument
        diffusion = diffusion_config(model)
    else:
        # Follow train.py pattern: create model first, then diffusion wrapper
        diffusion = diffusion_config(model)

    # Create trainer
    trainer = trainer_config(diffusion, dataset, renderer)

    # Ensure model is on correct device
    diffusion = diffusion.to(Config.device)

    # Offline training only - no environment setup needed

    if Config.eval_freq > 0:
        print("[ INFO ] Using process diffusion evaluator")
        evaluator = utils.ProcessDiffusionEvaluator(verbose=True)
        evaluator.init(log_dir=logger.prefix)
        trainer.set_evaluator(evaluator)

    if Config.continue_training:
        loadpath = discover_latest_checkpoint_path(
            os.path.join(trainer.bucket, logger.prefix, "checkpoint")
        )
        if loadpath is not None:
            state_dict = torch.load(loadpath, map_location=Config.device)
            logger.print(
                f"\nLoaded checkpoint from {loadpath} (step {state_dict['step']})\n",
                color="green",
            )
            trainer.step = state_dict["step"]
            trainer.model.load_state_dict(state_dict["model"])
            if hasattr(trainer, 'ema_model'):
                trainer.ema_model.load_state_dict(state_dict["ema"])

    # -----------------------------------------------------------------------------#
    # ------------------------ test forward & backward pass -----------------------#
    # -----------------------------------------------------------------------------#

    utils.report_parameters(diffusion)

    logger.print("Testing forward...", end=" ", flush=True)
    batch = utils.batchify(dataset[0], Config.device)

    # -----------------------------------------------------------------------------#
    # --------------------------------- main loop ---------------------------------#
    # -----------------------------------------------------------------------------#

    n_epochs = int((Config.n_train_steps - trainer.step) // Config.n_steps_per_epoch)
    
    # csx改：如果有预训练好的VAE checkpoint，则直接加载，否则才进行预训练
    # VAE轨迹编码器预训练（如果存在）
    logger.print("Using deterministic trajectory encoding; skipping VAE pretraining.")
    

    # 新增：协调模块预训练（在Q函数预训练之前）
    coord_pretrain_steps = getattr(Config, 'coord_pretrain_steps', 0)
    if (
        coord_pretrain_steps > 0
        and getattr(Config, 'coordination_dim', 0) > 0
        and getattr(Config, 'use_legacy_coordination', False)
    ):
        logger.print("Starting coordination module pretraining...", color="blue")
        trainer.pretrain_coordination(n_train_steps=coord_pretrain_steps)
    
    # Q函数预训练
    if Config.q_pretrain_steps > 0:
        trainer.pretrain_q_function(n_train_steps=Config.q_pretrain_steps)
    
    # 主训练
    for i in tqdm(range(n_epochs)):
        logger.print(f"Epoch {i} / {n_epochs} | {logger.prefix}")
        trainer.train(n_train_steps=Config.n_steps_per_epoch)
    
    trainer.finish_training()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--experiment", help="experiment specification file")
    parser.add_argument("-g", "--gpu", help="gpu id", type=str, default="0")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    
    # Add CUDA_LAUNCH_BLOCKING for better error reporting
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    with open(args.experiment, "r") as spec_file:
        spec_string = spec_file.read()
        exp_specs = yaml.load(spec_string, Loader=yaml.SafeLoader)

    from ml_logger import RUN, logger

    # Extract constants from nested config structure
    if "constants" in exp_specs:
        config_dict = exp_specs["constants"]
    else:
        config_dict = exp_specs
    
    # Add meta_data fields if they exist
    if "meta_data" in exp_specs:
        config_dict.update(exp_specs["meta_data"])
    
    Config = build_config_from_dict(config_dict)

    # Device: an explicit `device` key in the YAML wins; otherwise cuda > npu > cpu.
    try:  # Ascend NPU support, if torch_npu is installed
        import torch_npu  # noqa: F401
        _npu_available = hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        _npu_available = False
    _requested_device = getattr(Config, "device", None)
    if _requested_device:
        Config.device = torch.device(_requested_device)
    elif torch.cuda.is_available():
        Config.device = torch.device("cuda")
    elif _npu_available:
        Config.device = torch.device("npu:0")
    else:
        Config.device = torch.device("cpu")
    print(f"[ train_cc ] Using device: {Config.device}")

    job_name = Config.job_name.format(**vars(Config))
    RUN.prefix, RUN.job_name, _ = RUN(
        script_path=__file__,
        exp_name=exp_specs.get("exp_name", exp_specs.get("meta_data", {}).get("exp_name", "unknown")),
        job_name=job_name + f"/{Config.seed}",
    )

    logger.configure(RUN.prefix, root=RUN.script_root)
    # logger.remove('*.pkl')
    logger.remove("traceback.err")
    logger.remove("parameters.pkl")
    logger.log_params(Config=vars(Config), RUN=vars(RUN))
    logger.log_text(
        """
                    charts:
                    - yKey: loss
                      xKey: steps
                    - yKey: diffusion_loss
                      xKey: steps
                    - yKey: policy_loss
                      xKey: steps
                    - yKey: value_loss
                      xKey: steps
                    """,
        filename=".charts.yml",
        dedent=True,
        overwrite=True,
    )
    logger.save_yaml(exp_specs, "exp_specs.yml")

    main(Config, RUN) 
