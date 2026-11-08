import os
import numpy as np
import torch
import json
from diffuser.utils.vae_evaluator import VAEDiffusionEvaluator

def evaluate_new(self, load_step):
    """Evaluate the model at given step with parallel environments"""
    if not self.initialized:
        print("Evaluator not initialized!")
        return
        
    Config = self.Config
    device = Config.device
    observation_dim = self.normalizer.observation_dim
    
    loadpath = os.path.join(self.log_dir, "checkpoint")
    
    if Config.save_checkpoints:
        loadpath = os.path.join(loadpath, f"state_{load_step}.pt")
    else:
        loadpath = os.path.join(loadpath, "state.pt")
        
    if not os.path.exists(loadpath):
        print(f"Checkpoint not found: {loadpath}")
        return
        
    # Load model weights
    state_dict = torch.load(loadpath, map_location=Config.device)
    self.trainer.step = state_dict["step"]
    self.trainer.model.load_state_dict(state_dict["model"])
    self.trainer.ema_model.load_state_dict(state_dict["ema"])
    
    # Ensure models are on the correct device after loading
    self.trainer.model = self.trainer.model.to(Config.device)
    self.trainer.ema_model = self.trainer.ema_model.to(Config.device)
    self.trainer.ema_model.eval()
    if self.verbose:
        print(f"Loaded checkpoint from step {load_step} and moved to {Config.device}")
        
    num_eval = getattr(Config, 'num_eval', 5)
    num_envs = getattr(Config, 'num_envs', num_eval)
    
    episode_rewards = []
    if Config.env_type == "smac" or Config.env_type == "smacv2":
        episode_wins = []
        
    # Parallel evaluation similar to original evaluator
    cur_num_eval = 0
    while cur_num_eval < num_eval:
        num_episodes = min(num_eval - cur_num_eval, num_envs)
        if self.verbose:
            print(f"Running {num_episodes} episodes in parallel (batch {cur_num_eval//num_envs + 1})")
        
        rets = self._episodic_eval_parallel(num_episodes=num_episodes)
        episode_rewards.append(rets[0])
        if Config.env_type == "smac" or Config.env_type == "smacv2":
            episode_wins.append(rets[1])
            
        cur_num_eval += num_episodes
    
    # Concatenate results from all batches
    episode_rewards = np.concatenate(episode_rewards, axis=0)
    if Config.env_type == "smac" or Config.env_type == "smacv2":
        episode_wins = np.concatenate(episode_wins, axis=0)
    
    # Calculate metrics
    metrics_dict = {
        "average_ep_reward": np.mean(episode_rewards, axis=0) + 5,
        "std_ep_reward": np.std(episode_rewards, axis=0),
    }
    if Config.env_type == "smac" or Config.env_type == "smacv2":
        metrics_dict["win_rate"] = np.mean(episode_wins)
        
        
    # Save results
    os.makedirs(os.path.join(self.log_dir, "results"), exist_ok=True)
    save_file_path = f"results/step_{load_step}-ep_{num_eval}-vae.json"
    
    with open(os.path.join(self.log_dir, save_file_path), 'w') as f:
        json.dump({
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in metrics_dict.items()
        }, f, indent=2)
        
    return metrics_dict

# VAEDiffusionEvaluator.evaluate = evaluate_new