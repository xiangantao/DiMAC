import collections
import os

import gym
import numpy as np
import torch
from ddpg_agent import DDPGAgent
import matplotlib.pyplot as plt
from matplotlib import animation
from PIL import Image
import io

class StackWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        obs_n = np.array(obs)
        reward_n = np.array(reward)
        done_n = np.array(done)
        return obs_n, reward_n, done_n, info

    def reset(self):
        obs = self.env.reset()
        obs_n = np.array(obs)
        return obs_n


class PretrainedPreyWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, scenario_name: str):
        assert scenario_name in ["simple_tag", "simple_world"], scenario_name
        # XXX: Pass in `device` as an argument?
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.prey = DDPGAgent(
            num_in_pol=env.observation_space[-1].shape[0],
            num_out_pol=env.action_space[-1].shape[0],
            num_in_critic=env.observation_space[-1].shape[0]
            + env.action_space[-1].shape[0],
        )
        self.prey.to(self.device)

        load_path = os.path.join(
            os.path.dirname(__file__),
            "data/mpe",
            scenario_name,
            "pretrained_adv_model.pt",
        )
        prey_params = torch.load(load_path, map_location=self.device)["agent_params"][
            -1
        ]
        self.prey.load_params_without_optims(prey_params)
        self.prey.policy.eval()
        self.prey.target_policy.eval()

        super().__init__(env)

        self.prey_obs = None
        # rewrite env attributes to remove prey
        self.n = env.n - 1
        self.action_space = env.action_space[:-1]
        self.observation_space = env.observation_space[:-1]

    def step(self, action):
        prey_obs = torch.tensor(
            self.prey_obs, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        prey_action = self.prey.step(prey_obs, explore=False)[0].detach().cpu().numpy()
        action = [*action, prey_action]
        obs, reward, done, info = self.env.step(action)
        self.prey_obs = obs[-1]
        return obs[:-1], reward[:-1], done[:-1], info

    def reset(self):
        obs = self.env.reset()
        self.prey_obs = obs[-1]
        return obs[:-1]


class DatasetReplayWrapper(gym.Wrapper):
    """
    csx改：自己写的一个包装器类，用于按照数据集中的动作重放整个episode。
    因为原来的PretrainedPreyWrapper的动作是基于预训练的模型，而不是基于数据集，所以无法重放整个episode的过程
    """
    def __init__(self, env: gym.Env, dataset_actions):
        """
        初始化包装器
        :param env: 原始环境
        :param dataset_actions: 数据集中的动作数据，形状为 (timesteps, agents, action_dim)
        """
        super().__init__(env)
        self.dataset_actions = dataset_actions
        self.current_step = 0
        
        # 保持原始的环境属性（不移除被捕食者）
        self.original_n = env.n
        self.original_action_space = env.action_space
        self.original_observation_space = env.observation_space

    def step(self):
        """
        执行数据集中的动作而不是传入的动作
        """
        if self.current_step >= len(self.dataset_actions):
            raise IndexError("已达到数据集动作序列的末尾")
            
        # 使用数据集中的动作
        dataset_action = self.dataset_actions[self.current_step]
        obs, reward, done, info = self.env.step(dataset_action)
        
        self.current_step += 1
        return obs, reward, done, info

    def reset(self):
        self.current_step = 0
        return self.env.reset()


def make_env(scenario_name, benchmark=False, **kwargs):
    """
    Creates a MultiAgentEnv object as env. This can be used similar to a gym
    environment by calling env.reset() and env.step().
    Use env.render() to view the environment on the screen.

    Input:
        scenario_name   :   name of the scenario from ./scenarios/ to be Returns
                            (without the .py extension)
        benchmark       :   whether you want to produce benchmarking data
                            (usually only done during evaluation)

    Some useful env properties (see environment.py):
        .observation_space  :   Returns the observation space for each agent
        .action_space       :   Returns the action space for each agent
        .n                  :   Returns the number of Agents
    """
    import multiagent.scenarios as scenarios
    from multiagent.environment import MultiAgentEnv

    # load scenario from script
    scenario = scenarios.load(scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world()
    # create multiagent environment
    if benchmark:
        env = MultiAgentEnv(
            world,
            scenario.reset_world,
            scenario.reward,
            scenario.observation,
            scenario.benchmark_data,
            **kwargs,
        )
    else:
        env = MultiAgentEnv(
            world, scenario.reset_world, scenario.reward, scenario.observation, **kwargs
        )
    if scenario_name in ["simple_tag", "simple_world"]:
        env = PretrainedPreyWrapper(env, scenario_name)
    return StackWrapper(env)


def make_dataset_replay_env(scenario_name, dataset_actions, benchmark=False, **kwargs):
    """
    csx改：自己仿照make_env写的，用于创建按照数据集动作重放的环境
    其实只是把env = PretrainedPreyWrapper(env, scenario_name)改成了DatasetReplayWrapper(env, scenario_name)
    """
    import multiagent.scenarios as scenarios
    from multiagent.environment import MultiAgentEnv

    # load scenario from script
    scenario = scenarios.load(scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world()
    # create multiagent environment
    if benchmark:
        env = MultiAgentEnv(
            world,
            scenario.reset_world,
            scenario.reward,
            scenario.observation,
            scenario.benchmark_data,
            **kwargs,
        )
    else:
        env = MultiAgentEnv(
            world, scenario.reset_world, scenario.reward, scenario.observation, **kwargs
        )
    if scenario_name in ["simple_tag", "simple_world"]:
        env = DatasetReplayWrapper(env, dataset_actions)
    return env  # 不使用StackWrapper包装，避免转换不一致形状的观测值


def load_environment(name, **kwargs):
    if type(name) != str:
        # name is already an environment
        return name

    idx = name.find("-")
    env_name, data_split = name[:idx], name[idx + 1 :]

    env = make_env(env_name, **kwargs)
    if hasattr(env, "metadata"):
        assert isinstance(env.metadata, dict)
    else:
        env.metadata = {}
    env.metadata["data_split"] = data_split
    env.metadata["name"] = env_name
    env.metadata["global_feats"] = []
    return env

def load_dataset_replay_environment(name, **kwargs):
    '''
    csx改：自己仿照load_environment写的，用于加载重放动作环境。
    其实就是把env = make_env(env_name, **kwargs)改成env = make_dataset_replay_env(env_name, **kwargs)
    '''
    if type(name) != str:
        # name is already an environment
        return name

    idx = name.find("-")
    env_name, data_split = name[:idx], name[idx + 1 :]

    env = make_dataset_replay_env(env_name, **kwargs)
    if hasattr(env, "metadata"):
        assert isinstance(env.metadata, dict)
    else:
        env.metadata = {}
    env.metadata["data_split"] = data_split
    env.metadata["name"] = env_name
    env.metadata["global_feats"] = []
    return env

def sequence_dataset(env, preprocess_fn, seed: int = None):
    """
    Returns an iterator through trajectories.
    Args:
        env: An MultiAgentEnv object.
        dataset: An optional dataset to pass in for processing. If None,
            the dataset will default to env.get_dataset()
        **kwargs: Arguments to pass to env.get_dataset().
    Returns:
        An iterator through dictionaries with keys:
            observations
            actions
            rewards
            terminals
    """

    dataset_path = os.path.join(
        os.path.dirname(__file__),
        "data/mpe",
        env.metadata["name"],
        env.metadata["data_split"],
    )
    if not os.path.exists(dataset_path):
        raise FileNotFoundError("Dataset directory not found: {}".format(dataset_path))

    if seed is None:
        print("\n USE ALL SEED DATASET \n")
        seed_dirs = os.listdir(dataset_path)
    else:
        print(f"\n USE SEED {seed} DATASET \n")
        seed_dirs = [f"seed_{seed}_data"]

    n_agents = env.n
    for idx, seed_dir in enumerate(seed_dirs):
        seed_path = os.path.join(dataset_path, seed_dir)
        if not os.path.isdir(seed_path):
            continue

        observations = np.stack(
            [
                np.load(os.path.join(seed_path, "obs_{}.npy".format(agent_idx)), allow_pickle=True)
                for agent_idx in range(n_agents)
            ],
            axis=1,
        )

        actions = np.stack(
            [
                np.load(os.path.join(seed_path, "acs_{}.npy".format(agent_idx)), allow_pickle=True)
                for agent_idx in range(n_agents)
            ],
            axis=1,
        )
        rewards = np.stack(
            [
                np.load(os.path.join(seed_path, "rews_{}.npy".format(agent_idx)), allow_pickle=True)
                for agent_idx in range(n_agents)
            ],
            axis=1,
        )
        dones = np.stack(
            [
                np.load(os.path.join(seed_path, "dones_{}.npy".format(agent_idx)), allow_pickle=True)
                for agent_idx in range(n_agents)
            ],
            axis=1,
        )

        data_ = collections.defaultdict(list)
        for obs, act, rew, done in zip(observations, actions, rewards, dones):
            data_["observations"].append(obs)
            data_["actions"].append(act)
            data_["rewards"].append(rew)
            data_["terminals"].append(done)

            if done.all() or len(data_["observations"]) == env.max_timestep:
                data_["timeouts"] = np.zeros_like(data_["terminals"])
                if len(data_["observations"]) == env.max_timestep:
                    data_["terminals"][-1][:] = 0.0
                    data_["timeouts"][-1][:] = 1.0
                episode_data = {}
                for k in data_:
                    episode_data[k] = np.array(data_[k])
                yield episode_data
                data_ = collections.defaultdict(list)


if __name__ == "__main__":
    env = make_env("simple_tag")

    obs = env.reset()
    for _ in range(5):
        obs, reward, done, info = env.step(
            [act_space.sample() for act_space in env.action_space]
        )
    
    print("=== MPE 环境测试 ===")
    
    # 测试 make_env 函数
    print("\n1. 测试 make_env 函数:")
    env = make_env("simple_tag")
    print(f"环境类型: {type(env)}")
    print(f"代理数量: {env.n}")
    print(f"观测空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    
    # 测试 reset 方法
    print("\n2. 测试环境重置:")
    obs = env.reset()
    print(f"初始观测值形状: {obs.shape}")
    print(f"初始观测值: {obs}")
    
    # 测试 step 方法
    print("\n3. 测试环境步进:")
    for i in range(3):
        # 为每个代理生成随机动作
        actions = [act_space.sample() for act_space in env.action_space]
        print(f"第 {i+1} 步动作: {actions}")
        
        obs, reward, done, info = env.step(actions)
        print(f"观测值形状: {obs.shape}, 奖励形状: {reward.shape}, 完成状态形状: {done.shape}")
        print(f"观测值: {obs}")
        print(f"奖励: {reward}")
        print(f"完成状态: {done}")
        print(f"信息: {info}")
        print("-" * 50)
    
    # 测试 load_environment 函数
    print("\n4. 测试 load_environment 函数:")
    loaded_env = load_environment("simple_tag-medium-replay")
    print(f"加载环境名称: {loaded_env.metadata['name']}")
    print(f"数据分割: {loaded_env.metadata['data_split']}")
    
    # 测试 sequence_dataset 函数
    print("\n5. 测试 sequence_dataset 函数:")
    try:
        # 使用种子0加载数据集
        dataset_generator = sequence_dataset(loaded_env, None, seed=0)
        
        # 获取第一个轨迹
        first_trajectory = next(dataset_generator)
        print("成功加载数据集轨迹:")
        print(f"观测值形状: {first_trajectory['observations'].shape}")
        print(f"动作形状: {first_trajectory['actions'].shape}")
        print(f"奖励形状: {first_trajectory['rewards'].shape}")
        print(f"终止状态形状: {first_trajectory['terminals'].shape}")
        
        # 详细解释形状含义
        timesteps, agents, obs_dim = first_trajectory['observations'].shape
        _, _, action_dim = first_trajectory['actions'].shape
        print(f"\n轨迹数据详细说明:")
        print(f"- 时间步数: {timesteps} (每个episode的最大长度为{loaded_env.max_timestep})")
        print(f"- 智能体数量: {agents} (3个捕猎者)")
        print(f"- 观测空间维度: {obs_dim} (每个观测向量包含{obs_dim}个元素)")
        print(f"- 动作空间维度: {action_dim} (每个动作向量包含{action_dim}个元素)")
        
        # 检查是否超时
        terminals = first_trajectory['terminals']
        timeouts = first_trajectory.get('timeouts', np.zeros_like(terminals))
        
        if timeouts[-1].any():
            print("\n此episode是因为达到最大时间步数(25步)而结束的，")
            print("即捕猎者在25步内未能抓住被捕猎者。")
        elif terminals.any():
            print("\n此episode是因为捕猎者成功抓住了被捕猎者而提前结束的。")
        else:
            print("\n此episode仍在进行中，尚未结束。")
        
        # 显示轨迹中的前几个时间步
        print("\n轨迹前3个时间步的数据:")
        for i in range(min(3, len(first_trajectory['observations']))):
            print(f"时间步 {i}:")
            print(f"  观测值: {first_trajectory['observations'][i]}")
            print(f"  动作: {first_trajectory['actions'][i]}")
            print(f"  奖励: {first_trajectory['rewards'][i]}")
            print(f"  终止状态: {first_trajectory['terminals'][i]}")
            
    except FileNotFoundError as e:
        print(f"数据集未找到: {e}")
        print("请确保数据集路径正确")
    

    # 可视化数据集中前3个episode并保存为gif
    print("\n6. 可视化前3个episode:")
    # 可视化前3个episode
    for episode_idx in range(3):
        try:
            episode_data = next(dataset_generator)
            print(f"正在可视化第 {episode_idx + 1} 个episode...")
            
            # 创建图像列表
            frames = []
            
            # 获取episode长度
            episode_length = len(episode_data['observations'])
            print(f"Episode长度: {episode_length} 个时间步")
            
            # 为了正确可视化，我们需要创建一个特殊的环境
            # 这个环境应该能够接受完整的动作（包括被捕食者的动作）
            # 加载重放环境
            actions = episode_data['actions']
            dataset_replay_env = make_dataset_replay_env("simple_tag", dataset_actions=actions, render_mode="rgb_array")

            # 重置环境
            dataset_replay_env.reset()
            
            # 收集帧
            actions = episode_data['actions']
            print(f"动作数据形状: {actions.shape}")  # 应该是(25, 4, 2)表示25个时间步，4个智能体，每个动作2维
            
            # 验证动作数据与环境的兼容性
            if actions.shape[1] != len(dataset_replay_env.agents):
                print(f"警告: 动作数据智能体数量({actions.shape[1]})与环境智能体数量({len(dataset_replay_env.agents)})不匹配")
            
            for t in range(min(episode_length, 50)):  # 限制帧数以避免文件过大
                # 渲染当前帧
                try:
                    frame = dataset_replay_env.render()
                    if frame is not None:
                        frames.append(frame)
                    else:
                        # 如果render返回None，创建一个空白帧
                        if hasattr(dataset_replay_env, 'height') and hasattr(dataset_replay_env, 'width'):
                            blank_frame = np.zeros((dataset_replay_env.height, dataset_replay_env.width, 3), dtype=np.uint8)
                        else:
                            blank_frame = np.zeros((700, 700, 3), dtype=np.uint8)  # 默认大小
                        frames.append(blank_frame)
                except Exception as e:
                    print(f"渲染第{t}帧时出错: {e}")
                    # 创建一个空白帧作为替代
                    if hasattr(dataset_replay_env, 'height') and hasattr(dataset_replay_env, 'width'):
                        blank_frame = np.zeros((dataset_replay_env.height, dataset_replay_env.width, 3), dtype=np.uint8)
                    else:
                        blank_frame = np.zeros((700, 700, 3), dtype=np.uint8)  # 默认大小
                    frames.append(blank_frame)
                
                # 执行数据集中的动作以更新环境状态
                if t < episode_length - 1 and t < len(actions) - 1:
                    try:
                        current_actions = actions[t]
                        # 确保动作数量与环境中的智能体数量匹配
                        if len(current_actions) == len(dataset_replay_env.agents):
                            dataset_replay_env.step(current_actions)
                        else:
                            print(f"跳过第{t}步：动作数量({len(current_actions)})与智能体数量({len(dataset_replay_env.agents)})不匹配")
                    except Exception as e:
                        print(f"执行第{t}步动作时出错: {e}")
                        import traceback
                        traceback.print_exc()
                        break
            
            # 保存为gif
            if frames:
                print(f"收集到 {len(frames)} 帧")
                # 转换为PIL图像并保存为gif
                pil_frames = [Image.fromarray(frame) for frame in frames]
                gif_path = f"episode_{episode_idx + 1}_visualization.gif"
                pil_frames[0].save(
                    gif_path,
                    save_all=True,
                    append_images=pil_frames[1:],
                    duration=200,  # 每帧200毫秒，让动画更慢更清晰
                    loop=0  # 无限循环
                )
                print(f"已保存第 {episode_idx + 1} 个episode的可视化为 {gif_path}")
            else:
                print(f"第 {episode_idx + 1} 个episode没有帧可以保存")
                
        except StopIteration:
            print(f"数据集中只有 {episode_idx} 个episode")
            break
        except Exception as e:
            print(f"可视化第 {episode_idx + 1} 个episode时出错: {e}")
            import traceback
            traceback.print_exc()
    

    # # 解释数据文件含义
    # print("\n7. 数据文件含义解释:")
    # print("在目录 /home/cike/madiff/diffuser/datasets/data/mpe/simple_tag/medium-replay/seed_0_data 中:")
    # print("- obs_X.npy: 第X个智能体的观测值数据")
    # print("- acs_X.npy: 第X个智能体的动作数据 (acs 是 actions 的缩写)")
    # print("- rews_X.npy: 第X个智能体的奖励数据 (rews 是 rewards 的缩写)")
    # print("- dones_X.npy: 第X个智能体的终止状态数据")
    # print("- next_obs_X.npy: 第X个智能体的下一个观测值数据")
    # print("")
    # print("后缀数字 0,1,2,3 的含义:")
    # print("- 这些数字代表不同的智能体(agent)")
    # print("- 在 simple_tag 环境中，通常有4个智能体: 3个捕猎者(后缀0,1,2)和1个被捕猎者(后缀3)")
    # print("- 每个智能体都有自己的观测空间、动作空间和奖励")
    # print("- 这种设计允许每个智能体独立学习和决策")
    # print("")
    # print("关于episode结束条件:")
    # print("- 每个episode最多运行25个时间步")
    # print("- 如果捕猎者在25步内抓住了被捕猎者，episode提前结束")
    # print("- 如果25步内未抓住，episode因超时而结束")