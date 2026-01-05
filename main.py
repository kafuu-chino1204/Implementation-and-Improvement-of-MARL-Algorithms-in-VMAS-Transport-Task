import torch
import torch.nn as nn
import torch.optim as optim
import vmas
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from tqdm import tqdm
import pandas as pd

# ==========================================
# 1. 网络定义 (Actor & Critic)
# ==========================================

class AgentNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super(AgentNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)

class CriticNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super(CriticNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)

# ==========================================
# 2. PPO 算法核心类
# ==========================================

class PPO_Agent:
    def __init__(self, env, args, device):
        self.env = env
        self.args = args
        self.device = device
        
        # 获取维度信息
        # VMAS的观测通常是 (n_envs, n_agents, obs_dim)
        self.n_agents = env.n_agents
        self.obs_dim = env.observation_space[0].shape[0]
        self.act_dim = env.action_space[0].shape[0] # Continuous action
        
        # --- 算法区分逻辑 ---
        # IPPO: Critic 输入仅仅是单个 Agent 的 obs
        # MAPPO: Critic 输入是所有 Agent obs 的拼接 (Global State)
        self.critic_input_dim = self.obs_dim
        if args.algo == "mappo":
            self.critic_input_dim = self.obs_dim * self.n_agents
        
        # Actor 网络 (所有 Agent 共享参数，即 Parameter Sharing)
        self.actor = AgentNN(self.obs_dim, self.act_dim).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=args.lr)
        
        # Critic 网络
        self.critic = CriticNN(self.critic_input_dim).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=args.lr)
        
        # 动作标准差 (用于探索)
        self.log_std = nn.Parameter(torch.zeros(self.act_dim).to(device))
        self.actor_optimizer.add_param_group({'params': self.log_std})

    def get_action(self, x):
        mean = self.actor(x)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, dist

    def get_value(self, x, global_state=None):
        if self.args.algo == "mappo":
            # MAPPO: 使用全局状态
            return self.critic(global_state)
        else:
            # IPPO / CPPO (简化版): 仅使用局部观测
            return self.critic(x)

    def update(self, buffer):
        # 解包数据
        obs = buffer['obs']
        actions = buffer['actions']
        log_probs_old = buffer['log_probs']
        rewards = buffer['rewards']
        dones = buffer['dones']
        next_obs = buffer['next_obs']
        
        # 准备 Critic 输入
        if self.args.algo == "mappo":
            # 拼接所有agent的obs作为全局状态: [Batch, n_agents, obs_dim] -> [Batch, n_agents, global_dim]
            batch_size, n_agents, _ = obs.shape
            global_state = obs.view(batch_size, -1).unsqueeze(1).repeat(1, n_agents, 1)
        else:
            global_state = None

        # 计算 Advantage (GAE)
        with torch.no_grad():
            values = self.get_value(obs, global_state).squeeze(-1)
            # 处理 next_state
            if self.args.algo == "mappo":
                next_global_state = next_obs.view(batch_size, -1).unsqueeze(1).repeat(1, n_agents, 1)
                next_values = self.get_value(next_obs, next_global_state).squeeze(-1)
            else:
                next_values = self.get_value(next_obs).squeeze(-1)
                
            deltas = rewards + self.args.gamma * next_values * (1 - dones) - values
            advantages = torch.zeros_like(deltas)
            gae = 0
            for t in reversed(range(deltas.size(0))): 
                advantages = deltas 
            
            returns = advantages + values

        # PPO Update Loop
        for _ in range(self.args.epochs):
            # 获取当前策略的 log_prob 和 entropy
            _, new_log_probs, dist = self.get_action(obs)
            entropy = dist.entropy().sum(dim=-1)
            
            # 计算 Ratio
            ratio = torch.exp(new_log_probs - log_probs_old)
            
            # Surrogate Loss
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.args.clip, 1 + self.args.clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean() - self.args.entropy_coef * entropy.mean()
            
            # Critic Loss
            new_values = self.get_value(obs, global_state).squeeze(-1)
            critic_loss = nn.MSELoss()(new_values, returns)
            
            # 梯度更新
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            
        return actor_loss.item(), critic_loss.item()

# ==========================================
# 3. 训练主循环
# ==========================================

def run_experiment(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running {args.algo} on {args.scenario} with device: {device}")

    # 创建 VMAS 环境
    env = vmas.make_env(
        scenario=args.scenario,
        num_envs=args.num_envs,
        device=device,
        continuous_actions=True,
        # Transport 特定参数: 4个智能体推木块
        n_agents=args.n_agents 
    )

    agent = PPO_Agent(env, args, device)
    # 记录数据
    reward_history = []
    # 进度条
    pbar = tqdm(range(args.max_steps))
    
    obs = env.reset()
    
    
    if isinstance(obs, tuple):
        obs = obs[0]
    
    if isinstance(obs, list):
        obs = torch.stack(obs, dim=1)
    
    for step in pbar:
        # 1. 收集数据 (Rollout)
        # VMAS 的 obs 结构: Tensor [num_envs, n_agents, obs_dim]
        with torch.no_grad():
            action, log_prob, _ = agent.get_action(obs)
        
        action_list = list(action.unbind(1))
        
        # VMAS 严格限制动作必须在 [-1, 1] 之间
        action_list = [torch.clamp(a, -1.0, 1.0) for a in action_list]

        step_result = env.step(action_list)

        if len(step_result) == 5:
            next_obs, rewards, terminated, truncated, info = step_result
            dones = (terminated | truncated).float()
        else:
            next_obs, rewards, dones, info = step_result
        
        if isinstance(dones, torch.Tensor) and dones.dim() == 1:
            dones = dones.unsqueeze(-1)
        # 结果转为 Stacked Tensor 方便存入 Buffer
        if isinstance(next_obs, list): next_obs = torch.stack(next_obs, dim=1)
        if isinstance(rewards, list): rewards = torch.stack(rewards, dim=1)
        if isinstance(dones, list): dones = torch.stack(dones, dim=1)

        # ==============================================================
        # 改进算法 - 距离感知的奖励重塑 (Reward Shaping)
        # ==============================================================
        if args.improved:
            # 根据 transport.py:
            # obs 0-1: agent.pos
            # obs 2-3: agent.vel
            # obs 4-5: package - goal
            # obs 6-7: package - agent 
            
            # 提取物体相对位置 (Batch, Agents, 2)
            rel_pos_to_package = obs[..., 6:8] 
            
            # 计算距离
            dist_to_obj = torch.norm(rel_pos_to_package, dim=-1)
            
            # 计算引导奖励：距离越近，dist越小，shaping_reward (负数) 越接近0，相当于惩罚减小
            shaping_reward = -0.05 * dist_to_obj
            
            # 将其加到环境的原始奖励上
            rewards += shaping_reward


        # 简单的 Buffer 存储当前步 (Online PPO)
        buffer = {
            'obs': obs,
            'actions': action,
            'log_probs': log_prob,
            'rewards': rewards,
            'dones': dones.float(),
            'next_obs': next_obs
        }
        # 2. 更新模型
        # 每隔 update_freq 步或者每一步都更新
        al, cl = agent.update(buffer)
        # 3. 记录日志
        avg_reward = rewards.mean().item()
        reward_history.append(avg_reward)
        
        obs = next_obs
        
        if step % 100 == 0:
            pbar.set_description(f"Algo: {args.algo} | R: {avg_reward:.4f}")

    # 保存结果
    if not os.path.exists('results'):
        os.makedirs('results')
    
    # 区分文件名
    suffix = "_improved" if args.improved else ""
    filename_csv = f'results/{args.scenario}_{args.algo}{suffix}_agents{args.n_agents}.csv'
    filename_png = f'results/{args.scenario}_{args.algo}{suffix}_agents{args.n_agents}.png'
    
    df = pd.DataFrame(reward_history, columns=['reward'])
    df.to_csv(filename_csv, index=False)
    
    plt.figure()
    plt.plot(pd.Series(reward_history).rolling(100).mean())
    plt.title(f"{args.algo} (Improved: {args.improved}) on {args.scenario}")
    plt.xlabel("Steps")
    plt.ylabel("Reward")
    plt.savefig(filename_png)
    plt.close()
    
    print(f"Training finished. Results saved to {filename_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="transport", help="VMAS scenario name")
    parser.add_argument("--algo", type=str, default="ippo", choices=["ippo", "mappo", "cppo"], help="Algorithm type")
    parser.add_argument("--n_agents", type=int, default=4, help="Number of agents")
    parser.add_argument("--num_envs", type=int, default=32, help="Vectorized env count")
    parser.add_argument("--max_steps", type=int, default=5000, help="Total training steps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--clip", type=float, default=0.2, help="PPO clip param")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument("--epochs", type=int, default=5, help="Update epochs per step")
    parser.add_argument("--improved", action="store_true", help="Enable distance-based reward shaping")
    args = parser.parse_args()
    run_experiment(args)