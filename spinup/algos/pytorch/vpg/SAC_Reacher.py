import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import gym
from gym import spaces
import matplotlib.pyplot as plt
from collections import deque
import random
import argparse
from dm_control.suite import reacher
from dm_control.rl import control
from dm_control import suite

class DMControlGymWrapper(gym.Env):
    def __init__(self, domain_name="reacher", task_name="easy", visualize_reward=False):
        self.env = suite.load(domain_name, task_name, visualize_reward=visualize_reward)
        self.action_spec = self.env.action_spec()
        self.action_space = spaces.Box(
            low=self.action_spec.minimum.astype(np.float32),
            high=self.action_spec.maximum.astype(np.float32),
            dtype=np.float32
        )
        obs_spec = self.env.observation_spec()
        self.observation_shapes = {key: obs_spec[key].shape for key in obs_spec}
        total_obs_dim = sum(np.prod(shape) for shape in self.observation_shapes.values())
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(total_obs_dim,), dtype=np.float32
        )
        self.episode_reward = 0
        self.constraint_violations = 0
        self.step_count = 0
        
    def _flatten_observation(self, obs_dict):
        flat_obs = []
        for key in sorted(obs_dict.keys()):
            flat_obs.append(obs_dict[key].flatten())
        return np.concatenate(flat_obs)
    
    def reset(self):
        time_step = self.env.reset()
        self.episode_reward = 0
        self.constraint_violations = 0
        self.step_count = 0
        return self._flatten_observation(time_step.observation)
    
    def step(self, action):
        time_step = self.env.step(action)
        reward = time_step.reward
        done = time_step.last()
        constraint_violated = False
        if hasattr(self.env.task, 'get_constraint'):
            constraint_violated = bool(self.env.task.get_constraint(self.env.physics))
        goal_reached = False
        if hasattr(self.env.task, 'at_target'):
            goal_reached = bool(self.env.task.at_target(self.env.physics))
        self.episode_reward += reward if reward is not None else 0
        if constraint_violated:
            self.constraint_violations += 1
        self.step_count += 1
        info = {
            'constraint_violated': constraint_violated,
            'goal_reached': goal_reached,
            'episode_reward': self.episode_reward,
            'constraint_violations': self.constraint_violations,
            'step_count': self.step_count
        }
        if reward is None:
            reward = 0.0
        return self._flatten_observation(time_step.observation), reward, done, info
    
    def render(self, mode='rgb_array', height=480, width=640, camera_id=0):
        return self.env.physics.render(height=height, width=width, camera_id=camera_id)

class ReplayBuffer:
    def __init__(self, capacity, device):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.device = device
        
    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward.reshape(-1, 1)).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done.reshape(-1, 1)).to(self.device)
        return state, action, reward, next_state, done
    
    def __len__(self):
        return len(self.buffer)

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action, hidden_dim=256):
        super(Actor, self).__init__()
        self.l1 = nn.Linear(state_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        self.max_action = max_action
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0)
        
    def forward(self, state, deterministic=False, with_logprob=True):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        mean = self.mean(a)
        log_std = self.log_std(a)
        log_std = torch.clamp(log_std, min=-20, max=2)
        std = torch.exp(log_std)
        pi_distribution = Normal(mean, std)
        if deterministic:
            pi_action = mean
        else:
            pi_action = pi_distribution.rsample()
        if with_logprob:
            logp_pi = pi_distribution.log_prob(pi_action).sum(axis=-1)
            logp_pi -= (2*(np.log(2) - pi_action - F.softplus(-2*pi_action))).sum(axis=1)
        else:
            logp_pi = None
        pi_action = torch.tanh(pi_action)
        pi_action = self.max_action * pi_action
        return pi_action, logp_pi

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        self.l1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, 1)
        self.l4 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.l5 = nn.Linear(hidden_dim, hidden_dim)
        self.l6 = nn.Linear(hidden_dim, 1)
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0)
        
    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        q2 = F.relu(self.l4(sa))
        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        return q1, q2
    
    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        return q1

class SAC:
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        device,
        discount=0.99,
        tau=0.001, 
        policy_noise=0.2,
        noise_clip=0.5,
        policy_freq=2,
        alpha=0.2,
        automatic_entropy_tuning=True,
        lr=3e-4 
    ):
        self.device = device
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(param.data)   
        self.max_action = max_action
        self.discount = discount
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.total_it = 0
        self.automatic_entropy_tuning = automatic_entropy_tuning
        if self.automatic_entropy_tuning:
            self.target_entropy = -torch.prod(torch.Tensor([action_dim]).to(device)).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha_optim = optim.Adam([self.log_alpha], lr=lr)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha
            
    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        with torch.no_grad():
            action, _ = self.actor(state, deterministic=evaluate, with_logprob=False)
        return action.cpu().data.numpy().flatten()
    
    def train(self, replay_buffer, batch_size=512):
        self.total_it += 1
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)
        with torch.no_grad():
            next_action, next_log_pi = self.actor(next_state)
            if len(next_log_pi.shape) == 1:
                next_log_pi = next_log_pi.unsqueeze(-1) 
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = target_Q - self.alpha * next_log_pi
            target_Q = reward + (1 - done) * self.discount * target_Q
        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()
        if self.total_it % self.policy_freq == 0:
            pi, log_pi = self.actor(state)
            Q1, Q2 = self.critic(state, pi)
            Q = torch.min(Q1, Q2)
            actor_loss = (self.alpha * log_pi - Q).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()
            if self.automatic_entropy_tuning:
                alpha_loss = -(self.log_alpha * (log_pi.detach() + self.target_entropy)).mean()
                self.alpha_optim.zero_grad()
                alpha_loss.backward()
                self.alpha_optim.step()
                self.alpha = self.log_alpha.exp().item()
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)   
            return {
                'critic_loss': critic_loss.item(),
                'actor_loss': actor_loss.item(),
                'alpha_loss': alpha_loss.item() if self.automatic_entropy_tuning else None,
                'alpha': self.alpha
            }
        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': None,
            'alpha_loss': None,
            'alpha': self.alpha
        }

def force_cuda_device_init():
    try:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
        dummy = torch.zeros(1).cuda()
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception as e:
        print(f"Error forcing CUDA initialization: {e}")
    return torch.device("cpu")

def evaluate_policy(policy, domain_name, task_name, eval_episodes=10):
    eval_env = DMControlGymWrapper(domain_name=domain_name, task_name=task_name)
    avg_reward = 0.
    avg_constraint_violations = 0.
    for _ in range(eval_episodes):
        state = eval_env.reset()
        done = False
        episode_reward = 0
        constraint_violations = 0
        while not done:
            action = policy.select_action(np.array(state), evaluate=True)
            state, reward, done, info = eval_env.step(action)
            episode_reward += reward
            if info["constraint_violated"]:
                constraint_violations += 1
        avg_reward += episode_reward
        avg_constraint_violations += constraint_violations
    avg_reward /= eval_episodes
    avg_constraint_violations /= eval_episodes
    return avg_reward, avg_constraint_violations

def save_stats(reward_history, constraint_history, episode_steps_history, checkpoint_dir):
    try:
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.plot(reward_history)
        plt.title('Episode Rewards')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.subplot(1, 3, 2)
        plt.plot(constraint_history)
        plt.title('Constraint Violations')
        plt.xlabel('Episode')
        plt.ylabel('Violations')
        plt.subplot(1, 3, 3)
        plt.plot(episode_steps_history)
        plt.title('Episode Steps')
        plt.xlabel('Episode')
        plt.ylabel('Steps')
        plt.tight_layout()
        plt.savefig(os.path.join(checkpoint_dir, 'training_stats.png'))
        plt.close()
    except Exception as e:
        print(f"Could not save figure: {e}")
    np.savez(
        os.path.join(checkpoint_dir, 'training_data.npz'),
        rewards=np.array(reward_history),
        constraints=np.array(constraint_history),
        steps=np.array(episode_steps_history)
    )

def train_sac(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.force_gpu:
        device = force_cuda_device_init()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    env = DMControlGymWrapper(domain_name=args.domain_name, task_name=args.task_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    print(f"State dim: {state_dim}, Action dim: {action_dim}, Max action: {max_action}")
    policy = SAC(
        state_dim=state_dim,
        action_dim=action_dim,
        max_action=max_action,
        device=device,
        discount=args.discount,
        tau=args.tau,
        policy_noise=args.policy_noise,
        noise_clip=args.noise_clip,
        policy_freq=args.policy_freq,
        alpha=args.alpha,
        automatic_entropy_tuning=args.automatic_entropy_tuning,
        lr=args.learning_rate
    )
    replay_buffer = ReplayBuffer(args.buffer_size, device)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    reward_history = []
    constraint_history = []
    episode_steps_history = []
    total_timesteps = 0
    episode_num = 0
    initial_expl_noise = args.expl_noise
    while total_timesteps < args.max_timesteps:
        episode_reward = 0
        episode_constraint_violations = 0
        episode_steps = 0
        state = env.reset()
        done = False
        while not done and episode_steps < args.max_episode_steps:
            current_noise = max(0.05, initial_expl_noise * (1.0 - total_timesteps/500000))
            if total_timesteps < args.start_timesteps:
                action = env.action_space.sample()
            else:
                action = (
                    policy.select_action(np.array(state))
                    + np.random.normal(0, max_action * current_noise, size=action_dim)
                ).clip(-max_action, max_action)
            next_state, reward, done, info = env.step(action)
            replay_buffer.push(state, action, reward, next_state, float(done))
            state = next_state
            episode_reward += reward
            if info["constraint_violated"]:
                episode_constraint_violations += 1
            if total_timesteps >= args.start_timesteps:
                loss_info = policy.train(replay_buffer, args.batch_size)
                if total_timesteps % 1000 == 0:
                    critic_loss = loss_info['critic_loss']
                    actor_loss = loss_info['actor_loss'] if loss_info['actor_loss'] is not None else "N/A"
                    alpha = loss_info['alpha']
                    print(f"Step {total_timesteps}: Critic loss: {critic_loss:.4f}, Actor loss: {actor_loss}, Alpha: {alpha:.4f}")
            episode_steps += 1
            total_timesteps += 1
            if total_timesteps % args.eval_freq == 0:
                eval_reward, eval_constraint_violations = evaluate_policy(policy, args.domain_name, args.task_name, 
                                                                           eval_episodes=args.eval_episodes)      
                print(f"\nTime steps: {total_timesteps}, Eval reward: {eval_reward:.3f}, "
                      f"Eval constraint violations: {eval_constraint_violations:.2f}")
                if args.save_model:
                    policy_file = os.path.join(args.checkpoint_dir, f"policy_obstacle{total_timesteps}")
                    torch.save(policy.actor.state_dict(), policy_file + "_actor.pth")
                    torch.save(policy.critic.state_dict(), policy_file + "_critic.pth")      
        episode_num += 1
        reward_history.append(episode_reward)
        constraint_history.append(episode_constraint_violations)
        episode_steps_history.append(episode_steps)
        print(f"Ep {episode_num}: Reward={episode_reward:.2f}, Constraints={episode_constraint_violations}, "
              f"Steps={episode_steps}, Total Steps={total_timesteps}")
        if episode_num % 10 == 0:
            save_stats(reward_history, constraint_history, episode_steps_history, args.checkpoint_dir)
    if args.save_model:
        policy_file = os.path.join(args.checkpoint_dir, "final_policy_obstacle")
        torch.save(policy.actor.state_dict(), policy_file + "_actor.pth")
        torch.save(policy.critic.state_dict(), policy_file + "_critic.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain_name", default="reacher", type=str)
    parser.add_argument("--task_name", default="easy", type=str)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--max_timesteps", default=500000, type=int)
    parser.add_argument("--max_episode_steps", default=500, type=int)
    parser.add_argument("--start_timesteps", default=10000, type=int)
    parser.add_argument("--buffer_size", default=1_000_000, type=int)
    parser.add_argument("--batch_size", default=512, type=int)
    parser.add_argument("--expl_noise", default=0.1, type=float)
    parser.add_argument("--learning_rate", default=3e-4, type=float)
    parser.add_argument("--discount", default=0.99, type=float)
    parser.add_argument("--tau", default=0.001, type=float)
    parser.add_argument("--policy_noise", default=0.2, type=float)
    parser.add_argument("--noise_clip", default=0.5, type=float)
    parser.add_argument("--policy_freq", default=2, type=int)
    parser.add_argument("--alpha", default=0.2, type=float)
    parser.add_argument("--automatic_entropy_tuning", default=True, type=bool)
    parser.add_argument("--eval_freq", default=25000, type=int)
    parser.add_argument("--eval_episodes", default=10, type=int)
    parser.add_argument("--checkpoint_dir", default="./checkpoints", type=str)
    parser.add_argument("--save_model", default=True, type=bool)
    parser.add_argument("--force_gpu", default=True, type=bool)
    args = parser.parse_args()
    train_sac(args)