import numpy as np
import torch
from torch.optim import Adam
import gym
import time
import spinup.algos.pytorch.vpg.core as core
from spinup.utils.logx import EpochLogger
from spinup.utils.mpi_tools import proc_id
import pickle
import os
import torch.nn as nn

def load_demonstrations(demos_path="demonstrations/pointbot_demos"):
    demo_states = []
    demo_actions = []
    demo_features = []
    pickle_files = []
    for filename in os.listdir(demos_path):
        if filename.endswith(".pkl"):
            pickle_files.append(os.path.join(demos_path, filename))
    for file in pickle_files:
        with open(file, 'rb') as handle:
            b = pickle.load(handle)
            demo_states += [b["Good_states"]]
            demo_actions += [b["Good_actions"]]
            demo_features += [b["Good_feature"]]  
    demonstrations = [{"obs": states, "ac": actions, "features": features} 
                     for states, actions, features in zip(demo_states, demo_actions, demo_features)]
    return demonstrations

def compute_grad_norm(model):
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

def pointbot_imitation(env_fn, actor_critic=core.MLPActorCritic, ac_kwargs=dict(), 
                      epochs=50, pi_lr=3e-4, demo_batch_size=4,
                      logger_kwargs=dict(), save_freq=10, seed=0, demos_path=None):
    env = env_fn()
    demonstrations = load_demonstrations(demos_path)
    logger = EpochLogger(**logger_kwargs)
    logger.save_config(locals())
    seed += 10000 * proc_id()
    torch.manual_seed(seed)
    np.random.seed(seed)
    ac = actor_critic(env.observation_space, env.action_space, **ac_kwargs)
    var_counts = core.count_vars(ac.pi)
    logger.log('\nNumber of parameters: \t pi: %d\n'%var_counts)
    pi_optimizer = Adam(ac.pi.parameters(), lr=pi_lr)
    logger.setup_pytorch_saver(ac)

    def update():
        total_loss = torch.tensor(0.0, requires_grad=True)
        total_entropy = 0.0
        if demo_batch_size and demo_batch_size < len(demonstrations):
            batch_indices = np.random.choice(len(demonstrations), 
                                        size=demo_batch_size, 
                                        replace=False)
            demo_batch = [demonstrations[i] for i in batch_indices]
        else:
            demo_batch = demonstrations
        for demo in demo_batch:
            obs = torch.as_tensor(demo['obs'], dtype=torch.float32)
            actions = torch.as_tensor(demo['ac'], dtype=torch.float32)
            min_len = min(len(obs), len(actions))
            obs = obs[:min_len]
            actions = actions[:min_len]
            pi, _ = ac.pi(obs)  
            log_probs = pi.log_prob(actions)
            entropy = pi.entropy().mean().item()
            total_entropy += entropy
            demo_loss = -log_probs.sum()
            total_loss = total_loss + demo_loss
        
        loss = total_loss / len(demo_batch)
        avg_entropy = total_entropy / len(demo_batch)
        pi_optimizer.zero_grad()
        loss.backward()
        grad_norm = compute_grad_norm(ac.pi)
        pi_optimizer.step()
        logger.store(LossPi=loss.item(),
                    GradNorm=grad_norm,
                    Entropy=avg_entropy)
        return loss.item()

    start_time = time.time()   
    for epoch in range(epochs):
        loss = update()
        logger.log_tabular('Epoch', epoch)
        logger.log_tabular('LossPi', average_only=True)
        logger.log_tabular('GradNorm', average_only=True)
        logger.log_tabular('Entropy', average_only=True)
        logger.log_tabular('Time', time.time()-start_time)
        logger.dump_tabular()
        if (epoch % save_freq == 0) or (epoch == epochs-1):
            logger.save_state({'env': env}, None)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='PointBot-v0')
    parser.add_argument('--hid', type=int, default=64)
    parser.add_argument('--l', type=int, default=4)
    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=4000)
    parser.add_argument('--exp_name', type=str, default='pointbot_imitation_no_cond_lessgood_4000')
    parser.add_argument('--demo_batch_size', type=int, default=10)
    parser.add_argument('--run_suffix', type=str, default='1')
    parser.add_argument('--policy_lr', type=float, default=1e-3)
    parser.add_argument('--demos_path', type=str, default="demonstrations/pointbot_demos")
    args = parser.parse_args()
    full_exp_name = f"{args.exp_name}_{args.run_suffix}"
    from spinup.utils.run_utils import setup_logger_kwargs
    logger_kwargs = setup_logger_kwargs(full_exp_name, args.seed)
    hidden_sizes = [args.hid] * args.l
    pointbot_imitation(lambda : gym.make(args.env), 
                      actor_critic=core.MLPActorCritic,
                      ac_kwargs=dict(hidden_sizes=hidden_sizes),
                      seed=args.seed, 
                      epochs=args.epochs,
                      pi_lr=args.policy_lr,
                      demo_batch_size=args.demo_batch_size,
                      logger_kwargs=logger_kwargs,
                      demos_path=args.demos_path)