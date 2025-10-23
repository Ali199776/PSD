import numpy as np
import torch
from torch.optim import Adam
from torch.optim import RMSprop
import gym
import time
import mosek
import spinup.algos.pytorch.vpg.core as core
from spinup.utils.logx import EpochLogger
from spinup.utils.mpi_pytorch import setup_pytorch_for_mpi, sync_params, mpi_avg_grads
from spinup.utils.mpi_tools import mpi_fork, mpi_avg, proc_id, mpi_statistics_scalar, num_procs
import math
import pickle
import os
import torch.nn as nn
import torch.nn.functional as F
from spinup.envs.pointbot_const import *
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
def compute_alpha_gradients(demonstrations, rollouts, alpha_param, gamma_star, margin,
                           lambda_alpha=0.0001, clear_grad=True):
    device = alpha_param.device
    dtype = alpha_param.dtype
    gamma_t = torch.tensor(gamma_star, device=device, dtype=dtype, requires_grad=False)
    subdom_alpha = compute_pairwise_subdominance_torch(demonstrations, rollouts, alpha_param, margin=margin)
    envelope_loss = (gamma_t * subdom_alpha).sum()
    reg_loss = lambda_alpha * (alpha_param ** 2).sum()
    total_loss = envelope_loss + reg_loss
    total_loss.backward()
    grad_info = {}
    if alpha_param.grad is not None:
        grad_numpy = alpha_param.grad.cpu().numpy()
        grad_info['grad'] = grad_numpy
        grad_info['grad_norm'] = torch.norm(alpha_param.grad).item()
        grad_info['envelope_loss'] = envelope_loss.item()
        grad_info['reg_loss'] = reg_loss.item()
        grad_info['total_loss'] = total_loss.item()
        if clear_grad:
            alpha_param.grad.zero_()
    else:
        grad_info['grad'] = None
        grad_info['grad_norm'] = 0.0
        grad_info['error'] = "No gradient computed"
    return grad_info

def compute_pairwise_subdominance_torch(demonstrations, rollouts, alpha, margin=1):
    demo_features = np.array([demo["features"] for demo in demonstrations])
    rollout_features = []
    for rollout in rollouts:
        rollout_features.append(rollout[-1]['features'])  
    rollout_features = np.array(rollout_features)
    device = alpha.device
    dtype = alpha.dtype
    demo_feats = torch.from_numpy(demo_features.astype(np.float32)).to(device=device, dtype=dtype)
    roll_feats = torch.from_numpy(rollout_features.astype(np.float32)).to(device=device, dtype=dtype)
    demo_feats_scaled = demo_feats.clone()
    roll_feats_scaled = roll_feats.clone()
    demo_feats_scaled[:, 0:2] *= 1/100
    roll_feats_scaled[:, 0:2] *= 1/100
    demo_feats_scaled[:, 2:] /= 10000
    roll_feats_scaled[:, 2:] /= 10000
    num_demos = demo_feats_scaled.shape[0]
    num_rollouts = roll_feats_scaled.shape[0]
    delta_f = roll_feats_scaled.unsqueeze(0) - demo_feats_scaled.unsqueeze(1)
    weighted_delta = delta_f * alpha.unsqueeze(0).unsqueeze(0) + margin
    subdominance = F.relu(weighted_delta).sum(dim=2) 
    return subdominance

def solve_qp_mosek_test(subdominance_matrix, rollout_marginals, lambda_reg=10):
    num_demos = subdominance_matrix.shape[0]
    num_rollouts = subdominance_matrix.shape[1]
    n = num_demos * num_rollouts
    with mosek.Env() as env:
        with env.Task() as task:
            task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.free)
            task.putintparam(mosek.iparam.num_threads, 0)
            task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, 1e-8)
            task.appendvars(n)
            task.putvarboundslice(0, n, 
                                  [mosek.boundkey.ra]*n,
                                  [0.0]*n,
                                  [1.0]*n)
            num_row_constraints = num_demos
            task.appendcons(num_row_constraints)
            for i in range(num_demos):
                idx = [j for j in range(i*num_rollouts, (i+1)*num_rollouts)]
                task.putarow(i, idx, [1.0]*num_rollouts)
                task.putconbound(i, 
                                 mosek.boundkey.fx,
                                 1.0/num_demos,
                                 1.0/num_demos)
            num_marginal_constraints = num_rollouts
            task.appendcons(num_marginal_constraints)
            for j in range(num_rollouts):
                idx = [j + i*num_rollouts for i in range(num_demos)]
                task.putarow(num_demos + j, idx, [1.0]*num_demos)
                task.putconbound(num_demos + j,
                                 mosek.boundkey.fx,
                                 rollout_marginals[j],
                                 rollout_marginals[j])
            task.putcslice(0, n, subdominance_matrix.flatten())
            qsubi = []
            qsubj = []
            qval = []
            for j in range(num_rollouts):
                for i1 in range(num_demos):
                    for i2 in range(i1 + 1):
                        idx1 = i1*num_rollouts + j
                        idx2 = i2*num_rollouts + j
                        qsubi.append(idx1)
                        qsubj.append(idx2)
                        qval.append(lambda_reg)       
            task.putqobj(qsubi, qsubj, qval)
            task.optimize()
            solsta = task.getsolsta(mosek.soltype.itr)
            if solsta == mosek.solsta.optimal:
                gamma = np.zeros(n)
                task.getxx(mosek.soltype.itr, gamma)
                num_constraints = num_demos + num_rollouts
                dual_vars = np.zeros(num_constraints, dtype=float)
                task.gety(mosek.soltype.itr, dual_vars)
                demo_duals = dual_vars[:num_demos]
                marginal_duals = dual_vars[num_demos:]   
                return (gamma.reshape((num_demos, num_rollouts)), marginal_duals, demo_duals)
            else:
                print(f"Optimization failed with status: {solsta}")
                return None
 
def collect_trajectory(env, ac):
    o = env.reset()
    done = False
    traj = []
    while not done:
        obs_tensor = torch.as_tensor(o, dtype=torch.float32).to(device)
        pi, _ = ac.pi(obs_tensor.unsqueeze(0))
        action = pi.sample()  
        logp = pi.log_prob(action)
        action_np = action.cpu().detach().numpy().squeeze()
        next_o, _, d, _ = env.step(action_np)  
        traj.append({
            'observation': o,
            'action': action,
            'stored_logp': logp,
            'features': env.feature.copy()
        })
        o = next_o
        done = d    
    return traj

def compute_loss_pi(ac, rollouts, a_i, gamma_optimal, subdominance_matrix):
    total_loss = torch.tensor(0.0, requires_grad=True).to(device)
    for i, traj in enumerate(rollouts):
        log_probs = torch.stack([step['stored_logp'] for step in traj]).to(device)
        traj_loss = log_probs.sum()  
        a_i[i] = max(min(a_i[i], 0.1), -0.1)
        total_loss = total_loss + ((a_i[i])/100) * traj_loss
    loss_pi = total_loss / len(rollouts)
    pi_info = dict(
        ent=0,
        loss_magnitude=abs(loss_pi.item())
    )
    return loss_pi, pi_info

def compute_logprobs(rollouts):
    traj = rollouts[0]
    traj_logps = torch.stack([x['stored_logp'] for x in traj])
    if traj_logps.ndim == 3:
        logps = [torch.stack([x['stored_logp'] for x in traj]).squeeze(axis=1).sum(axis=1) for traj in rollouts]
    elif traj_logps.ndim == 2:
        logps = [torch.stack([x['stored_logp'] for x in traj]).squeeze(axis=1) for traj in rollouts]
    logps = torch.cat(logps)
    return logps

def compute_subdom_rewards(rollouts,  a_i, gamma_optimal, subdominance_matrix,
            loss_type='dual', normalize=False):
    rollouts_loss = a_i
    rewards = []
    for i, rollout in enumerate(rollouts):
        rollout_rews = torch.zeros(len(rollout))
        rollout_rews[-1] = -rollouts_loss[i]
        rewards.append(rollout_rews)
    return rewards

def compute_returns(rewards, gamma_discount=1.0):
    returns = []
    for rollout_rews in rewards:
        rets = torch.zeros_like(rollout_rews)
        next_ret = 0
        for t in reversed(range(len(rollout_rews))):
            rets[t] = rollout_rews[t] + next_ret
            next_ret = rets[t]
        returns.append(rets)
    return torch.cat(returns)

def compute_loss_pi_rns(ac, rollouts, a_i, gamma_optimal, subdominance_matrix, algo='reinforce'):
    if algo == 'reinforce':
        rewards = compute_subdom_rewards(rollouts, a_i, gamma_optimal, subdominance_matrix)
        returns = compute_returns(rewards, gamma_discount=0.99)
        G_t = returns
    elif algo == 'ppo':
        raise NotImplementedError("ppo")
    else:
        raise Exception(f"Unsupported policy gradient algorithm: {algo}")
    logps = compute_logprobs(rollouts)
    loss_pi = -(G_t*logps).mean()
    obs = torch.as_tensor([step['observation'] for traj in rollouts for step in traj], dtype=torch.float32)
    pi, _ = ac.pi(obs)
    ent = pi.entropy().mean().item()
    pi_info = dict(
        ent=ent,
        loss_magnitude=abs(loss_pi.item())
    )
    return loss_pi, pi_info

def load_demonstrations(demos_path):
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

def pointbot_reinforce(env_fn, actor_critic=core.MLPActorCritic, ac_kwargs=dict(), 
                      pretrained_policy_path=None,
                      steps_per_epoch=4000, epochs=50, pi_lr=3e-3, alpha_lr=5e-4,
                      margin=1.0, max_ep_len=1000, logger_kwargs=dict(), save_freq=10, 
                      seed=0, lambda_reg=0, demos_path=None, loss_pi_fn="ali"):
    best_qp_objective = float('inf') 
    env = env_fn()
    demonstrations = load_demonstrations(demos_path)
    K = len(demonstrations[0]['features']) 
    alpha_param = nn.Parameter(torch.tensor([1.0]*K, device=device, dtype=torch.float32))
    alpha_opt = Adam([alpha_param], lr=alpha_lr) 
    alpha_warmup = 0 
    lambda_alpha = 0  
    logger = EpochLogger(**logger_kwargs)
    logger.save_config(locals())
    best_qp_objective = float('inf')
    best_model_path = os.path.join(logger.output_dir, 'pyt_save', 'best_model.pt')
    def save_best_model(model, qp_objective, current_epoch):
        print(f"New best QP objective: {qp_objective:.6f}")
        os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
        torch.save(model, best_model_path)
    seed += 10000 * proc_id()
    torch.manual_seed(seed)
    np.random.seed(seed)
    ac = actor_critic(env.observation_space, env.action_space, **ac_kwargs)
    ac = ac.to(device)
    if pretrained_policy_path:
        try:
            pretrained_model = torch.load(pretrained_policy_path, map_location=device) 
            if hasattr(pretrained_model, 'pi'):
                ac.pi.load_state_dict(pretrained_model.pi.state_dict())
            else:
                ac.pi.load_state_dict(pretrained_model) 
        except Exception as e:
            print(f"Error loading pretrained policy: {e}")
            raise
    sync_params(ac)
    pi_optimizer = Adam(ac.pi.parameters(), lr=pi_lr)
    logger.setup_pytorch_saver(ac)
    def update():
        nonlocal best_qp_objective
        all_rollouts = []
        num_rollouts_per_demo = 3
        for i in range(len(demonstrations)):
            for j in range(num_rollouts_per_demo):
                traj = collect_trajectory(env, ac)
                all_rollouts.append(traj)
        with torch.no_grad():
            alpha_det = alpha_param.detach() 
            subdom_torch = compute_pairwise_subdominance_torch(demonstrations, all_rollouts, alpha_det, margin=margin)
        subdominance_matrix = subdom_torch.cpu().numpy().astype(np.float64)
        total_rollouts = len(demonstrations) * num_rollouts_per_demo
        rollout_marginals = np.ones(total_rollouts) / total_rollouts
        result = solve_qp_mosek_test(subdominance_matrix, rollout_marginals, lambda_reg)
        if result is None:
            raise Exception("QP optimization failed")
        gamma_optimal, a_i, b_i = result
        contributions = []
        for i in range(len(all_rollouts)):
            contributions.append(np.dot(gamma_optimal[:,i], subdominance_matrix[:,i]))
        normalized_subdominace = np.zeros(subdominance_matrix.shape)
        for i in range(normalized_subdominace.shape[0]):
            for j in range(normalized_subdominace.shape[1]):
                normalized_subdominace[i,j] = subdominance_matrix[i,j] - np.dot(gamma_optimal[i,:], subdominance_matrix[i,:])
        new_ai = []
        for i in range(normalized_subdominace.shape[1]):
            new_ai.append(np.dot(normalized_subdominace[:,i], gamma_optimal[:,i]))
        qp_objective = np.sum(np.multiply(gamma_optimal, subdominance_matrix))
        if qp_objective < best_qp_objective:
            best_qp_objective = qp_objective
            save_best_model(ac, qp_objective, epoch)
        if epoch >= alpha_warmup and epoch % 1 == 0:
            alpha_opt.zero_grad()
            grad_info = compute_alpha_gradients(
                demonstrations, 
                all_rollouts, 
                alpha_param, 
                gamma_optimal,
                margin=margin,
                lambda_alpha=lambda_alpha,
                clear_grad=False 
            )
            alpha_opt.step()
            with torch.no_grad():
                alpha_param.data = alpha_param.data.clamp(min=0.1)
                alpha_param.data /= alpha_param.data.sum()
        pi_optimizer.zero_grad()
        if loss_pi_fn == "ali":
            loss_pi, pi_info = compute_loss_pi(ac, all_rollouts, new_ai, gamma_optimal, subdominance_matrix)
        elif loss_pi_fn == "rns":
            loss_pi, pi_info = compute_loss_pi_rns(ac, all_rollouts, new_ai, gamma_optimal, subdominance_matrix)
        loss_pi.backward()
        grad_norm = compute_grad_norm(ac.pi)
        pi_optimizer.step() 
        alpha_current = alpha_param.detach().cpu().numpy()
        logger.store(LossPi=loss_pi.item(), 
                    Entropy=pi_info['ent'],
                    ai_mean=a_i.mean(),
                    ai_std=a_i.std(),
                    GradNorm=grad_norm,
                    QPObjective=qp_objective,
                    BestQPObjective=best_qp_objective,  
                    B_i_values=b_i,
                    **{f'Alpha{i}': float(alpha_current[i]) for i in range(len(alpha_current))} 
                    )
        return loss_pi.item()
    start_time = time.time()
    for epoch in range(epochs):
        loss = update()
        logger.log_tabular('Epoch', epoch)
        logger.log_tabular('TotalEnvInteracts', (epoch+1)*steps_per_epoch)
        logger.log_tabular('LossPi', average_only=True)
        logger.log_tabular('Entropy', average_only=True)
        logger.log_tabular('ai_mean', average_only=True)
        logger.log_tabular('ai_std', average_only=True)
        logger.log_tabular('GradNorm', average_only=True)
        logger.log_tabular('QPObjective', average_only=True)
        logger.log_tabular('BestQPObjective', average_only=True)  
        logger.log_tabular('B_i_values', with_min_and_max=True)
        alpha_current = alpha_param.detach().cpu().numpy()
        for i in range(len(alpha_current)):
            logger.log_tabular(f'Alpha{i}', average_only=True)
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
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--epochs', type=int, default=4000)
    parser.add_argument('--exp_name', type=str, default='pointbot_experiment')
    parser.add_argument('--run_suffix', type=str, default='1')
    parser.add_argument('--policy_lr', type=float, default=3e-5)
    parser.add_argument('--alpha_lr', type=float, default=5e-4, help='Learning rate for the alpha parameters.')
    parser.add_argument('--margin', type=float, default=0.001, help='Margin for subdominance calculation.')
    parser.add_argument('--lambda_reg', type=float, default=0)
    parser.add_argument('--pretrained_policy', type=str, default=None)
    parser.add_argument('--demos_path', type=str, default="demonstrations/pointbot_demos")
    parser.add_argument('--loss_pi_fn', type=str, default="ali") # options: ["ali", "rns"]
    parser.add_argument('--output_dir', type=str, default=None) 
    args = parser.parse_args()
    full_exp_name = f"{args.exp_name}_{args.run_suffix}"
    from spinup.utils.run_utils import setup_logger_kwargs
    logger_kwargs = setup_logger_kwargs(full_exp_name, args.seed, data_dir=args.output_dir)
    hidden_sizes = [args.hid] * args.l
    pointbot_reinforce(lambda : gym.make(args.env), 
                      actor_critic=core.MLPActorCritic,
                      ac_kwargs=dict(hidden_sizes=hidden_sizes),
                      pretrained_policy_path=args.pretrained_policy,  
                      seed=args.seed,
                      steps_per_epoch=args.steps,
                      epochs=args.epochs,
                      pi_lr=args.policy_lr,
                      alpha_lr=args.alpha_lr,
                      margin=args.margin,
                      lambda_reg=args.lambda_reg,
                      logger_kwargs=logger_kwargs,
                      demos_path=args.demos_path,
                      loss_pi_fn=args.loss_pi_fn)