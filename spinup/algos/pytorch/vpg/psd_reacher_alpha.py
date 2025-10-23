
import os, time, pickle, math
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
import mosek
from gym.vector import SyncVectorEnv
import spinup.algos.pytorch.vpg.core as core
from spinup.utils.logx import EpochLogger
from spinup.utils.mpi_pytorch import setup_pytorch_for_mpi, sync_params
from spinup.utils.mpi_tools import proc_id
from SAC_Reacher import DMControlGymWrapper  
import torch.nn.functional as F
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device {device}")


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


def compute_pairwise_subdominance_torch(demos, rollouts, alpha, margin=1e-3): 
    demo_feats_np = np.stack([d['features'] for d in demos]).astype(np.float32)   
    roll_feats_np = np.stack([
        np.stack([step['features'] for step in traj], axis=0).sum(axis=0)
        for traj in rollouts
    ]).astype(np.float32)                                                       
    device = alpha.device
    dtype  = alpha.dtype
    demo_feats = torch.from_numpy(demo_feats_np).to(device=device, dtype=dtype)     
    roll_feats = torch.from_numpy(roll_feats_np).to(device=device, dtype=dtype)    
    demo_feats = demo_feats / 10000.0
    roll_feats = roll_feats / 10000.0
    delta_f = roll_feats.unsqueeze(0) - demo_feats.unsqueeze(1)                  
    z = delta_f * alpha + margin                                                  
    subdom = F.relu(z).sum(dim=2)                                                 
    return subdom

def extract_architecture_from_state_dict(state_dict, state_dim, action_dim):
    weight_keys = [key for key in state_dict.keys() if 'weight' in key and key.startswith('policy.')]
    weight_keys.sort(key=lambda x: int(x.split('.')[1]))
    if not weight_keys:
        return [state_dim, 64, 64, 64, action_dim]  
    layer_sizes = [state_dim]
    for key in weight_keys:
        weight_tensor = state_dict[key]
        if len(weight_tensor.shape) == 2:
            output_size, input_size = weight_tensor.shape
            layer_sizes.append(output_size)
    if len(layer_sizes) < 2:
        return [state_dim, 64, 64, 64, action_dim]
    if layer_sizes[-1] != action_dim:
        last_weight_key = weight_keys[-1]
        last_weight = state_dict[last_weight_key]
        if last_weight.shape[0] == action_dim:
            layer_sizes[-1] = action_dim
        else:
            layer_sizes.append(action_dim)
    return layer_sizes

def remap_state_dict(state_dict, layer_sizes):
    new_state_dict = {}
    weight_keys = sorted([k for k in state_dict.keys() if 'weight' in k and k.startswith('policy.')], 
                        key=lambda x: int(x.split('.')[1]))
    bias_keys = sorted([k for k in state_dict.keys() if 'bias' in k and k.startswith('policy.')],
                      key=lambda x: int(x.split('.')[1]))
    if 'log_std' in state_dict:
        new_state_dict['log_std'] = state_dict['log_std']
    for i, (w_key, b_key) in enumerate(zip(weight_keys, bias_keys)):
        new_idx = i * 2  
        new_w_key = f'policy.{new_idx}.weight'
        new_b_key = f'policy.{new_idx}.bias'  
        new_state_dict[new_w_key] = state_dict[w_key]
        new_state_dict[new_b_key] = state_dict[b_key]
    return new_state_dict

def ensure_dir_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)
    return path

def load_reacher_demos(demos_path, k=15):
    episodes = []
    if os.path.isfile(demos_path) and demos_path.endswith(".pkl"):
        episodes = _load_episodes_from_file(demos_path, k)
    elif os.path.isdir(demos_path):
        for fn in os.listdir(demos_path):
            if not fn.endswith(".pkl"):
                continue    
            file_path = os.path.join(demos_path, fn)
            file_episodes = _load_episodes_from_file(file_path, k)
            episodes.extend(file_episodes)
    else:
        raise ValueError(f"Path {demos_path} is neither a .pkl file nor a directory")
    return episodes

def _load_episodes_from_file(file_path, k=15):
    episodes = []
    data = pickle.load(open(file_path, 'rb'))
    obs_all = data['observations']
    ac_all = data['actions']
    ep_ids = data['episode_ids']
    unique_eps = np.unique(ep_ids)
    if k is not None:
        unique_eps = unique_eps[:k]    
    for ep in unique_eps:
        idx = np.where(ep_ids == ep)[0]
        states = obs_all[idx]
        acts = ac_all[idx]
        dists_to_targ = np.linalg.norm(states[:, 2:4], axis=1)
        dists_to_obs = np.linalg.norm(states[:, 4:6], axis=1)
        cum_targ = dists_to_targ.sum()
        cum_obs = dists_to_obs.sum()
        episodes.append({
            "obs": states,
            "ac": acts,
            "features": np.array([cum_targ, cum_obs], dtype=np.float32)
        })
    return episodes

def compute_normalized_advantages(gamma_optimal, subdominance_matrix):
    normalized_subdominance = np.zeros(subdominance_matrix.shape)
    D, R = subdominance_matrix.shape
    for i in range(D):
        for j in range(R):
            normalized_subdominance[i,j] = subdominance_matrix[i,j] - np.dot(gamma_optimal[i,:], subdominance_matrix[i,:])
    new_ai = []
    for i in range(R):
        new_ai.append(np.dot(normalized_subdominance[:,i], gamma_optimal[:,i]))
    return np.array(new_ai)

def solve_qp_mosek(subdom, marginals, lambda_reg=10):
    num_demos = subdom.shape[0]
    num_rollouts = subdom.shape[1]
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
                    marginals[j],
                    marginals[j])
            task.putcslice(0, n, subdom.flatten())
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
                print(f"QP failed: {task.getsolsta(mosek.soltype.itr)}")
                return None

def make_env():
    return DMControlGymWrapper(domain_name='reacher', task_name='easy')

def collect_batch_trajectories(ac, count, max_envs=1000):
    num_envs = min(count, max_envs)
    remaining = count
    all_trajs = []
    vec_env = SyncVectorEnv([make_env for _ in range(num_envs)])
    while remaining > 0:
        batch_size = min(remaining, num_envs)
        obs = vec_env.reset()
        dones = np.zeros(num_envs, dtype=bool)
        obs_lists = [[] for _ in range(batch_size)]
        act_lists = [[] for _ in range(batch_size)]
        feat_lists = [[] for _ in range(batch_size)]
        while not dones[:batch_size].all():
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                pi, _ = ac.pi(obs_t)
                actions = pi.sample().cpu().numpy()
            next_obs, _, new_dones, _ = vec_env.step(actions)
            for i in range(batch_size):
                if not dones[i]:
                    obs_lists[i].append(obs[i])
                    act_lists[i].append(actions[i])
                    to_t = obs[i][2:4]
                    to_o = obs[i][4:6]
                    feat = np.array([np.linalg.norm(to_t), np.linalg.norm(to_o)], dtype=np.float32)
                    feat_lists[i].append(feat)
            obs = next_obs
            dones = np.logical_or(dones, new_dones)
        for i in range(batch_size):
            obs_array = np.array(obs_lists[i], dtype=np.float32)
            act_array = np.array(act_lists[i], dtype=np.float32)
            feat_array = np.array(feat_lists[i], dtype=np.float32)
            traj = []
            with torch.no_grad():
                obs_t = torch.as_tensor(obs_array, dtype=torch.float32, device=device)
                act_t = torch.as_tensor(act_array, dtype=torch.float32, device=device)
                pi, _ = ac.pi(obs_t)
                log_probs = pi.log_prob(act_t)
            for j in range(len(obs_array)):
                traj.append({
                    "action": act_array[j],
                    "features": feat_array[j],
                    "observation": obs_array[j]
                })
            all_trajs.append(traj)
        remaining -= batch_size
    vec_env.close()
    return all_trajs

def collect_trajectory(env, ac):
    o = env.reset(); done=False; traj=[]
    while not done:
        obs_t = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
        pi, _ = ac.pi(obs_t)
        a = pi.sample()
        logp = pi.log_prob(a)
        a_np = a.cpu().numpy().squeeze()
        o2, _, done, _ = env.step(a_np)
        to_t = o[2:4]; to_o = o[4:6]
        feat = np.array([np.linalg.norm(to_t), np.linalg.norm(to_o)], dtype=np.float32)
        traj.append({
            "observation": o,
            "action": a_np,
            "stored_logp": logp,
            "features": feat
        })
        o = o2
    return traj

def compute_loss_pi_(ac, rollouts, a_i):
    total = 0
    for i, traj in enumerate(rollouts):
        obs = torch.as_tensor(np.stack([s['observation'] for s in traj]), 
                             dtype=torch.float32, device=device)
        act = torch.as_tensor(np.stack([s['action'] for s in traj]), 
                             dtype=torch.float32, device=device)
        pi, _ = ac.pi(obs)
        log_probs = pi.log_prob(act)
        traj_loss = log_probs.sum()
        clipped_ai = max(min(a_i[i], 0.1), -0.1)
        total += (clipped_ai) * traj_loss
    loss = total/len(rollouts)
    return loss, dict(ent=0, loss_mag=abs(loss.item()))

def compute_grad_norm(model):
    return torch.sqrt(sum(p.grad.data.norm()**2 
                         for p in model.parameters() if p.grad is not None)).item()

def extract_architecture_from_bc_policy(state_dict):
    hidden_sizes = []
    layer_idx = 0
    while f'policy.{layer_idx*2}.weight' in state_dict:
        weight_matrix = state_dict[f'policy.{layer_idx*2}.weight']
        hidden_sizes.append(weight_matrix.shape[0])
        layer_idx += 1
    if not hidden_sizes:
        layer_idx = 0
        while f'pi.mu_net.{layer_idx*2}.weight' in state_dict:
            weight_matrix = state_dict[f'pi.mu_net.{layer_idx*2}.weight']
            hidden_sizes.append(weight_matrix.shape[0])
            layer_idx += 1
    if not hidden_sizes:
        print("using default [64, 64]")
        hidden_sizes = [64, 64]
    return {"hidden_sizes": hidden_sizes}

def adapt_policy_to_actor_critic(initial_state_dict, ac):
    new_state_dict = ac.state_dict()
    env = make_env()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    layer_sizes = extract_architecture_from_state_dict(initial_state_dict, state_dim, action_dim)
    remapped_state_dict = remap_state_dict(initial_state_dict, layer_sizes)
    key_mapping = {}
    for i in range(len(layer_sizes)-1):
        key_mapping[f'policy.{i*2}.weight'] = f'pi.mu_net.{i*2}.weight'
        key_mapping[f'policy.{i*2}.bias'] = f'pi.mu_net.{i*2}.bias'
    if 'log_std' in remapped_state_dict:
        key_mapping['log_std'] = 'pi.log_std'
    transferred = 0
    for bc_key, ac_key in key_mapping.items():
        if bc_key in remapped_state_dict and ac_key in new_state_dict:
            if new_state_dict[ac_key].shape == remapped_state_dict[bc_key].shape:
                new_state_dict[ac_key] = remapped_state_dict[bc_key]
                transferred += 1
            else:
                print(f"Shape mismatch for {bc_key} -> {ac_key}: "
                      f"{remapped_state_dict[bc_key].shape} vs {new_state_dict[ac_key].shape}")
    ac.load_state_dict(new_state_dict, strict=False)
    return ac

def reacher_train(env_fn, actor_critic, ac_kwargs,
                  demos1_path, demos2_path,
                  epochs, steps_per_epoch, pi_lr, 
                  lambda_reg, loss_pi_fn, seed, save_freq,
                  output_dir, alpha_lr=1e-2, margin=0.001,initial_policy_path=None):
    setup_pytorch_for_mpi()
    seed = seed + 10000*proc_id()
    torch.manual_seed(seed); np.random.seed(seed)
    ensure_dir_exists(output_dir)
    demos1 = load_reacher_demos(demos1_path)
    demos2 = load_reacher_demos(demos2_path)
    demonstrations = demos1 + demos2
    K = len(demonstrations[0]['features'])
    alpha_param = nn.Parameter(torch.tensor([1.0]*K, device=device, dtype=torch.float32))
    alpha_opt = Adam([alpha_param], lr=alpha_lr)
    alpha_warmup = 0 
    lambda_alpha = 0 
    env = env_fn()
    if initial_policy_path and os.path.exists(initial_policy_path):
        initial_state_dict = torch.load(initial_policy_path, map_location=device)
        layer_sizes = extract_architecture_from_state_dict(
             initial_state_dict,
             env.observation_space.shape[0],
             env.action_space.shape[0]
         )
        hidden_sizes = layer_sizes[1:-1]
        ac_kwargs['hidden_sizes'] = hidden_sizes
        ac = actor_critic(env.observation_space, env.action_space, activation=nn.ReLU, **ac_kwargs).to(device)
        ac = adapt_policy_to_actor_critic(initial_state_dict, ac)
    else:
        if initial_policy_path:
            print(f"Initial policy path {initial_policy_path} not found. Starting with random policy.")
        if ac_kwargs is None:
            ac_kwargs = dict(hidden_sizes=[64, 64, 64, 64])
        ac = actor_critic(env.observation_space, env.action_space, **ac_kwargs).to(device)
    sync_params(ac)
    pi_opt = Adam(ac.pi.parameters(), lr=pi_lr)
    logger = EpochLogger(output_dir=output_dir)
    config_dict = {
        'epochs': epochs,
        'steps_per_epoch': steps_per_epoch,
        'pi_lr': pi_lr,
        'lambda_reg': lambda_reg,
        'loss_pi_fn': loss_pi_fn,
        'seed': seed,
        'save_freq': save_freq,
        'demos1_path': demos1_path,
        'demos2_path': demos2_path,
        'initial_policy_path': initial_policy_path,
        'output_dir': output_dir
    }
    logger.save_config(config_dict)
    best_policy_path = os.path.join(output_dir, "best_reacher_pi.pt")
    max_rollouts = 1000
    if initial_policy_path and os.path.exists(initial_policy_path):
        R = min(len(demonstrations)*2, max_rollouts)
        t_start = time.time()
        initial_rollouts = collect_batch_trajectories(ac, R)
        t_collect = time.time() - t_start
        t_qp_start = time.time()
        alpha = torch.tensor([1.0, 1.0], device=device, dtype=torch.float32)
        with torch.no_grad():
            alpha_det = alpha_param.detach()                        
            initial_subdom = compute_pairwise_subdominance_torch(demonstrations, initial_rollouts, alpha_det, margin=margin)
        initial_subdom = initial_subdom.cpu().numpy().astype(np.float64)
        initial_marg = np.ones(R)/R
        result = solve_qp_mosek(initial_subdom, initial_marg, lambda_reg)
        if result is None:
            best_obj = math.inf
        else:
            initial_γ, initial_marg_duals, initial_demo_duals = result
            best_obj = (initial_γ*initial_subdom).sum()
            print(f"Initial QP objective = {best_obj:.4f}")
    else:
        best_obj = math.inf
    start = time.time()
    for ep in range(epochs):
        R = min(len(demonstrations)*2, max_rollouts)
        t_start = time.time()
        rollouts = collect_batch_trajectories(ac, R)
        alpha = torch.tensor([1.0, 1.0], device=device, dtype=torch.float32)
        with torch.no_grad():
            alpha_det = alpha_param.detach() 
            subdom = compute_pairwise_subdominance_torch(demonstrations, rollouts, alpha_det, margin=margin)
        subdom = subdom.cpu().numpy().astype(np.float64)
        marg = np.ones(R)/R
        result = solve_qp_mosek(subdom, marg, lambda_reg)  
        γ, marginal_duals, demo_duals = result
        if ep >= alpha_warmup and ep % 1 == 0:
            alpha_opt.zero_grad()
            grad_info = compute_alpha_gradients(
                demonstrations, 
                rollouts, 
                alpha_param, 
                γ,
                margin,
                lambda_alpha=lambda_alpha,
                clear_grad=False  
            )
            alpha_before = alpha_param.detach().cpu().numpy().copy()
            alpha_opt.step()
            with torch.no_grad():
                alpha_param.data = alpha_param.data.clamp(min=0.1)
                alpha_param.data /= alpha_param.data.sum()
            alpha_after = alpha_param.detach().cpu().numpy()
        if result is None:
            print(f"epoch {ep} QP optimization failed")
            continue
        num_demos, num_rollouts = subdom.shape
        new_ai = np.zeros(num_rollouts, dtype=np.float32)
        for i in range(num_rollouts):
            total_cost = 0.0
            for j in range(num_demos):
                total_cost += γ[j, i] * subdom[j, i]
            new_ai[i] = total_cost
        for j in range(num_demos):
            min_subdom_value = np.min(subdom[j, :])
            min_subdom_indices = np.where(subdom[j, :] == min_subdom_value)[0]
            if len(min_subdom_indices) > 1:
                feature_sums = np.array([
                    np.sum(np.stack([step['features'] for step in rollouts[i]]).sum(axis=0)) 
                    for i in min_subdom_indices
                ])
                min_feature_idx = np.argmin(feature_sums)
                i_min = min_subdom_indices[min_feature_idx]
            else:
                i_min = min_subdom_indices[0]
            baseline_j = 0.0
            for i in range(num_rollouts):
                baseline_j += γ[j, i] * subdom[j, i]
            new_ai[i_min] -= baseline_j
        obj = (γ*subdom).sum()
        if obj < best_obj:
            best_obj = obj
            torch.save(ac.state_dict(), best_policy_path)
            print(f"epoch {ep} new best QP obj = {obj:.4f}")
        pi_opt.zero_grad()
        if loss_pi_fn=="ali":
            loss_pi, info = compute_loss_pi_(ac, rollouts, new_ai)
        else:
            raise NotImplementedError("Only 'ali' supported here")
        loss_pi.backward()
        gn = compute_grad_norm(ac.pi)
        pi_opt.step()
        logger.store(Epoch=ep,
             LossPi=loss_pi.item(),
             GradNorm=gn,
             QPObj=obj,
             BestQPObj=best_obj,
             AdvantagesMean=np.mean(new_ai),
             AdvantagesStd=np.std(new_ai), 
             Alpha0=float(alpha_det[0].item()),
             Alpha1=float(alpha_det[1].item()),
             )
        logger.log_tabular('Epoch',      ep)
        logger.log_tabular('LossPi',     average_only=True)
        logger.log_tabular('GradNorm',   average_only=True)
        logger.log_tabular('QPObj',      average_only=True)
        logger.log_tabular('BestQPObj',  average_only=True)
        logger.log_tabular('Alpha0', average_only=True)  
        logger.log_tabular('Alpha1', average_only=True)  
        logger.log_tabular('Time',       time.time()-start)
        logger.dump_tabular()

if __name__=='__main__':
    try:
        import multiprocessing
        multiprocessing.set_start_method('spawn')
    except RuntimeError:
        pass 
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demos1_path',        type=str, default='./Reacher_demonstrations/Red_train.pkl')
    parser.add_argument('--demos2_path',        type=str, default='./Reacher_demonstrations/Yellow_train.pkl')
    parser.add_argument('--epochs',             type=int,   default=1000)
    parser.add_argument('--steps',              type=int,   default=4000)
    parser.add_argument('--pi_lr',              type=float, default=3e-3)
    parser.add_argument('--alpha_lr', type=float, default=1e-2, help='Learning rate for the alpha parameters.')
    parser.add_argument('--margin', type=float, default=0.001, help='Margin for subdominance calculation.')
    parser.add_argument('--lambda_reg',         type=float, default=1000)
    parser.add_argument('--loss_pi_fn',         type=str,   choices=['ali'], default='ali')
    parser.add_argument('--seed',               type=int,   default=0)
    parser.add_argument('--save_freq',          type=int,   default=10)
    parser.add_argument('--output_dir',         type=str,   default='./output')
    parser.add_argument('--exp_name',           type=str,   default='reacher_experiment')
    parser.add_argument('--initial_policy_path', type=str,   default=None)
    args = parser.parse_args()
    final_output_dir = os.path.join(args.output_dir, args.exp_name)
    def make_env():
        return DMControlGymWrapper(domain_name='reacher', task_name='easy')
    reacher_train(
        env_fn          = make_env,
        actor_critic    = core.MLPActorCritic,
        ac_kwargs       = dict(hidden_sizes=[64,64]),
        demos1_path     = args.demos1_path,
        demos2_path     = args.demos2_path,
        epochs          = args.epochs,
        steps_per_epoch = args.steps,
        pi_lr           = args.pi_lr,
        alpha_lr        = args.alpha_lr,
        margin          = args.margin,
        lambda_reg      = args.lambda_reg,
        loss_pi_fn      = args.loss_pi_fn,
        seed            = args.seed,
        save_freq       = args.save_freq,
        output_dir      = final_output_dir,
        initial_policy_path = args.initial_policy_path,
    )