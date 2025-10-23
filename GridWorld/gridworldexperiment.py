import mdp
import mdp_worlds
import utils
import numpy as np
import random 
import bayesian_irl
import plot_gridworld as pg
import matplotlib.pyplot as plt
import json
import os
import maxent
import mosek
import cvxpy as cp
from collections import defaultdict
from scipy.optimize import linprog
from scipy.optimize import minimize


def count_features(trajectory, state_features):
    feature_counts = np.zeros(state_features.shape[1])  
    for state, action in trajectory:
        features = state_features[state]
        feature_counts += features  
    return feature_counts


def create_random_subsets(data, num_versions=10):
    data = list(data)  
    random.shuffle(data)  
    subsets = []
    total = len(data)
    for i in range(num_versions):
        fraction = 1.0 - (i / num_versions)
        size = int(total * fraction)
        subset = data[:size]
        subsets.append(subset)  
    return subsets


def BIRL(traj_demonstrations, mdp_env, max_attempts=10, loglik_threshold=-300):
    import warnings
    from scipy.optimize import OptimizeWarning
    from scipy.linalg import LinAlgWarning
    import numpy as np
    import io
    import sys
    import re

    class OptimizationError(Exception):
        pass

    def warning_handler(message, category, filename, lineno, file=None, line=None):
        if category in [OptimizeWarning, LinAlgWarning]:
            raise OptimizationError(str(message))

    loglik_pattern = re.compile(r"loglik\s*=\s*([-\d.]+)")

    original_showwarning = warnings.showwarning
    warnings.showwarning = warning_handler

    try:
        beta = 10.0
        step_stdev = 0.2
        burn = 500
        skip = 5
        num_samples = 2000
        mcmc_norm = "l2"
        likelihood = "birl"

        demo_set = set()
        for demo in traj_demonstrations:
            for s_a in demo:
                demo_set.add(s_a)
        demonstrations = list(demo_set)

        for attempt in range(1, max_attempts + 1):
            try:
                stdout_buffer = io.StringIO()
                sys_stdout_original = sys.stdout
                sys.stdout = stdout_buffer

                try:
                    birl = bayesian_irl.BayesianIRL(
                        mdp_env, beta, step_stdev, debug=False,
                        mcmc_norm=mcmc_norm, likelihood=likelihood
                    )
                    map_w, map_u, r_chain, u_chain = birl.sample_posterior(
                        demonstrations, num_samples, True
                    )
                finally:
                    sys.stdout = sys_stdout_original

                captured_text = stdout_buffer.getvalue()
                all_logliks = loglik_pattern.findall(captured_text)
                if not all_logliks:
                    print(f"[BIRL] Attempt {attempt}: No 'loglik' found in output. Retrying...")
                    continue
                final_loglik_str = all_logliks[-1]  # the last match
                final_loglik = float(final_loglik_str)

                print(f"[BIRL] Attempt {attempt}: final loglik = {final_loglik:.4f}")

                if final_loglik < loglik_threshold:
                    print(f"[BIRL] Attempt {attempt}: final loglik < {loglik_threshold}, retrying...")
                    continue

                if r_chain is None or any(isinstance(x, str) for x in r_chain.flatten()):
                    print(f"[BIRL] Attempt {attempt}: Invalid MCMC result. Retrying...")
                    continue

                r_chain_burned = r_chain[burn::skip]

                Rsa = utils.convert_w_to_rsa(r_chain_burned, mdp_env)

                print(f"[BIRL] Attempt {attempt} succeeded with final loglik {final_loglik:.4f}.")
                return demonstrations, Rsa, r_chain_burned

            except OptimizationError as w:
                print(f"[BIRL] Attempt {attempt} => solver warning: {w}")
                print("[BIRL] Retrying...")
                continue
            except Exception as e:
                print(f"[BIRL] Attempt {attempt} => exception: {e}")
                print("[BIRL] Retrying...")
                continue

        print(f"[BIRL] Failed after {max_attempts} attempts.")
        return None, None, None

    finally:
        warnings.showwarning = original_showwarning



def LPAL(traj_demonstrations, mdp_env, state_features, horizon=10, num_samples=1000):
    u_expert = utils.u_sa_from_demos(traj_demonstrations, mdp_env)
    lpal_usa = mdp.solve_lpal_policy(mdp_env, u_expert)
    print("lpal policy")
    utils.print_policy_from_occupancies(lpal_usa, mdp_env)
    utils.print_stochastic_policy_action_probs(lpal_usa, mdp_env)
    start_state = mdp_env.init_states[1] if len(mdp_env.init_states) > 0 else 0
    lpal_trajectories = [
        utils.rollout_from_usa(start_state, horizon, lpal_usa, mdp_env)
        for _ in range(num_samples)  
    ]
    lpal_features_list = [
        count_features(lpal_trajectory, state_features)
        for lpal_trajectory in lpal_trajectories
    ]
    return lpal_features_list


def MAXENT(traj_demonstrations, mdp_env, state_features, horizon=10, num_samples = 1000):
    maxent_demos = []
    for d in traj_demonstrations:
        demo = []
        for s,a in d:
            demo.append(s)
        maxent_demos.append(demo)
    maxent_usa, r_weights, maxent_pi = maxent.calc_max_ent_u_sa(mdp_env, maxent_demos)
    print("max ent policy")
    utils.print_policy_from_occupancies(maxent_usa, mdp_env)
    utils.print_stochastic_policy_action_probs(maxent_usa, mdp_env)  
    start_state = mdp_env.init_states[1] if len(mdp_env.init_states) > 0 else 0
    maxent_trajectories = [
        utils.rollout_from_usa(start_state, horizon, maxent_usa, mdp_env)
        for _ in range(num_samples)  
    ]
    maxent_features_list = [
        count_features(maxent_trajectory, state_features)
        for maxent_trajectory in maxent_trajectories
    ]
    return maxent_features_list


def BROIL(traj_demonstrations, mdp_env, demonstrations, Rsa, r_chain_burned, state_features, horizon=10, max_attempts=10):
    import warnings
    from scipy.optimize import OptimizeWarning
    from scipy.linalg import LinAlgWarning
    import numpy as np
    
    class OptimizationError(Exception):
        pass

    def warning_handler(message, category, filename, lineno, file=None, line=None):
        if category in [OptimizeWarning, LinAlgWarning]:
            raise OptimizationError(str(message))

    original_showwarning = warnings.showwarning
    warnings.showwarning = warning_handler
    
    try:
        for attempt in range(1, max_attempts + 1):
            try:
                lambdas = [0.]
                alpha = 0.95
                
                for lamda in lambdas:
                    print(f"\n[BROIL] Attempt {attempt}")
                    print("ALPHA", alpha, "LAMBDA", lamda)
                    print("------ Regret Solution ---------")

                    debug = False
                    n = r_chain_burned.shape[0]
                    posterior_probs = np.ones(n) / n
                    
                    traj_demonstrations = [demonstrations]
                    u_expert = utils.u_sa_from_demos(traj_demonstrations, mdp_env)
                    
                    regret_opt_usa, cvar_value, exp_ret = mdp.solve_max_cvar_policy(
                        mdp_env, 
                        u_expert, 
                        r_chain_burned.transpose(), 
                        posterior_probs, 
                        alpha, 
                        debug, 
                        lamda
                    )

                    if regret_opt_usa is None or np.any(np.isnan(regret_opt_usa)):
                        print(f"[BROIL] Attempt {attempt}: Invalid solution. Retrying...")
                        continue
                        
                    print(f"[BROIL] Attempt {attempt} succeeded.")
                    print("Policy for lambda={} and alpha={}".format(lamda, alpha))
                    utils.print_policy_from_occupancies(regret_opt_usa, mdp_env)

                    regret_returns = np.sort(np.dot(Rsa, regret_opt_usa))
                    start_state = mdp_env.init_states[1] if len(mdp_env.init_states) > 0 else 0
                    regret_trajectory = utils.rollout_from_usa(start_state, horizon, regret_opt_usa, mdp_env)
                    regret_features = count_features(regret_trajectory, state_features)
                    return regret_features

            except OptimizationError as w:
                print(f"[BROIL] Attempt {attempt} => solver warning: {w}")
                print("[BROIL] Retrying...")
                continue
            except Exception as e:
                print(f"[BROIL] Attempt {attempt} => unexpected error: {e}")
                print("[BROIL] Retrying...")
                continue

        print(f"[BROIL] Failed after {max_attempts} attempts.")
        return np.zeros(state_features.shape[1])
        
    finally:
        warnings.showwarning = original_showwarning


def calculate_subdominance(demo_features, rollout_features, margin=0):
    demo_features = np.array(demo_features)
    rollout_features = np.array(rollout_features)
    return np.maximum(0, rollout_features - demo_features + margin).sum()



def prune_rollouts(rollout_features):
    num_rollouts = len(rollout_features)
    subdominance_matrix_rollouts = np.zeros((num_rollouts, num_rollouts))
    for i, rollout_feat_i in enumerate(rollout_features):
        for j, rollout_feat_j in enumerate(rollout_features):
            subdominance_matrix_rollouts[i, j] = calculate_subdominance(rollout_feat_j, rollout_feat_i, 0)
    prune_indecies= set()       
    for i in range(num_rollouts):
        for j in range(num_rollouts):
            if i!=j and subdominance_matrix_rollouts[i][j] == 0:
                prune_indecies.add(j)
    pruned_rollout_features = [
        rollout_features[i] for i in range(len(rollout_features)) if i not in prune_indecies
    ]
    return pruned_rollout_features


def solve_qp_mosek_train(subdominance_matrix, num_demos, num_rollouts, lambda_reg=0.001):
    n = num_demos * num_rollouts
    with mosek.Env() as env:
        with env.Task() as task:
            task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.free)
            task.putintparam(mosek.iparam.num_threads, 0)  # Use all available threads
            task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, 1e-10)
            task.appendvars(n)
            task.putvarboundslice(0, n, 
                                [mosek.boundkey.ra] * n,  
                                [0.0] * n,                
                                [1.0] * n)               
            for i in range(num_demos):
                task.appendcons(1)
                idx = [j for j in range(i * num_rollouts, (i + 1) * num_rollouts)]
                task.putarow(i, idx, [1.0] * num_rollouts)
                task.putconbound(i, 
                               mosek.boundkey.fx,  
                               1.0/num_demos,      
                               1.0/num_demos)      
            
            task.putcslice(0, n, subdominance_matrix.flatten())
            qsubi = []  
            qsubj = []  
            qval = []   
            for j in range(num_rollouts):  
                for i1 in range(num_demos):  
                    for i2 in range(i1 + 1):  
                        idx1 = i1 * num_rollouts + j 
                        idx2 = i2 * num_rollouts + j 
                        qsubi.append(idx1)  
                        qsubj.append(idx2) 
                        qval.append(lambda_reg)  
            task.putqobj(qsubi, qsubj, qval)
            task.optimize()
            solsta = task.getsolsta(mosek.soltype.itr)
            if solsta == mosek.solsta.optimal:
                gamma = np.zeros(n)
                task.getxx(mosek.soltype.itr, gamma)
                return gamma.reshape((num_demos, num_rollouts))
            else:
                print(f"Optimization failed with status: {solsta}")
                return np.ones((num_demos, num_rollouts)) / (num_rollouts * num_demos)


def solve_qp_mosek_test(subdominance_matrix, num_demos, num_rollouts, rollout_marginals, lambda_reg=0):
    n = num_demos * num_rollouts
    with mosek.Env() as env:
        with env.Task() as task:
            task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.free)
            task.putintparam(mosek.iparam.num_threads, 0)  # Use all available threads
            task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, 1e-8)
            task.appendvars(n)
            task.putvarboundslice(0, n, 
                                [mosek.boundkey.ra] * n,  
                                [0.0] * n,                
                                [1.0] * n)               
            num_row_constraints = num_demos
            task.appendcons(num_row_constraints)
            for i in range(num_demos):
                idx = [j for j in range(i * num_rollouts, (i + 1) * num_rollouts)]
                task.putarow(i, idx, [1.0] * num_rollouts)
                task.putconbound(i, 
                               mosek.boundkey.fx,  
                               1.0/num_demos,     
                               1.0/num_demos)     
            num_marginal_constraints = num_rollouts
            task.appendcons(num_marginal_constraints)
            
            for j in range(num_rollouts):
                idx = [j + i * num_rollouts for i in range(num_demos)]
                task.putarow(num_demos + j, idx, [1.0] * num_demos)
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
                        idx1 = i1 * num_rollouts + j  
                        idx2 = i2 * num_rollouts + j  
                        qsubi.append(idx1)  
                        qsubj.append(idx2) 
                        qval.append(lambda_reg)  
            task.putqobj(qsubi, qsubj, qval)
            task.putqobj(qsubi, qsubj, qval)
            task.optimize()
            solsta = task.getsolsta(mosek.soltype.itr)
            if solsta == mosek.solsta.optimal:
                gamma = np.zeros(n)
                task.getxx(mosek.soltype.itr, gamma)
                return gamma.reshape((num_demos, num_rollouts))
            else:
                print(f"Optimization failed with status: {solsta}")
                return np.ones((num_demos, num_rollouts)) / (num_rollouts * num_demos)


def get_paired_rollout_features(gamma_optimal, rollout_features):
    paired_rollouts = []
    num_demos = gamma_optimal.shape[0]
    for i in range(num_demos):
        j = np.argmax(gamma_optimal[i])  
        paired_rollout_feature = rollout_features[j]
        paired_rollouts.append(paired_rollout_feature)
    return paired_rollouts

def SDI(rollout_features, demo_features):
    num_demos = len(demo_features)
    num_rollouts = len(rollout_features)
    subdominance_matrix = np.zeros((num_demos, num_rollouts))
    for i, demo_feat in enumerate(demo_features):
        for j, rollout_feat in enumerate(rollout_features):
            subdominance_matrix[i, j] = calculate_subdominance(demo_feat, rollout_feat,0.5)
    gamma_optimal = solve_qp_mosek_train(subdominance_matrix, num_demos, num_rollouts)
    return gamma_optimal

def set_random_weights(mdp_env, num_weight_sets=1000):
    state_features = mdp_env.state_features 
    num_features = state_features.shape[1]
    random_weights = []
    for _ in range(num_weight_sets):
        raw_weights = np.random.uniform(-1, 0, size=num_features)
        scaled_weights = raw_weights / np.sum(raw_weights) * -1
        random_weights.append(scaled_weights)
    return random_weights

def compute_percentage_satisfying_sdi(
        random_weights, demo_test_features, rollout_features, c_values, gamma_optimal
):
    satisfy_count = 0
    rollout_probabilities = gamma_optimal.sum(axis=0)
    eps = 1e-10 
    prob_equality_eps = 1e-3
    for weights in random_weights:
        rollout_utilities = np.dot(rollout_features, weights)
        demo_utilities = np.dot(demo_test_features, weights)
        condition_satisfied_for_all_c = True
        for c in c_values:
            exceeds_threshold = rollout_utilities > c
            p_rollout = np.sum(rollout_probabilities[exceeds_threshold])
            if np.abs(p_rollout - 1.0) < eps:
                p_rollout = 1.0
            p_demo = np.mean(demo_utilities > c)
            if p_rollout + prob_equality_eps < p_demo:
                condition_satisfied_for_all_c = False
                break
        if condition_satisfied_for_all_c:
            satisfy_count += 1
    return (satisfy_count / len(random_weights)) * 100

def compute_percentage_satisfying_helper(
    random_weights, demo_test_features, rollout_features, c_values
):
    satisfy_count = 0
    for weights in random_weights:
        demo_utilities = np.dot(demo_test_features, weights)
        rollout_utilities = np.dot(rollout_features, weights)
        if np.isscalar(rollout_utilities):
            rollout_utilities = np.array([rollout_utilities])
        condition_satisfied_for_all_c = True
        for c in c_values:
            p_demo = np.mean(demo_utilities > c)
            p_rollout = np.mean(rollout_utilities > c)
            if p_rollout < p_demo:
                condition_satisfied_for_all_c = False
                break
        if condition_satisfied_for_all_c:
            satisfy_count += 1
    return (satisfy_count / len(random_weights)) * 100

def get_paired_subdominance_sum(gamma_optimal, rollout_features, subdominance_matrix):
    return np.sum(gamma_optimal * subdominance_matrix)


def compute_and_print_percentages_all_algorithms(
   mdp_env, demo_train_features, demo_test_features, pruned_rollout_features, traj_demonstrations, random_weights, c_values, state_features
):
    demonstrations, Rsa, r_chain_burned = BIRL(traj_demonstrations, mdp_env)
    maxent_features = MAXENT(traj_demonstrations, mdp_env, state_features)
    lpal_features = LPAL(traj_demonstrations, mdp_env, state_features)
    gamma_optimal = SDI(pruned_rollout_features, demo_train_features)

    rollout_marginals = gamma_optimal.sum(axis=0)
    num_demos = len(demo_test_features)
    subdominance_matrix_test = np.zeros((num_demos, len(pruned_rollout_features)))
    for i, demo_feat in enumerate(demo_test_features):
        for j, rollout_feat in enumerate(pruned_rollout_features):
            subdominance_matrix_test[i, j] = calculate_subdominance(demo_feat, rollout_feat)
    gamma_optimal_test = solve_qp_mosek_test(subdominance_matrix_test, num_demos, len(pruned_rollout_features), rollout_marginals)
    test_subdom_sum = get_paired_subdominance_sum(gamma_optimal_test, pruned_rollout_features, subdominance_matrix_test)
    regret_features = BROIL(traj_demonstrations, mdp_env, demonstrations, Rsa, r_chain_burned, state_features)

    maxent_percentage = compute_percentage_satisfying_helper(
        random_weights=random_weights,
        demo_test_features=demo_test_features,
        rollout_features=maxent_features,
        c_values=c_values
    )

    lpal_percentage = compute_percentage_satisfying_helper(
        random_weights=random_weights,
        demo_test_features=demo_test_features,
        rollout_features=lpal_features,
        c_values=c_values
    )
    
    regret_percentage = compute_percentage_satisfying_helper(
        random_weights=random_weights,
        demo_test_features=demo_test_features,
        rollout_features=regret_features,
        c_values=c_values
    )

    sdi_percentage = compute_percentage_satisfying_sdi(
        random_weights=random_weights,
        demo_test_features=demo_test_features,
        rollout_features=pruned_rollout_features,
        c_values=c_values,
        gamma_optimal=gamma_optimal
    )
    
    demo_vs_maxent = []
    for demo in demo_test_features:
        count = 0
        for rollout in maxent_features:
            if all(a <= b for a, b in zip(rollout, demo)):
                count += 1
        demo_vs_maxent.append(count/len(maxent_features))

    demo_vs_lpal = []
    for demo in demo_test_features:
        count = 0
        for rollout in lpal_features:
            if all(a <= b for a, b in zip(rollout, demo)):
                count += 1
        demo_vs_lpal.append(count/len(lpal_features))

    demo_vs_PSD = []
    for demo in demo_test_features:
        temp_prob = 0
        for i in range(len(pruned_rollout_features)):
            if all(a <= b for a, b in zip(pruned_rollout_features[i], demo)):
                temp_prob += rollout_marginals[i]
        demo_vs_PSD.append(temp_prob)

    demo_vs_demo = []
    for demo_1 in demo_test_features:
        count = 0
        for demo_2 in demo_test_features:
            if all(a <= b for a, b in zip(demo_2, demo_1)):
                count += 1
        demo_vs_demo.append(count/len(demo_test_features))
        
    demo_vs_broil = []
    for demo in demo_test_features:
        count = 0
        if all(a < b for a, b in zip(regret_features, demo)):     
            demo_vs_broil.append(1)
        else:
            demo_vs_broil.append(0)
     
    return sdi_percentage, maxent_percentage, lpal_percentage, regret_percentage, test_subdom_sum, demo_vs_maxent, demo_vs_lpal, demo_vs_PSD, demo_vs_demo, demo_vs_broil

def  main():
    num_different_dimensions = 1
    total_sdi_percentage_list = []
    total_maxent_percentage_list = []
    total_lpal_percentage_list = []
    total_regret_percentage_list = []
    total_test_subdom_sum_list = []
    total_demo_vs_maxent_list = []
    total_demo_vs_lpal_list = []
    total_demo_vs_PSD_list = []
    total_demo_vs_demo_list = []
    total_demo_vs_broil_list = []
    mdp_env = mdp_worlds.lava_ambiguous_corridor()
    random_weights = set_random_weights(mdp_env)
    c_values = np.linspace(-11, 0, 100)
    
    for dim in range(2, num_different_dimensions + 2):
        for idx_train_test in range(100):
            init_seed = 13
            np.random.seed(init_seed)
            random.seed(init_seed)
            state_features = mdp_env.state_features
            with open(f'./trajectories/broil_2d_different_seeds/split_{idx_train_test}/demonstration_test_{idx_train_test}.json', 'r') as f:
                test_demonstrations = json.load(f)

            with open(f'./trajectories/candidate_set_filtered.json', 'r') as f:
                candidate_trajectories = json.load(f)

            with open(f'./trajectories/broil_2d_different_seeds/split_{idx_train_test}/demonstration_train_{idx_train_test}.json', 'r') as f:
                demonstration_train_trajectories = json.load(f)
            
            traj_demonstrations = [
                [tuple(s_a) for s_a in traj]  
                for traj in demonstration_train_trajectories
            ]

            demo_train_features = [
                count_features(demo, state_features) for demo in demonstration_train_trajectories
            ]

            demo_test_features = [
                count_features(demo, state_features) for demo in test_demonstrations
            ]

            rollout_features = [
                count_features(candidate, state_features) for candidate in candidate_trajectories
            ]
            pruned_rollout_features = prune_rollouts(rollout_features)
            sdi_percentage_list = []
            maxent_percentage_list = []
            lpal_percentage_list = []
            regret_percentage_list = []
            test_subdom_sum_list = []
            demo_vs_maxent_list = []
            demo_vs_lpal_list = []
            demo_vs_PSD_list = []
            demo_vs_demo_list = []
            demo_vs_broil_list = []
            num_versions = 1
            birl_input_demo_sets = create_random_subsets(traj_demonstrations, num_versions=num_versions)
            sdi_input_demo_sets = create_random_subsets(demo_train_features, num_versions=num_versions)
            for i in range(len(birl_input_demo_sets)):
                if dim==10:
                    import ipdb; ipdb.set_trace()
                    print(f"sdi_input_demo_sets[i]: {sdi_input_demo_sets[i]}")
                sdi_percentage, maxent_percentage, lpal_percentage, regret_percentage, test_subdom_sum, demo_vs_maxent, demo_vs_lpal, demo_vs_PSD, demo_vs_demo, demo_vs_broil = \
                    compute_and_print_percentages_all_algorithms(
                        mdp_env=mdp_env, demo_train_features=sdi_input_demo_sets[i],
                        demo_test_features=demo_test_features,
                        pruned_rollout_features=pruned_rollout_features,
                        traj_demonstrations=birl_input_demo_sets[i],
                        random_weights=random_weights,
                        c_values=c_values,
                        state_features=state_features
                    )
                sdi_percentage_list.append(sdi_percentage)
                maxent_percentage_list.append(maxent_percentage)
                lpal_percentage_list.append(lpal_percentage)
                regret_percentage_list.append(regret_percentage)
                test_subdom_sum_list.append(test_subdom_sum)
                demo_vs_maxent_list.append(demo_vs_maxent)
                demo_vs_lpal_list.append(demo_vs_lpal)
                demo_vs_PSD_list.append(demo_vs_PSD)
                demo_vs_demo_list.append(demo_vs_demo)
                demo_vs_broil_list.append(demo_vs_broil)
            print("SDI: ", sdi_percentage_list)
            total_sdi_percentage_list.append(sdi_percentage_list)
            total_maxent_percentage_list.append(maxent_percentage_list)
            total_lpal_percentage_list.append(lpal_percentage_list)
            total_regret_percentage_list.append(regret_percentage_list)
            total_test_subdom_sum_list.append(test_subdom_sum_list)
            total_demo_vs_maxent_list .append(demo_vs_maxent_list)
            total_demo_vs_lpal_list.append(demo_vs_lpal_list)
            total_demo_vs_PSD_list.append(demo_vs_PSD_list)
            total_demo_vs_demo_list.append(demo_vs_demo_list)
            total_demo_vs_broil_list.append(demo_vs_broil_list)
            
        results = {
            "SDI": total_sdi_percentage_list,
            "subdominance_test": total_test_subdom_sum_list,
            "MaxEnt": total_maxent_percentage_list,
            "LPAL": total_lpal_percentage_list,
            "Regret": total_regret_percentage_list,
            "Demo_vs_MaxEnt": total_demo_vs_maxent_list,
            "Demo_vs_LPAL": total_demo_vs_lpal_list,
            "Demo_vs_PSD": total_demo_vs_PSD_list,
            "Demo_vs_Demo": total_demo_vs_demo_list,
            "Demo_vs_Broil": total_demo_vs_broil_list
        }
        with open('2d_results_2ndone_final_paper.json', 'w') as f:
                json.dump(results, f, indent=4)   
main()






