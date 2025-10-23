import os
import pickle
import numpy as np
import argparse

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

def sample_theta(n_samples=1000, negative=True, K=3):
    samples = np.random.choice(np.linspace(0, 2*n_samples, (K-1)*n_samples, dtype=int),
                               size=[n_samples, K-1],
                               replace=False)
    samples = np.sort(samples, axis=1)
    samples = np.hstack((samples, (2*n_samples - samples[:,-1]).reshape(n_samples,1)))
    for i in range(-2, -K, -1):
        samples[:,i] = samples[:,i] - samples[:,i-1]
    if negative:
        return (-samples.astype(float)/(2*n_samples))
    else:
        return (samples.astype(float)/(2*n_samples))

def psd_measure(test_feats, train_feats, negative=True, N_theta=1000, N_c_values=1000):
    K = len(test_feats[0])
    test_feats = np.array(test_feats) 
    train_feats = np.array(train_feats)
    max_test_feats = np.max(test_feats, axis=0)
    max_train_feats = np.max(train_feats, axis=0)
    max_feats = np.maximum(max_test_feats, max_train_feats)
    test_feats = test_feats / max_feats
    train_feats = train_feats / max_feats
    theta = sample_theta(n_samples=N_theta, negative=negative, K=K)
    satisfy_count = 0
    c_min = -2
    c_max = 0
    c_values = np.linspace(c_min, c_max, N_c_values)
    for th in theta:
        train_rewards = np.dot(train_feats, th)
        test_rewards = np.dot(test_feats, th)
        condition_satisfied_for_all_c = True
        for c in c_values:
            p_train = np.mean(train_rewards > c)
            p_test = np.mean(test_rewards > c)
            if p_test < p_train:
                condition_satisfied_for_all_c = False
                break   
        if condition_satisfied_for_all_c:
            satisfy_count += 1
    return (satisfy_count / N_theta) * 100

def main(train_demos_path, test_demos_path, num_trials=5):
    train_demonstrations = load_demonstrations(train_demos_path)
    test_demonstrations = load_demonstrations(test_demos_path)
    train_features = np.array([d["features"] for d in train_demonstrations])
    test_features = np.array([d["features"] for d in test_demonstrations])
    psd_results = []
    for trial in range(num_trials):
        psd_result = psd_measure(test_features, train_features)
        psd_results.append(psd_result)
        print(f"Trial {trial + 1} PSD measure: {psd_result:.2f}%")
    mean_psd = np.mean(psd_results)
    std_psd = np.std(psd_results)
    print(f"\nTest vs Train Demo Statistics:")
    print(f"Mean PSD: {mean_psd:.2f}% (±{std_psd:.2f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_demos_path", type=str, required=True, 
                       help="Path to training demonstration files")
    parser.add_argument("--test_demos_path", type=str, required=True,
                       help="Path to test demonstration files")
    parser.add_argument("--num_trials", type=int, default=5,
                       help="Number of times to repeat the measurement")
    args = parser.parse_args()
    main(args.train_demos_path, args.test_demos_path, args.num_trials)