"""
(group7) Shared helpers for jobs.py and plot_compare.py.

A finished run is recognised by its *parameters* (read from the args saved inside every .p file),
not by its file name. So results made earlier with other names (e.g. run-fig3-local.ps1's
"dpbrem_ipm_K20_sigma006_T1000_seed1.p") are reused instead of being run again.
"""
import glob, os, pickle

SIGMA = {1: 0.15, 3: 0.06, 8: 0.029}          # MNIST, delta=1e-6, T=1000, p=0.05 (privacy_calc.py)
METHODS = {  # privacy-type, client-clip-type, beta   (C is set per run)
    "dpbrem":   ("cdp", "center_clip", 0.9),
    "dplfh":    ("ldp", "center_clip", 0.9),
    "dpfedsgd": ("cdp", "direct_clip", 0.0),
}
FIXED = dict(dataset="mnist", n=100, q=1.0, p=0.05, lr=0.1, lrdecay=0.1, agg="average", seed=1)


def make_key(method, attack, K, sigma, R, C, T):
    priv, clip, beta = METHODS[method]
    K = 0 if attack == "no_attack" else int(K)
    return (FIXED["dataset"], FIXED["agg"], priv, clip, round(float(beta), 4), attack, K,
            round(float(sigma), 4), round(float(R), 4), round(float(C), 4), int(T), FIXED["seed"],
            FIXED["n"], round(FIXED["q"], 4), round(FIXED["p"], 4), round(FIXED["lr"], 4), round(FIXED["lrdecay"], 4))


def key_of_args(a):
    K = 0 if a.attack_type == "no_attack" else int(a.num_bad_clients)
    return (a.name_dataset, a.aggregate_method, a.privacy_type, a.client_clip_type, round(float(a.client_momentum), 4),
            a.attack_type, K, round(float(a.noise_multiplier), 4), round(float(a.max_record_grad_norm), 4),
            round(float(a.max_client_clip_norm), 4), int(a.num_iters), getattr(a, "seed", None),
            int(a.num_clients), round(float(a.client_selected_rate), 4), round(float(a.record_sampled_rate), 4),
            round(float(a.learn_rate), 4), round(float(a.lr_decay_final_ratio), 4))


def index_results(root):
    """{key: path} for every readable .p file under root (searched recursively)."""
    idx = {}
    for path in sorted(glob.glob(os.path.join(root, "**", "*.p"), recursive=True)):
        try:
            a, _ = pickle.load(open(path, "rb"))
            idx.setdefault(key_of_args(a), path)
        except Exception:
            pass   # half-written or foreign file: ignore
    return idx


def cli_args(method, attack, K, sigma, R, C, T, path):
    priv, clip, beta = METHODS[method]
    args = ["-D", FIXED["dataset"], "-n", str(FIXED["n"]), "-q", str(FIXED["q"]), "-p", str(FIXED["p"]),
            "-lr", str(FIXED["lr"]), "-lrdecay", str(FIXED["lrdecay"]), "--aggregate-method", FIXED["agg"],
            "--privacy-type", priv, "--client-clip-type", clip, "-beta", f"{beta:g}", "-C", f"{C:g}",
            "-sigma", f"{sigma:g}", "-R", f"{R:g}", "-T", str(T), "--seed", str(FIXED["seed"]), "--show-iter-acc",
            "--attack-type", attack, "-K", str(0 if attack == "no_attack" else K), "--filename", path]
    return args
