"""
(group7) Numerical checks that the code matches Algorithm 1 of the paper (MNIST setting).

    python sanity_check.py            # about 1 minute, prints PASS/FAIL for each check

Checks
  [1] data loading   : 100 clients x 600 records, non-IID labels, Poisson batch size ~ p*|D_i| = 30, 10k test set
  [2] Eq.(10)        : get_clipped_gradient() == (1/|D_it|) * sum_x Clip_R(per-record grad), computed one record at a time
  [3] Eq.(11)        : client momentum m_t = (1-beta) g_t + beta m_{t-1}   (same expression as train.py)
  [4] Eq.(12)-(13)   : server_aggregate_average() == centered clipping (norm <= C) + mean, then theta -= lr * m
  [5] Eq.(12) noise  : the noise added to the aggregated momentum has std = R*sigma/|I_t|
  [6] evaluation     : test_model() accuracy == manual argmax accuracy on the 10k test images
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn

from args import check_args
from data import MnistCNN, load_data_mnist, prepare_model
from train import server_aggregate_average, test_model
from utils import get_clipped_gradient, get_list_norm, zeros_list_like

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def make_args(**kw):
    a = argparse.Namespace(
        name_dataset="mnist", filename=None, num_clients=100, num_iters=1000, num_runs=1,
        client_selected_rate=1.0, learn_rate=0.1, lr_decay_final_ratio=0.1, aggregate_method="average",
        privacy_type="cdp", record_sampled_rate=0.05, noise_multiplier=0.06, max_record_grad_norm=10.0,
        attack_type="no_attack", num_bad_clients=0, client_clip_type="center_clip", max_client_clip_norm=1.0,
        client_momentum=0.9, show_iter_acc=False, use_inefficient_clip=False, seed=1, data_root=None,
    )
    for k, v in kw.items():
        setattr(a, k, v)
    check_args(a, print_args=False)
    return a


def main():
    from args import get_args
    data_root = get_args().data_root
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = make_args(data_root=data_root)

    # [1] data loading -------------------------------------------------------------------------
    train_loaders, test_loader, _ = load_data_mnist(args)
    sizes = [len(dl.dataset) for dl in train_loaders]
    targets = train_loaders[0].dataset.dataset.targets
    n_cls = [len(torch.unique(targets[dl.dataset.indices])) for dl in train_loaders]
    bs = [len(next(iter(train_loaders[0]))[1]) for _ in range(300)]
    x, _ = next(iter(train_loaders[1]))
    ok = (len(train_loaders) == 100 and set(sizes) == {600} and len(test_loader.dataset) == 10000
          and abs(np.mean(bs) - 30) < 1.5 and x.shape[1:] == (1, 28, 28))
    report("[1] data loading", ok,
           f"clients={len(train_loaders)}, |D_i|={set(sizes)}, classes/client mean={np.mean(n_cls):.2f} "
           f"(min {min(n_cls)}, max {max(n_cls)}), Poisson batch mean={np.mean(bs):.1f} (expect 30), "
           f"test={len(test_loader.dataset)}, normalized pixel mean/std={x.mean():.2f}/{x.std():.2f}")

    # [2] Eq.(10): record-level clipping -------------------------------------------------------
    model = prepare_model(args, device)
    plain = MnistCNN().to(device)
    plain.load_state_dict(model._module.state_dict())
    data, target = next(iter(train_loaders[3]))
    data, target = data.to(device), target.to(device)
    for R in [10.0, 0.5]:  # R=0.5 makes clipping active on (almost) every record
        g_code = get_clipped_gradient(model, data, target, args, device, R)
        ref = [torch.zeros_like(p) for p in plain.parameters()]
        n_clipped = 0
        for k in range(len(target)):
            plain.zero_grad()
            nn.CrossEntropyLoss()(plain(data[k:k + 1]), target[k:k + 1]).backward()
            gk = [p.grad.detach().clone() for p in plain.parameters()]
            nk = get_list_norm(gk)
            factor = min(1.0, R / (nk + 1e-6))
            n_clipped += factor < 1.0
            for r_, g_ in zip(ref, gk):
                r_.add_(g_ * factor / len(target))
        err = max((a - b).abs().max().item() for a, b in zip(g_code, ref))
        report(f"[2] Eq.(10) per-record clipping R={R}", err < 1e-5,
               f"batch={len(target)}, records clipped={n_clipped}, max|code-ref|={err:.2e}")

    # [3] Eq.(11): client momentum --------------------------------------------------------------
    beta = args.client_momentum
    m_prev = [torch.randn_like(p) for p in g_code]
    m_code = [p.clone() for p in m_prev]
    for grad_param, momen_param in zip(g_code, m_code):  # exact statement from train.py
        momen_param.copy_((1 - beta) * grad_param + beta * momen_param)
    err = max(((1 - beta) * g + beta * m - mc).abs().max().item() for g, m, mc in zip(g_code, m_prev, m_code))
    report("[3] Eq.(11) client momentum", err < 1e-6,
           f"beta={beta}; note: momentum starts at 0, so m_1=(1-beta)g_1 in code vs m_1=g_1 in the paper")

    # [4] Eq.(12)-(13) without noise: centered clipping + averaging + model update --------------
    a0 = make_args(data_root=data_root, noise_multiplier=0.0)
    gm = prepare_model(a0, device)
    theta0 = [p.detach().clone() for p in gm.parameters()]
    glob = [torch.randn_like(p) * 0.001 for p in gm.parameters()]  # norm ~0.16
    glob0 = [p.clone() for p in glob]
    clients = [[torch.randn_like(p) * s for p in gm.parameters()] for s in np.geomspace(1e-4, 0.05, 20)]  # diff norms ~0.16..8, so some are clipped and some are not
    selected = np.arange(20)
    C, lr = 1.0, 0.1
    server_aggregate_average(gm, glob, clients, selected, lr, 10.0, C, a0, device)
    ref = [torch.zeros_like(p) for p in glob0]
    norms = []
    for c in clients:
        diff = [ci - gi for ci, gi in zip(c, glob0)]
        nd = get_list_norm(diff)
        f = min(1.0, C / nd)
        norms.append(min(nd, C))
        for r_, d in zip(ref, diff):
            r_.add_(d * f / len(selected))
    ref_m = [g + r_ for g, r_ in zip(glob0, ref)]
    err_m = max((a - b).abs().max().item() for a, b in zip(glob, ref_m))
    err_t = max((p - (t0 - lr * m)).abs().max().item() for p, t0, m in zip(gm.parameters(), theta0, ref_m))
    n_clip = sum(get_list_norm([ci - gi for ci, gi in zip(c, glob0)]) > C for c in clients)
    report("[4] Eq.(12)+(13) centered clipping/mean/update", err_m < 1e-5 and err_t < 1e-6,
           f"{n_clip}/20 clients clipped to C={C}, max clipped norm={max(norms):.3f}, "
           f"max|m-ref|={err_m:.1e}, max|theta-ref|={err_t:.1e}")

    # [5] Eq.(12) noise: std of aggregated noise = R*sigma/|I_t| ---------------------------------
    a1 = make_args(data_root=data_root, noise_multiplier=0.06)
    R = 10.0
    gm = prepare_model(a1, device)
    zero_clients = [zeros_list_like(gm, device) for _ in range(100)]
    samples = []
    for _ in range(20):
        glob = zeros_list_like(gm, device)  # all client momenta equal glob -> update is pure noise
        server_aggregate_average(gm, glob, zero_clients, np.arange(100), 0.0, R, 1.0, a1, device)
        samples.append(torch.cat([p.flatten() for p in glob]))
    emp = torch.stack(samples).std().item()
    expect = R * 0.06 / 100
    report("[5] Eq.(12) Gaussian noise std", abs(emp / expect - 1) < 0.02,
           f"empirical={emp:.6f}, expected R*sigma/|I_t|={expect:.6f} (R={R}, sigma=0.06, |I_t|=100)")

    # [6] evaluation -------------------------------------------------------------------------------
    gm.eval()
    loss, acc = test_model(gm, test_loader, device)
    correct = 0
    with torch.no_grad():
        for d, t in test_loader:
            correct += (gm(d.to(device)).argmax(1).cpu() == t).sum().item()
    report("[6] test_model accuracy", abs(acc - correct / 10000) < 1e-9,
           f"test_model={acc:.4f}, manual={correct / 10000:.4f} on {len(test_loader.dataset)} test images")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
