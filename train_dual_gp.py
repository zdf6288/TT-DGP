# train_dual_gp.py —— 为“本地小GP + 云端大GP”分别训练超参并离线建模保存
import os
import pickle
import numpy as np
import argparse

from skygp import SkyGP_rBCM      # 你的类
from hyperparam_training import fit_hparams_gpytorch  # 你已有的方法
# ---------------- Utils ----------------
def standardize(X, Y):
    Xm, Xs = X.mean(0), X.std(0); Xs[Xs < 1e-9] = 1.0
    Ym, Ys = Y.mean(0), Y.std(0); Ys[Ys < 1e-9] = 1.0
    Xn = (X - Xm) / Xs
    Yn = (Y - Ym) / Ys
    return Xn.astype(np.float32), Yn.astype(np.float32), (Xm, Xs, Ym, Ys)

def fit_global_hparams(Xn, Yn, max_pts_hparam=2000, iters=600, lr=0.03, print_every=100):
    """标准化空间上拟合超参（子采样加速）。返回 (sf, sn, ls)"""
    N = len(Xn)
    if N > max_pts_hparam:
        idx = np.random.choice(N, max_pts_hparam, replace=False)
        Xh, Yh = Xn[idx], Yn[idx, 0]
    else:
        Xh, Yh = Xn, Yn[:, 0]
    outputscale, noise, lengthscale = fit_hparams_gpytorch(
        Xh.astype(np.float32), Yh.astype(np.float32),
        max_points=min(max_pts_hparam, len(Xh)),
        iters=iters, lr=lr, use_cuda_if_available=True, print_every=print_every
    )
    return outputscale, noise, lengthscale

def build_rBCM(x_dim, hps, max_data_per_expert, nearest_k, max_experts, replacement=False, timescale=0.0):
    return SkyGP_rBCM(
        x_dim=x_dim, y_dim=1,
        max_data_per_expert=max_data_per_expert,
        nearest_k=nearest_k, max_experts=max_experts,
        replacement=replacement,
        pretrained_params=hps,
        timescale=timescale,
    )

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser(description="Train two rBCM GP models (small/local & big/cloud) per joint")
    ap.add_argument("--data", default="gp_train_data_per_joint_no_filter.npz", help="npz 路径（含 X1..X7, Y1..Y7）")
    ap.add_argument("--share_hparams", action="store_true", help="大小模型共享同一套超参（默认分别拟合）")
    # 小GP配置（实时）
    ap.add_argument("--small_cap", type=int, default=50)
    ap.add_argument("--small_k", type=int, default=4)
    ap.add_argument("--small_max_experts", type=int, default=32)
    ap.add_argument("--small_timescale", type=float, default=0.03)
    ap.add_argument("--small_hparam_pts", type=int, default=2000)
    ap.add_argument("--small_hparam_iters", type=int, default=600)
    # 大GP配置（云端）
    ap.add_argument("--big_cap", type=int, default=50)
    ap.add_argument("--big_k", type=int, default=4)
    ap.add_argument("--big_max_experts", type=int, default=128)
    ap.add_argument("--big_timescale", type=float, default=0.03)
    ap.add_argument("--big_hparam_pts", type=int, default=2000)
    ap.add_argument("--big_hparam_iters", type=int, default=800)
    # 其它
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--print_every", type=int, default=100)
    ap.add_argument("--joints", type=str, default="1,2,3,4,5,6,7", help="要训练的关节列表，如 1,2,3")
    ap.add_argument("--skip_offline_build", action="store_true", help="只保存空模型（不灌数据构建专家）")
    args = ap.parse_args()

    if not os.path.isfile(args.data):
        raise FileNotFoundError(f"Dataset not found: {args.data}")
    data = np.load(args.data, allow_pickle=True)

    os.makedirs("gp_models_small", exist_ok=True)
    os.makedirs("gp_models_big", exist_ok=True)

    joints = [int(s) for s in args.joints.split(",") if s.strip()]
    for j in joints:
        X = data[f"X{j}"]  # (N, D)
        Y = data[f"Y{j}"]  # (N, 1)
        print(f"\n==== Joint {j} ====")
        print(f"Samples: {X.shape[0]} | x_dim: {X.shape[1]}")

        # 1) 标准化
        Xn, Yn, stats = standardize(X, Y)

        # 2) 拟合超参
        if args.share_hparams:
            hps = fit_global_hparams(
                Xn, Yn, max_pts_hparam=max(args.small_hparam_pts, args.big_hparam_pts),
                iters=max(args.small_hparam_iters, args.big_hparam_iters),
                lr=args.lr, print_every=args.print_every
            )
            sf, sn, ls = hps
            print(f"[joint {j}] shared hparams: sf^2={float(sf):.4g}, sn^2={float(sn):.4g}, "
                  f"ls={np.array2string(np.asarray(ls).ravel(), precision=4, separator=',', suppress_small=True)}")
            hps_small = hps_big = hps
        else:
            # 小GP
            hps_small = fit_global_hparams(
                Xn, Yn, max_pts_hparam=args.small_hparam_pts,
                iters=args.small_hparam_iters, lr=args.lr, print_every=args.print_every
            )
            sfs, sns, lss = hps_small
            print(f"[joint {j}] small hparams: sf^2={float(sfs):.4g}, sn^2={float(sns):.4g}, "
                  f"ls={np.array2string(np.asarray(lss).ravel(), precision=4, separator=',', suppress_small=True)}")
            # 大GP
            hps_big = fit_global_hparams(
                Xn, Yn, max_pts_hparam=args.big_hparam_pts,
                iters=args.big_hparam_iters, lr=args.lr, print_every=args.print_every
            )
            sfb, snb, lsb = hps_big
            print(f"[joint {j}]  big  hparams: sf^2={float(sfb):.4g}, sn^2={float(snb):.4g}, "
                  f"ls={np.array2string(np.asarray(lsb).ravel(), precision=4, separator=',', suppress_small=True)}")

        # 3) 构建 rBCM 模型
        small = build_rBCM(
            x_dim=Xn.shape[1], hps=hps_small,
            max_data_per_expert=args.small_cap, nearest_k=args.small_k,
            max_experts=args.small_max_experts, replacement=False,
            timescale=args.small_timescale
        )
        big = build_rBCM(
            x_dim=Xn.shape[1], hps=hps_big,
            max_data_per_expert=args.big_cap, nearest_k=args.big_k,
            max_experts=args.big_max_experts, replacement=False,
            timescale=args.big_timescale
        )

        # # 4) （可选）离线预填充专家（固定超参，不再优化）
        # if not args.skip_offline_build:
        #     print(f"[joint {j}] offline_pretrain small …")
        #     small.offline_pretrain(Xn, Yn, optimize_hparams=False, show_progress=True)
        #     print(f"[joint {j}] offline_pretrain big …")
        #     big.offline_pretrain(Xn, Yn, optimize_hparams=False, show_progress=True)

        # 5) 分别保存
        with open(f"gp_models_small/joint{j}.pkl", "wb") as f:
            pickle.dump({"model": small, "stats": stats, "hps_std": hps_small}, f)
        with open(f"gp_models_big/joint{j}.pkl", "wb") as f:
            pickle.dump({"model": big, "stats": stats, "hps_std": hps_big}, f)
        print(f"✔ saved gp_models_small/joint{j}.pkl  &  gp_models_big/joint{j}.pkl")

if __name__ == "__main__":
    main()
