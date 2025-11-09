#!/usr/bin/env python3
# dual_gp_latency_sim.py —— 双 GP 固定延迟仿真（支持滞后输入+加载已训模型）

import argparse, glob, os, pickle
import numpy as np
import pandas as pd
from time import perf_counter
from skygp import SkyGP_rBCM  # 你的类

# -----------------------
# 数据加载与构造（no filter）
# -----------------------
NUM_JOINTS = 7
REQUIRED_PREFIXES = [
    "joint_pos_", "tau_", "tau_measured_", "gravity_",
    "dq_des_joint_", "ddq_des_joint_"
]

def load_csvs(pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No CSV matched pattern: {pattern}")
    dfs = [pd.read_csv(p) for p in paths]
    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna().reset_index(drop=True)
    return df

def infer_dt(df: pd.DataFrame, default_dt=0.001) -> float:
    if "Time(s)" not in df.columns:
        return default_dt
    t = df["Time(s)"].values.astype(float)
    if t.size < 2:
        return default_dt
    dt = np.median(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        return default_dt
    return float(dt)

def assert_required_columns(df: pd.DataFrame):
    missing = []
    for pref in REQUIRED_PREFIXES:
        for j in range(1, NUM_JOINTS+1):
            col = f"{pref}{j}"
            if col not in df.columns:
                missing.append(col)
    if missing:
        raise KeyError(f"Missing required columns: {missing[:8]}{'...' if len(missing)>8 else ''}")

def build_xy_no_filter(df: pd.DataFrame, use_vel: bool):
    """X_j: [q, dq_des, ddq_des] 或 [q, ddq_des]; Y_j: tau_measured - gravity - tau"""
    assert_required_columns(df)
    X_list, Y_list = [], []
    for j in range(1, NUM_JOINTS+1):
        q        = df[f"joint_pos_{j}"].values.astype(np.float64)
        dq_des   = df[f"dq_des_joint_{j}"].values.astype(np.float64)
        ddq_des  = df[f"ddq_des_joint_{j}"].values.astype(np.float64)
        tau_cmd  = df[f"tau_{j}"].values.astype(np.float64)
        tau_meas = df[f"tau_measured_{j}"].values.astype(np.float64)
        g        = df[f"gravity_{j}"].values.astype(np.float64)
        y = tau_meas - g - tau_cmd
        X = np.stack([q, dq_des, ddq_des], axis=1) if use_vel else np.stack([q, ddq_des], axis=1)
        X_list.append(X.astype(np.float32))
        Y_list.append(y.astype(np.float32).reshape(-1, 1))
    return X_list, Y_list

# -----------------------
# 标准化工具
# -----------------------
def standardize_apply(X, stats):
    if stats is None:
        return X
    Xm, Xs, Ym, Ys = stats
    Xn = (X - Xm) / np.where(Xs < 1e-9, 1.0, Xs)
    return Xn.astype(np.float32)

def inv_standardize_y(y, stats):
    if stats is None:
        return y
    Xm, Xs, Ym, Ys = stats
    return y * Ys + Ym

def align_features_for_model(x, stats):
    """
    将输入 x 对齐到模型训练时的特征维度/顺序：
    - 模型维度=3 且 x 是 2 维 -> 自动把 dq_des 补 0： [q, 0.0, ddq_des]
    - 模型维度=2 且 x 是 3 维 -> 取 [q, ddq_des]（丢弃 dq_des）
    - 其它不匹配 -> 抛错
    """
    x = np.asarray(x).reshape(-1)
    if stats is None:
        return x.astype(np.float32)
    Xm, Xs, Ym, Ys = stats
    d_model = int(np.asarray(Xm).shape[0])

    if x.shape[0] == d_model:
        return x.astype(np.float32)

    if d_model == 2 and x.shape[0] == 3:
        # 训练用 [q, ddq]，而现在给的是 [q, dq, ddq] -> 取 [q, ddq]
        return np.asarray([x[0], x[2]], dtype=np.float32)

    if d_model == 3 and x.shape[0] == 2:
        # 训练用 [q, dq, ddq]，而现在给的是 [q, ddq] -> 补 dq=0
        return np.asarray([x[0], 0.0, x[1]], dtype=np.float32)

    raise ValueError(f"Feature mismatch: x has dim {x.shape[0]} but model expects {d_model}.")


def standardize_apply(x, stats):
    """
    先用 align_features_for_model 对齐到模型维度，再做标准化。
    """
    x = align_features_for_model(x, stats)
    if stats is None:
        return x.astype(np.float32)
    Xm, Xs, Ym, Ys = stats
    Xs_safe = np.where(np.asarray(Xs) < 1e-9, 1.0, np.asarray(Xs))
    Xn = (x - np.asarray(Xm)) / Xs_safe
    return Xn.astype(np.float32)


# -----------------------
# 零阶保持传播器
# -----------------------
def propagate_zohey(x, dt_s):
    return np.asarray(x).reshape(-1)

# -----------------------
# 主仿真函数
# -----------------------
def run_sim(
    df: pd.DataFrame,
    use_vel: bool,
    train_ratio: float,
    delay_local_ms: float,
    delay_cloud_ms: float,
    cloud_compute_ms: float,
    small_cap: int,
    big_cap: int,
    nearest_k_small: int,
    nearest_k_big: int,
    optimize_hparams: bool,
    load_models: bool,
    small_dir: str,
    big_dir: str,
    delay_mode: str,
):
    X_list, Y_list = build_xy_no_filter(df, use_vel=use_vel)
    dt = infer_dt(df, default_dt=0.001)
    print(f"Detected dt ≈ {dt*1000:.3f} ms  (fs ≈ {1.0/dt:.1f} Hz)")

    results, all_npz = [], {}

    for j in range(NUM_JOINTS):
        X, Y = X_list[j], Y_list[j]
        N = X.shape[0]
        Ntr = max(100, int(N * train_ratio))
        X_tr, Y_tr = X[:Ntr], Y[:Ntr]
        X_te, Y_te = X[Ntr:], Y[Ntr:]
        if X_te.shape[0] == 0:
            print(f"[joint {j+1}] not enough samples for test, skip.")
            continue

        D = X.shape[1]
        small = big = None
        stats_small = stats_big = None

        # -------- 1. 尝试加载已训练模型 --------
        if load_models:
            p_small = os.path.join(small_dir, f"joint{j+1}.pkl")
            p_big   = os.path.join(big_dir,   f"joint{j+1}.pkl")
            if os.path.isfile(p_small) and os.path.isfile(p_big):
                with open(p_small, "rb") as f: obj_s = pickle.load(f)
                with open(p_big,   "rb") as f: obj_b = pickle.load(f)
                small, big = obj_s["model"], obj_b["model"]
                stats_small, stats_big = obj_s.get("stats", None), obj_b.get("stats", None)
                print(f"[joint {j+1}] loaded models from disk.")
            else:
                print(f"[joint {j+1}] model files not found, fallback to training in-script.")

        # -------- 2. 若未加载，则现场训练 --------
        if small is None or big is None:
            small = SkyGP_rBCM(
                x_dim=D, y_dim=1, max_data_per_expert=small_cap,
                nearest_k=nearest_k_small, max_experts=4, timescale=0.0
            )
            big = SkyGP_rBCM(
                x_dim=D, y_dim=1, max_data_per_expert=big_cap,
                nearest_k=nearest_k_big, max_experts=16, timescale=0.0
            )
            print(f"[joint {j+1}] pretrain small …")
            small.offline_pretrain(X_tr, Y_tr, optimize_hparams=optimize_hparams,
                                   hparam_max_points=min(4000, len(X_tr)),
                                   hparam_restarts=2, show_progress=False, verbose_hparam=False)
            print(f"[joint {j+1}] pretrain big …")
            big.offline_pretrain(X_tr, Y_tr, optimize_hparams=optimize_hparams,
                                 hparam_max_points=min(8000, len(X_tr)),
                                 hparam_restarts=2, show_progress=False, verbose_hparam=False)

        # -------- 3. 固定延迟设置 --------
        local_compute_s = delay_local_ms / 1000.0
        net_latency_s   = delay_cloud_ms / 1000.0
        cloud_compute_s = cloud_compute_ms / 1000.0
        lag_local = int(round(local_compute_s / dt))
        lag_cloud = int(round((net_latency_s + cloud_compute_s) / dt))

        pred_fused, pred_small, pred_big, var_fused = [], [], [], []
        y_true = Y_te[:, 0]

        # -------- 4. 预测循环 --------
        t0 = perf_counter()
        for i in range(X_te.shape[0]):
            if delay_mode == "stale":
                # --- 滞后输入模式 ---
                i_loc = max(0, i - lag_local)
                i_cld = max(0, i - lag_cloud)
                x_loc = standardize_apply(X_te[i_loc], stats_small)
                x_cld = standardize_apply(X_te[i_cld], stats_big)

                mu_s, var_s = small.predict(x_loc)
                mu_b, var_b = big.predict(x_cld)

                var_s = np.maximum(np.asarray(var_s).reshape(-1), 1e-12)
                var_b = np.maximum(np.asarray(var_b).reshape(-1), 1e-12)
                fresh_loc = np.exp(-local_compute_s / 0.05)
                fresh_cld = np.exp(-(net_latency_s + cloud_compute_s) / 0.6)
                w_s = fresh_loc / var_s
                w_b = fresh_cld / var_b
                denom = np.maximum(w_s + w_b, 1e-12)
                mu_f = (w_s * mu_s + w_b * mu_b) / denom
                var_f = 1.0 / denom

                mu_s = inv_standardize_y(mu_s, stats_small)
                mu_b = inv_standardize_y(mu_b, stats_big)
                mu_f = inv_standardize_y(mu_f, stats_small)
            else:
                # --- 前推模式（旧实现） ---
                x_now = X_te[i]
                mu_f, var_f = small.predict(x_now)
                mu_s, _ = small.predict(x_now)
                mu_b, _ = big.predict(x_now)

            pred_fused.append(mu_f[0])
            pred_small.append(mu_s[0])
            pred_big.append(mu_b[0])
            var_fused.append(var_f[0])
        t1 = perf_counter()

        # -------- 5. 误差统计 --------
        rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
        r_small = rmse(pred_small, y_true)
        r_big   = rmse(pred_big,   y_true)
        r_fused = rmse(pred_fused, y_true)
        us_per_step = (t1 - t0) / max(1, X_te.shape[0]) * 1e6
        print(f"[joint {j+1}] RMSE small={r_small:.4f}, big={r_big:.4f}, fused={r_fused:.4f} | ~{us_per_step:.1f} µs/step")

        results.append({
            "joint": j+1,
            "rmse_small": r_small,
            "rmse_big": r_big,
            "rmse_fused": r_fused,
            "us_per_step": us_per_step
        })

        all_npz[f"pred_small_j{j+1}"] = np.asarray(pred_small)
        all_npz[f"pred_big_j{j+1}"]   = np.asarray(pred_big)
        all_npz[f"pred_fused_j{j+1}"] = np.asarray(pred_fused)
        all_npz[f"var_fused_j{j+1}"]  = np.asarray(var_fused)
        all_npz[f"y_true_j{j+1}"]     = y_true

    return results, all_npz, dt

# -----------------------
# CLI
# -----------------------
def main():
    ap = argparse.ArgumentParser(description="Dual-GP latency-aware simulation on 1 kHz logs (滞后输入+加载模型版)")
    ap.add_argument("--pattern", default="*.csv", help="CSV 文件匹配模式")
    ap.add_argument("--train_ratio", type=float, default=0.6, help="训练集比例")
    ap.add_argument("--use_vel", action="store_true", help="使用 [q, dq_des, ddq_des] 特征")
    ap.add_argument("--delay_local_ms", type=float, default=1.0, help="本地计算延迟 (ms)")
    ap.add_argument("--delay_cloud_ms", type=float, default=80.0, help="网络延迟 (ms)")
    ap.add_argument("--cloud_compute_ms", type=float, default=0.0, help="云端计算延迟 (ms)")
    ap.add_argument("--small_cap", type=int, default=64)
    ap.add_argument("--big_cap", type=int, default=512)
    ap.add_argument("--k_small", type=int, default=1)
    ap.add_argument("--k_big", type=int, default=4)
    ap.add_argument("--no_hparam_opt", action="store_true")
    ap.add_argument("--out", default="dual_gp_latency_results.npz")
    ap.add_argument("--load_models", action="store_true", help="从磁盘加载已训练GP")
    ap.add_argument("--small_dir", default="gp_models_small")
    ap.add_argument("--big_dir", default="gp_models_big")
    ap.add_argument("--delay_mode", choices=["stale", "forward"], default="stale", help="延迟模式: stale=滞后, forward=前推")
    args = ap.parse_args()

    df = load_csvs(args.pattern)
    results, all_npz, dt = run_sim(
        df=df,
        use_vel=args.use_vel,
        train_ratio=args.train_ratio,
        delay_local_ms=args.delay_local_ms,
        delay_cloud_ms=args.delay_cloud_ms,
        cloud_compute_ms=args.cloud_compute_ms,
        small_cap=args.small_cap,
        big_cap=args.big_cap,
        nearest_k_small=args.k_small,
        nearest_k_big=args.k_big,
        optimize_hparams=(not args.no_hparam_opt),
        load_models=args.load_models,
        small_dir=args.small_dir,
        big_dir=args.big_dir,
        delay_mode=args.delay_mode,
    )

    print("\n=== Summary (per joint) ===")
    for r in results:
        print(f"J{r['joint']}: RMSE small={r['rmse_small']:.4f}, big={r['rmse_big']:.4f}, fused={r['rmse_fused']:.4f}, ~{r['us_per_step']:.1f} µs/step")

    np.savez(
        args.out,
        dt=dt,
        meta=np.array({
            "use_vel": args.use_vel,
            "delay_local_ms": args.delay_local_ms,
            "delay_cloud_ms": args.delay_cloud_ms,
            "cloud_compute_ms": args.cloud_compute_ms,
            "train_ratio": args.train_ratio,
            "delay_mode": args.delay_mode
        }, dtype=object),
        **{f"res_joint{r['joint']}": np.array([r['rmse_small'], r['rmse_big'], r['rmse_fused'], r['us_per_step']], dtype=np.float64) for r in results},
        **all_npz
    )
    print(f"\n✅ Saved results to {args.out}")

if __name__ == "__main__":
    main()
