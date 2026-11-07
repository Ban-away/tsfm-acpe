# -*- coding: utf-8 -*-
"""DS04异常分析：为什么AUC=0.879、漏报率67%远低于其他子集。"""
import numpy as np, h5py, pandas as pd, sys, io, os, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ds_path = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS04.h5"

with h5py.File(ds_path, "r") as f:
    # 基本信息对比
    for sp in ("dev", "test"):
        A = f[f"A_{sp}"][:]
        units = sorted(set(A[:, 0].astype(int).tolist()))
        print(f"\n=== DS04 {sp} split ===")
        print(f"  机组数: {len(units)}")
        print(f"  机组ID: {units}")
    
    # 对比DS04与DS02的数据特点
    print("\n=== DS04 vs DS02 数据特点对比 ===")
    for sp in ("dev", "test"):
        A = f[f"A_{sp}"][:]; X = f[f"X_s_{sp}"][:]; W = f[f"W_{sp}"][:]
        print(f"\n  {sp}:")
        print(f"    X_s shape: {X.shape} (DS02: 同样14传感器)")
        print(f"    W shape: {W.shape} (工况维度)")
        print(f"    A columns: {A.shape[1]} (A[:,0]=unit, A[:,1]=cycle, A[:,2]=?, A[:,3]=hs)")
        
        # 各机组统计
        units = sorted(set(A[:, 0].astype(int).tolist()))
        print(f"\n  各机组详情 ({sp}):")
        for u in units[:5]:  # 只看前5个
            m = A[:, 0] == u
            cyc = A[m, 1].astype(int)
            hs = A[m, 3].astype(float)
            X_u = X[m]
            W_u = W[m]
            
            # hs退化分析
            hs_c = pd.Series(hs).groupby(cyc).mean()
            t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else len(cyc)
            n_cyc = len(hs_c)
            health_ratio = t_s / n_cyc if n_cyc > 0 else 0
            
            # 工况变化
            w_std = W_u.std(0)
            
            print(f"    u{u}: cyc={n_cyc}, t_s={t_s}, health_ratio={health_ratio:.2f}, "
                  f"hs_min={hs.min():.3f}, W_std={w_std}")
    
    # 对比DS02
    print("\n=== DS02对比 (仅dev) ===")
    ds02_path = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
    with h5py.File(ds02_path, "r") as f2:
        A2 = f2["A_dev"][:]; X2 = f2["X_s_dev"][:]; W2 = f2["W_dev"][:]
        units2 = sorted(set(A2[:, 0].astype(int).tolist()))
        print(f"  DS02 dev机组: {units2}")
        for u in units2[:3]:
            m = A2[:, 0] == u
            cyc = A2[m, 1].astype(int); hs = A2[m, 3].astype(float)
            hs_c = pd.Series(hs).groupby(cyc).mean()
            t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else len(cyc)
            print(f"    u{u}: cyc={len(hs_c)}, t_s={t_s}, health_ratio={t_s/len(hs_c):.2f}, hs_min={hs.min():.3f}")

    # DS04测试机组退化详情
    print("\n=== DS04测试机组退化详情 ===")
    A_test = f["A_test"][:]; X_test = f["X_s_test"][:]; W_test = f["W_test"][:]
    test_units = sorted(set(A_test[:, 0].astype(int).tolist()))
    # 我们的测试机组是后20%
    all_sorted = sorted(set(A[:, 0].astype(int).tolist()) | set(A_test[:, 0].astype(int).tolist()))
    n_train = max(2, len(all_sorted) * 4 // 5)
    test_u = all_sorted[n_train:]
    print(f"  测试机组: {test_u}")
    
    for u in test_u:
        # 在dev还是test split
        if u in set(A[:, 0].astype(int).tolist()):
            sp_local = "dev"; A_l = A; X_l = X; W_l = W
        else:
            sp_local = "test"; A_l = A_test; X_l = X_test; W_l = W_test
        m = A_l[:, 0] == u
        cyc = A_l[m, 1].astype(int); hs = A_l[m, 3].astype(float)
        X_u = X_l[m]
        hs_c = pd.Series(hs).groupby(cyc).mean()
        t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else len(cyc)
        n_cyc = len(hs_c)
        
        # 传感器变化分析
        if t_s < n_cyc:
            health_X = X_u[:t_s*len(X_u)//n_cyc] if t_s > 0 else X_u[:10]
            degrade_X = X_u[t_s*len(X_u)//n_cyc:]
            if len(health_X) > 0 and len(degrade_X) > 0:
                sensor_change = np.abs(degrade_X.mean(0) - health_X.mean(0)) / (health_X.std(0) + 1e-6)
                top_sensors = np.argsort(sensor_change)[-5:][::-1]
                print(f"\n  u{u} ({sp_local}): cyc={n_cyc}, t_s={t_s}, health_ratio={t_s/n_cyc:.2f}")
                print(f"    hs轨迹: start={hs_c.values[0]:.3f}, t_s时={hs_c.values[t_s] if t_s<n_cyc else 'N/A':.3f}, end={hs_c.values[-1]:.3f}")
                print(f"    传感器变化最大的5个: {top_sensors.tolist()}")
                print(f"    变化幅度: {sensor_change[top_sensors].tolist()}")
            else:
                print(f"\n  u{u} ({sp_local}): cyc={n_cyc}, t_s={t_s}, 数据不足")
        else:
            print(f"\n  u{u} ({sp_local}): cyc={n_cyc}, 无退化(t_s={t_s})")

print("\nDONE")
