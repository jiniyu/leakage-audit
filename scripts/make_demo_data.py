#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成带「故意植入泄漏」的合成段级表，用于演示 leakage-audit。

植入的泄漏机制：
  1. post_cutoff_edit：约 12% 的 early 评论在预测截止（更新+5天）之后被编辑，
     且这些评论的后期推荐率系统性偏高（edit 泄漏）。
  2. votes_up：评论发布后累积的点赞数，与标签强相关但预测时刻不可知。
  3. author_num_reviews：抓取时刻快照，含发布后新增评论数。
  4. 组间漂移：每个 app 有固定偏移，使随机切分虚高、留一分组更难。
  5. 严格口径列（*_strict）：剔除截止后被编辑样本后重算的特征与标签。
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="生成带泄漏的合成演示数据")
    ap.add_argument("--out", default="examples/demo_table.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    apps = [275850, 1326470, 346110, 1623730, 322330]
    app_effect = {275850: 0.04, 1326470: -0.03, 346110: -0.06,
                  1623730: 0.07, 322330: 0.00}
    rows = []
    base_day = 1704067200  # 2024-01-01 Unix 秒
    for app in apps:
        t = base_day
        for seg in range(30):
            upd = t + seg * 21 * 86400
            cutoff_ts = upd + 5 * 86400
            next_upd = upd + (18 + rng.integers(0, 16)) * 86400
            window_days = (next_upd - upd) / 86400
            n_early = int(rng.integers(120, 480))
            n_late = int(rng.integers(60, 260))

            early_rate = float(np.clip(0.62 + app_effect[app] + rng.normal(0, 0.11), 0.05, 0.95))
            log_len = float(rng.normal(4.2, 0.35))
            log_playtime = float(rng.normal(5.1, 0.85))
            free_ratio = float(rng.beta(1.5, 12))
            ea_ratio = float(rng.beta(2, 8))

            # 截止后编辑标记（约 12%）
            edit_rate = float(rng.beta(1.5, 11))
            edited = rng.random(n_early) < edit_rate
            # 被编辑的评论更可能是高推荐率（产生 edit 泄漏）
            voted_up = (rng.random(n_early) < np.clip(early_rate + 0.12 * edited, 0, 1)).astype(int)
            raw_edit = cutoff_ts + rng.integers(1, 30 * 86400, n_early)
            edit_ts = np.where(edited, raw_edit, cutoff_ts - rng.integers(1, 5 * 86400, n_early))
            early_strict = float(voted_up[~edited].mean()) if (~edited).sum() >= 10 else early_rate
            log_len_strict = float(log_len + 0.05 * edited.mean())

            # 后期标签：与 early_rate、组效应、均值回归相关
            late_rate = float(np.clip(
                0.32 + 0.52 * early_rate + app_effect[app] + 0.06 * edited.mean()
                + rng.normal(0, 0.065), 0.05, 0.95))
            late_voted = (rng.random(n_late) < np.clip(late_rate + 0.04, 0, 1)).astype(int)
            late_edit = rng.random(n_late) < 0.06
            late_strict = float(late_voted[~late_edit].mean()) if (~late_edit).sum() >= 10 else late_rate

            # 发布后累积互动（泄漏）与抓取快照（轻度泄漏）
            votes_up = float(np.clip(4.5 + 14 * late_rate + rng.normal(0, 2.5), 0, None))
            author_num_reviews = float(np.clip(3.0 + 2.5 * late_rate + rng.normal(0, 0.8), 0, None))

            rows.append({
                "app_id": app, "window": seg, "start": upd,
                "cutoff_ts": cutoff_ts, "edit_ts": float(np.median(edit_ts)),
                "window_days": window_days,
                "n_early": n_early, "n_late": n_late,
                "edit_rate": edit_rate,
                "early_rate": early_rate, "log_len": log_len,
                "log_playtime": log_playtime, "free_ratio": free_ratio,
                "ea_ratio": ea_ratio, "votes_up": votes_up,
                "author_num_reviews": author_num_reviews,
                "early_rate_strict": early_strict,
                "log_len_strict": log_len_strict,
                "late_rate": late_rate, "late_rate_strict": late_strict,
            })
    out = args.out
    import os
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[make_demo_data] 已写入 {out}（{len(rows)} 行 / {len(apps)} 组）")


if __name__ == "__main__":
    main()
