#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用时间/分组泄漏审计器。

对一张「段级 / 样本级」表，自动完成：
  1. 时间可得性诊断（截止后编辑、窗口长度、特征-标签相关）
  2. 切分方式对照（随机 / 留一分组 / 时间切分）暴露组内泄漏与均值漂移
  3. 可疑特征消融（全特征 vs 去可疑 vs 严格重算特征）
  4. 基线对比（全局均值、直接外推、单变量收缩校准、Ridge、可选 LightGBM）
  5. 分箱校准与 ECE
  6. 结构化风险清单 + Markdown/JSON 报告 + 逐行预测明细

用法示例：
  python scripts/leakage_audit.py --data examples/demo_table.csv \
      --label late_rate --group app_id --time start \
      --features early_rate,log_len,log_playtime,votes_up \
      --baseline-feature early_rate --suspect votes_up \
      --cutoff cutoff_ts --edit-rate edit_rate \
      --out-dir out
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


# ── 基础工具 ──────────────────────────────────────────────────────
def _list(s: Optional[str]) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() == 0:
        return {k: float("nan") for k in ("rmse", "mae", "r2", "bias", "n")}
    y, p = y[m], p[m]
    r2 = float(r2_score(y, p)) if len(y) >= 2 and np.std(y) > 0 else float("nan")
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "r2": r2,
        "bias": float(np.mean(p - y)),
        "n": int(m.sum()),
    }


def _fit_predict(Xtr, ytr, Xte, kind: str, alpha: float, seed: int) -> np.ndarray:
    Xtr = np.asarray(Xtr, dtype=float)
    Xte = np.asarray(Xte, dtype=float)
    ytr = np.asarray(ytr, dtype=float)
    if kind == "global_mean":
        return np.full(len(Xte), float(np.nanmean(ytr)))
    if kind == "ridge":
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if kind == "lgbm":
        m = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7,
                          min_child_samples=5, n_jobs=1, random_state=seed, verbosity=-1)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    raise ValueError(f"未知模型: {kind}")


def _fold_predictions(df: pd.DataFrame, features: List[str], label: str,
                      group: str, baseline_col: Optional[str],
                      split: str, alpha: float, seed: int,
                      time_col: Optional[str] = None) -> Optional[pd.DataFrame]:
    """返回该切分下每个测试样本的逐模型预测。"""
    need = features + [label, group]
    if baseline_col:
        need.append(baseline_col)
    if time_col:
        need.append(time_col)
    d = df.dropna(subset=[c for c in need if c in df.columns]).copy()
    if d[features].isna().any().any():
        d = d.dropna(subset=features)
    if len(d) < 6:
        return None

    folds: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    if split == "random":
        tr, te = train_test_split(d, test_size=0.25, random_state=seed, shuffle=True)
        folds = [(tr, te)]
    elif split == "group":
        groups = sorted(d[group].dropna().unique())
        for g in groups:
            te = d[d[group] == g]
            tr = d[d[group] != g]
            if len(te) >= 2 and len(tr) >= 5:
                folds.append((tr, te))
    elif split == "time":
        if not time_col:
            return None
        ds = d.sort_values(time_col, kind="mergesort")
        cut = max(5, int(len(ds) * 0.75))
        if cut < len(ds) - 1:
            folds = [(ds.iloc[:cut], ds.iloc[cut:])]
    else:
        raise ValueError(f"未知切分: {split}")

    if not folds:
        return None

    out = []
    for tr, te in folds:
        ytr = tr[label].to_numpy(dtype=float)
        yte = te[label].to_numpy(dtype=float)
        preds: Dict[str, np.ndarray] = {"global_mean": _fit_predict(
            tr[features], ytr, te[features], "global_mean", alpha, seed)}
        if baseline_col and baseline_col in features:
            btr, bte = tr[baseline_col].to_numpy(dtype=float), te[baseline_col].to_numpy(dtype=float)
            preds["direct_extrapolate"] = bte
            ok = np.isfinite(btr) & np.isfinite(ytr)
            if ok.sum() >= 2 and np.std(btr[ok]) > 0:
                cal = LinearRegression().fit(btr[ok].reshape(-1, 1), ytr[ok])
                preds["shrink_calibration"] = cal.predict(bte.reshape(-1, 1))
            else:
                preds["shrink_calibration"] = preds["global_mean"]
        preds["ridge"] = _fit_predict(tr[features], ytr, te[features], "ridge", alpha, seed)
        if HAS_LGBM:
            preds["lgbm"] = _fit_predict(tr[features], ytr, te[features], "lgbm", alpha, seed)

        keep = [group, label]
        if time_col and time_col in te.columns:
            keep.append(time_col)
        if baseline_col and baseline_col in te.columns and baseline_col not in keep:
            keep.append(baseline_col)
        block = te[keep].copy()
        block["split"] = split
        block["fold"] = str(tr[group].iloc[0]) if split == "group" else "holdout"
        for k, p in preds.items():
            block[k] = p
        out.append(block)
    return pd.concat(out, ignore_index=True)


# ── 审计模块 ──────────────────────────────────────────────────────
def audit_availability(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """时间可得性与采样口径诊断。"""
    res: Dict[str, Any] = {"n_rows": int(len(df)), "checks": {}}
    group, label = cfg["group"], cfg["label"]
    res["n_groups"] = int(df[group].nunique(dropna=True))
    if cfg.get("time"):
        t = pd.to_numeric(df[cfg["time"]], errors="coerce")
        res["time_span"] = {"min": float(t.min()), "max": float(t.max())} if t.notna().any() else None

    # 行级截止后编辑：edit > cutoff
    edit_col, cutoff_col = cfg.get("edit"), cfg.get("cutoff")
    y = pd.to_numeric(df[label], errors="coerce")
    if edit_col and cutoff_col and edit_col in df.columns and cutoff_col in df.columns:
        e = pd.to_numeric(df[edit_col], errors="coerce")
        c = pd.to_numeric(df[cutoff_col], errors="coerce")
        ok = e.notna() & c.notna()
        flag = (e > c).astype(float).where(ok)
        rate = float(flag.mean()) if ok.any() else float("nan")
        changed = y[flag == 1]
        unchanged = y[flag == 0]
        by_group = df.assign(_flag=flag).groupby(group)["_flag"].mean()
        res["checks"]["post_cutoff_edit"] = {
            "checked": int(ok.sum()),
            "rate": rate,
            "n_changed": int((flag == 1).sum()),
            "label_mean_changed": float(changed.mean()) if len(changed) else None,
            "label_mean_unchanged": float(unchanged.mean()) if len(unchanged) else None,
            "group_rate_median": float(by_group.median()),
            "group_rate_max": float(by_group.max()),
        }
    # 段/组级截止后编辑比例：0~1 或 0~100
    er_col = cfg.get("edit_rate")
    if er_col and er_col in df.columns:
        er = pd.to_numeric(df[er_col], errors="coerce").dropna()
        if len(er):
            if er.max() > 1.0:
                er = er / 100.0
            hi = y[er >= er.quantile(0.75)]
            lo = y[er <= er.quantile(0.25)]
            res["checks"]["post_cutoff_edit_rate"] = {
                "mean": float(er.mean()), "median": float(er.median()),
                "max": float(er.max()), "n_positive": int((er > 0).sum()),
                "n_total": int(len(er)),
                "label_mean_high_quartile": float(hi.mean()) if len(hi) else None,
                "label_mean_low_quartile": float(lo.mean()) if len(lo) else None,
            }
    w = numeric_series(df, cfg.get("window_days"))
    if w is not None:
        res["checks"]["label_window_days"] = {
            "median": float(w.median()), "q25": float(w.quantile(0.25)),
            "q75": float(w.quantile(0.75)), "min": float(w.min()), "max": float(w.max()),
            "short_lt_12": int((w < 12).sum()), "long_ge_30": int((w >= 30).sum()),
        }
    # 特征与标签相关
    y = pd.to_numeric(df[label], errors="coerce")
    corr = {}
    for f in cfg["features"]:
        x = pd.to_numeric(df[f], errors="coerce")
        if x.notna().sum() >= 3:
            v = float(x.corr(y))
            if np.isfinite(v):
                corr[f] = round(v, 4)
    res["feature_label_corr"] = dict(sorted(corr.items(), key=lambda kv: abs(kv[1]), reverse=True))
    return res


def numeric_series(df: pd.DataFrame, col: Optional[str]) -> Optional[pd.Series]:
    if not col or col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce")
    return s.dropna() if s.notna().any() else None


def calibration_report(pred: pd.DataFrame, label: str, method: str,
                       bins: int = 10) -> Dict[str, Any]:
    """分箱校准：预测均值 vs 真实均值 + ECE。"""
    y = pred[label].to_numpy(dtype=float)
    p = pred[method].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(p) < 5 or np.std(p) == 0:
        return {"method": method, "n": int(len(p)), "ece": None, "bins": []}
    q = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    rows = []
    ece = 0.0
    for lo, hi in zip(q[:-1], q[1:]):
        m = (p >= lo) & (p <= hi if hi == q[-1] else p < hi)
        if m.sum() == 0:
            continue
        pm, ym = float(p[m].mean()), float(y[m].mean())
        ece += (m.sum() / len(p)) * abs(pm - ym)
        rows.append({"n": int(m.sum()), "pred_mean": round(pm, 4), "true_mean": round(ym, 4),
                     "gap": round(pm - ym, 4)})
    return {"method": method, "n": int(len(p)), "ece": round(ece, 4), "bins": rows}


def build_risks(avail: Dict[str, Any], summary: pd.DataFrame,
                cfg: Dict[str, Any], calibration: Dict[str, Any]) -> List[Dict[str, str]]:
    risks: List[Dict[str, str]] = []
    pe = avail["checks"].get("post_cutoff_edit")
    if pe and pe["rate"] == pe["rate"] and pe["rate"] > 0.05:
        m1, m0 = pe["label_mean_changed"], pe["label_mean_unchanged"]
        diff_txt = f"；被改与未改样本标签均值分别为 {m1:.3f} / {m0:.3f}" if (m1 is not None and m0 is not None) else ""
        risks.append({
            "level": "HIGH", "code": "POST_CUTOFF_EDIT",
            "message": f"截止后被修改的样本占 {pe['rate']*100:.1f}%（{pe['n_changed']}/{pe['checked']}）{diff_txt}。",
            "action": "在预测截止时刻重算特征，或使用严格口径剔除截止后变更样本后重跑。"
        })
    per = avail["checks"].get("post_cutoff_edit_rate")
    if per and per["mean"] > 0.05:
        hi, lo = per["label_mean_high_quartile"], per["label_mean_low_quartile"]
        diff_txt = f"；编辑率最高/最低四分位标签均值 {hi:.3f} / {lo:.3f}" if (hi is not None and lo is not None) else ""
        risks.append({
            "level": "HIGH", "code": "POST_CUTOFF_EDIT_RATE",
            "message": f"段级截止后编辑比例均值 {per['mean']*100:.1f}%，最高 {per['max']*100:.1f}%，"
                       f"{per['n_positive']}/{per['n_total']} 段存在编辑{diff_txt}。",
            "action": "用严格口径（剔除截止后编辑样本）重算早期特征与标签，再做消融对照。"
        })
    if {"random", "group"}.issubset(set(summary["split"])):
        hits = []
        for fs in summary["feature_set"].unique():
            sub = summary[summary["feature_set"] == fs].set_index(["split", "method"])["pooled_rmse"]
            for m in ("ridge", "lgbm"):
                if ("random", m) in sub.index and ("group", m) in sub.index:
                    gap = float(sub.loc[("group", m)] - sub.loc[("random", m)])
                    rel = gap / max(float(sub.loc[("random", m)]), 1e-9)
                    if gap > 0.03 or rel > 0.10:
                        hits.append(f"[{fs}] {m} +{gap:.4f}（{rel*100:+.1f}%）")
        if hits:
            risks.append({
                "level": "HIGH", "code": "RANDOM_GROUP_GAP",
                "message": "留一分组 RMSE 明显高于随机切分：" + "；".join(hits[:4]) +
                           ("…" if len(hits) > 4 else "") + "，疑似组内泄漏或组间分布漂移。",
                "action": "以留一分组/时间切分为准；检查是否有同组样本跨折共享信息。"
            })
    if {"random", "time"}.issubset(set(summary["split"])):
        hits = []
        for fs in summary["feature_set"].unique():
            sub = summary[summary["feature_set"] == fs].set_index(["split", "method"])["pooled_rmse"]
            if ("random", "ridge") in sub.index and ("time", "ridge") in sub.index:
                gap = float(sub.loc[("time", "ridge")] - sub.loc[("random", "ridge")])
                if gap > 0.03 or gap / max(float(sub.loc[("random", "ridge")]), 1e-9) > 0.10:
                    hits.append(f"[{fs}] +{gap:.4f}")
        if hits:
            risks.append({
                "level": "MEDIUM", "code": "TIME_DRIFT",
                "message": "时间切分 RMSE 高于随机切分：" + "；".join(hits) + "，存在时间漂移。",
                "action": "按时间排序切分训练/验证，并报告分时段性能。"
            })
    suspect = cfg.get("suspect", [])
    if suspect and {"all", "safe"}.issubset(set(summary["feature_set"])):
        sub = summary.set_index(["split", "feature_set", "method"])["pooled_rmse"]
        for m in ("ridge", "lgbm"):
            if ("group", "all", m) in sub.index and ("group", "safe", m) in sub.index:
                diff = float(sub.loc[("group", "all", m)] - sub.loc[("group", "safe", m)])
                if diff > 0.02:
                    risks.append({
                        "level": "HIGH", "code": "SUSPECT_FEATURE_HURTS",
                        "message": f"去掉可疑特征 {suspect} 后 {m} 的分组 RMSE 反而降低 {diff:.4f}，"
                                   "说明这些特征可能是噪声或采样副产物。",
                        "action": "默认排除这些特征，并把消融结果写进实验记录。"
                    })
                elif diff < -0.008 or diff / max(float(sub.loc[("group", "safe", m)]), 1e-9) < -0.08:
                    risks.append({
                        "level": "MEDIUM", "code": "SUSPECT_FEATURE_GAIN",
                        "message": f"加入可疑特征 {suspect} 后 {m} 分组 RMSE 降低 {-diff:.4f}，"
                                   "需人工确认这些特征在预测截止时刻确实可知。",
                        "action": "逐列做可得性标注；无法证明可知则禁止入模。"
                    })
    for f, v in avail.get("feature_label_corr", {}).items():
        if abs(v) >= 0.90:
            risks.append({
                "level": "HIGH", "code": "NEAR_LABEL_PROXY",
                "message": f"特征 `{f}` 与标签相关系数 {v:+.3f}，疑似标签代理或未来信息。",
                "action": "检查该字段的生成时刻；若晚于预测截止则剔除。"
            })
    cal = calibration.get("shrink_calibration")
    if cal and cal.get("slope") is not None:
        b = cal["slope"]
        if b > 1.25 or b < 0:
            risks.append({
                "level": "MEDIUM", "code": "CALIBRATION_SLOPE",
                "message": f"单变量校准斜率 b={b:.3f}（超出 [0,1.25]），基准特征外推不可靠。",
                "action": "优先用收缩校准或分组基线，不要直接外推。"
            })
    if not risks:
        risks.append({"level": "OK", "code": "NO_AUTOMATIC_RISK",
                      "message": "未触发自动规则；仍建议逐列人工核对特征在预测截止时刻是否可知。",
                      "action": "结合 references/methodology.md 做最终审查。"})
    return risks


# ── 主流程 ────────────────────────────────────────────────────────
def run(cfg: Dict[str, Any]) -> Dict[str, Any]:
    df = pd.read_csv(cfg["data"], low_memory=False)
    label, group = cfg["label"], cfg["group"]
    for col in [label, group] + cfg["features"]:
        if col not in df.columns:
            raise ValueError(f"输入表缺少列: {col}")
    df[label] = pd.to_numeric(df[label], errors="coerce")

    feature_sets: Dict[str, List[str]] = {"all": list(cfg["features"])}
    if cfg.get("suspect"):
        safe = [f for f in cfg["features"] if f not in cfg["suspect"]]
        if safe and len(safe) < len(cfg["features"]):
            feature_sets["safe"] = safe
    if cfg.get("strict_features"):
        feature_sets["strict"] = list(cfg["strict_features"])
    for f in cfg.get("strict_features", []):
        if f not in df.columns:
            raise ValueError(f"严格特征列不存在: {f}")

    splits = ["group", "random"] + (["time"] if cfg.get("time") else [])
    methods = ["global_mean"]
    if cfg.get("baseline_feature") and cfg["baseline_feature"] in cfg["features"]:
        methods += ["direct_extrapolate", "shrink_calibration"]
    methods += ["ridge"] + (["lgbm"] if HAS_LGBM and not cfg.get("no_lgbm") else [])

    frames, recs = [], []
    for fs_name, feats in feature_sets.items():
        usable = [m for m in methods
                  if not (m in ("direct_extrapolate", "shrink_calibration")
                          and (not cfg.get("baseline_feature")
                               or cfg["baseline_feature"] not in feats))]
        for sp in splits:
            pf = _fold_predictions(df, feats, label, group, cfg.get("baseline_feature"),
                                   sp, cfg["alpha"], cfg["seed"], cfg.get("time"))
            if pf is None:
                continue
            pf["feature_set"] = fs_name
            frames.append(pf)
            # 逐折平均 RMSE（与原始建模审计一致）+ 汇总 RMSE
            primary = cfg["_primary_method"] if cfg["_primary_method"] in pf.columns else "ridge"
            fold_rmse = [metrics(g[label].to_numpy(),
                                 g[primary].to_numpy())["rmse"]
                         for _, g in pf.groupby("fold")]
            for m in usable:
                mt = metrics(pf[label].to_numpy(), pf[m].to_numpy())
                recs.append({"split": sp, "feature_set": fs_name, "method": m,
                             "pooled_rmse": mt["rmse"], "pooled_mae": mt["mae"],
                             "pooled_r2": mt["r2"], "pooled_bias": mt["bias"], "n": mt["n"]})
            recs.append({"split": sp, "feature_set": fs_name, "method": "_fold_avg_primary",
                         "pooled_rmse": float(np.mean(fold_rmse)), "pooled_mae": float("nan"),
                         "pooled_r2": float("nan"), "pooled_bias": float("nan"),
                         "n": int(len(pf))})
    summary = pd.DataFrame(recs)
    preds = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    avail = audit_availability(df, cfg)

    # 校准：以 group 切分 + 全特征集为主口径
    cal_pred = preds[(preds["split"] == "group") & (preds["feature_set"] == "all")] if len(preds) else pd.DataFrame()
    calibration: Dict[str, Any] = {}
    for m in ("direct_extrapolate", "shrink_calibration", "ridge"):
        if m in cal_pred.columns and len(cal_pred):
            calibration[m] = calibration_report(cal_pred, label, m, cfg["bins"])
    if cfg.get("baseline_feature") and len(cal_pred):
        ok = cal_pred[[cfg["baseline_feature"], label]].dropna()
        if len(ok) >= 3:
            cal = LinearRegression().fit(ok[[cfg["baseline_feature"]]], ok[label])
            calibration["shrink_coef"] = {
                "a": float(cal.intercept_), "b": float(cal.coef_[0]),
                "feature": cfg["baseline_feature"],
                "interpretation": "b<1 表示向均值收缩；b≈1 表示可直接外推"
            }
            if "shrink_calibration" in calibration:
                calibration["shrink_calibration"]["slope"] = float(cal.coef_[0])

    risks = build_risks(avail, summary, cfg, calibration)
    return {"config": cfg, "availability": avail, "summary": summary,
            "predictions": preds, "calibration": calibration, "risks": risks}


def render_markdown(r: Dict[str, Any]) -> str:
    cfg, avail = r["config"], r["availability"]
    lines = ["# 时间 / 分组泄漏审计报告", "",
             f"- 数据：`{cfg['data']}`（{avail['n_rows']} 行 / {avail['n_groups']} 组）",
             f"- 标签：`{cfg['label']}`；分组：`{cfg['group']}`；主模型：`{cfg['_primary_method']}`",
             f"- 特征集：all={cfg['features']}" +
             (f"；suspect={cfg['suspect']}" if cfg.get("suspect") else "") +
             (f"；strict={cfg['strict_features']}" if cfg.get("strict_features") else ""),
             "", "## 1. 风险清单", "",
             "| 级别 | 代码 | 发现 | 建议 |", "| :--- | :--- | :--- | :--- |"]
    for k in r["risks"]:
        lines.append(f"| {k['level']} | `{k['code']}` | {k['message']} | {k['action']} |")

    lines += ["", "## 2. 时间可得性诊断", ""]
    pe = avail["checks"].get("post_cutoff_edit")
    if pe:
        lines.append(f"- 行级截止后被修改：{pe['rate']*100:.1f}%（{pe['n_changed']}/{pe['checked']}），"
                     f"组级中位 {pe['group_rate_median']*100:.1f}%，最高 {pe['group_rate_max']*100:.1f}%")
        m1, m0 = pe["label_mean_changed"], pe["label_mean_unchanged"]
        if m1 is not None and m0 is not None:
            lines.append(f"- 标签均值：被改 {m1:.3f} vs 未改 {m0:.3f}")
    per = avail["checks"].get("post_cutoff_edit_rate")
    if per:
        lines.append(f"- 段级截止后编辑比例：均值 {per['mean']*100:.1f}%，中位 {per['median']*100:.1f}%，"
                     f"最高 {per['max']*100:.1f}%，{per['n_positive']}/{per['n_total']} 段 > 0")
        hi, lo = per["label_mean_high_quartile"], per["label_mean_low_quartile"]
        if hi is not None and lo is not None:
            lines.append(f"- 标签均值：编辑率最高四分位 {hi:.3f} vs 最低四分位 {lo:.3f}")
    if not pe and not per:
        lines.append("- 未提供 `--cutoff`+`--edit` 或 `--edit-rate`，跳过截止后编辑检查。")
    wc = avail["checks"].get("label_window_days")
    if wc:
        lines.append(f"- 标签窗口长度（天）：中位 {wc['median']:.1f}，四分位 {wc['q25']:.1f}–{wc['q75']:.1f}，范围 {wc['min']:.1f}–{wc['max']:.1f}")
    lines += ["", "### 特征-标签相关", "", "| 特征 | Pearson r |", "| :--- | ---: |"]
    for f, v in avail["feature_label_corr"].items():
        lines.append(f"| `{f}` | {v:+.4f} |")

    order = ["global_mean", "direct_extrapolate", "shrink_calibration", "ridge", "lgbm"]
    methods = [m for m in order if m in set(r["summary"]["method"])]
    lines += ["", "## 3. 切分 × 特征集 × 方法（汇总 RMSE）", "",
              "| 特征集 | 切分 | " + " | ".join(methods) + " |",
              "| :--- | :--- | " + " | ".join(["---:"] * len(methods)) + " |"]
    pivot = r["summary"][r["summary"]["method"].isin(methods)].pivot_table(
        index=["feature_set", "split"], columns="method", values="pooled_rmse", aggfunc="first")
    pivot = pivot.reindex(columns=methods)
    for idx, row in pivot.iterrows():
        lines.append(f"| {idx[0]} | {idx[1]} | " +
                     " | ".join(f"{v:.4f}" if pd.notna(v) else "—" for v in row.values) + " |")
    fold_avg = r["summary"][r["summary"]["method"] == "_fold_avg_primary"]
    if len(fold_avg):
        lines += ["", f"逐折平均 RMSE（主模型 `{cfg['_primary_method']}`，与汇总口径不同）："]
        for _, x in fold_avg.iterrows():
            lines.append(f"- `{x['feature_set']}` / `{x['split']}`：{x['pooled_rmse']:.4f}")

    lines += ["", "## 4. 校准（留一分组 / 全特征）", ""]
    sc = r["calibration"].get("shrink_coef")
    if sc:
        lines.append(f"单变量收缩校准：`{cfg['label']} = {sc['a']:+.4f} + {sc['b']:.4f} × {sc['feature']}`（{sc['interpretation']}）")
    for m, c in r["calibration"].items():
        if isinstance(c, dict) and "ece" in c:
            lines.append(f"- `{m}`：ECE = {c['ece'] if c['ece'] is not None else 'N/A'}（{c['n']} 条）")

    lines += ["", "## 5. 判读顺序", "",
              "1. 先看风险清单中的 `HIGH` 项，尤其是 `POST_CUTOFF_EDIT*` 与 `RANDOM_GROUP_GAP`。",
              "2. 以 `group`（留一分组）和 `time`（时间切分）为准，`random` 只作泄漏探测器。",
              "3. 对比 `all` / `safe` / `strict` 三组：若去掉可疑特征性能反而更好，说明该特征不值得保留。",
              "4. 复杂模型赢不过 `global_mean` 或 `shrink_calibration` 时，应优先交付可解释的基线。",
              ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="通用时间/分组泄漏审计器")
    ap.add_argument("--data", required=True, help="输入 CSV 路径")
    ap.add_argument("--label", required=True, help="目标列名（连续值）")
    ap.add_argument("--group", required=True, help="分组列名（如 app_id / user_id）")
    ap.add_argument("--features", required=True, help="逗号分隔的特征列名")
    ap.add_argument("--time", help="时间/排序列名；提供后启用时间切分")
    ap.add_argument("--cutoff", help="预测截止时间戳列名（与 --edit 配合）")
    ap.add_argument("--edit", help="最后修改时间戳列名（与 --cutoff 配合，行级检查）")
    ap.add_argument("--edit-rate", help="截止后被编辑的比例列名（段级检查，0~1 或 0~100）")
    ap.add_argument("--window-days", help="标签观察窗口长度列名（单位：天），用于窗口口径诊断")
    ap.add_argument("--baseline-feature", help="可直接外推并做收缩校准的基准特征列（须在 --features 内）")
    ap.add_argument("--suspect", help="逗号分隔的可疑（发布后可知）特征列，做消融")
    ap.add_argument("--strict-features", help="逗号分隔的严格口径特征列，替代 all 做第三组对照")
    ap.add_argument("--primary-method", default="ridge", choices=["ridge", "lgbm", "shrink_calibration"],
                    help="逐折平均 RMSE 采用的主模型（默认 ridge）")
    ap.add_argument("--alpha", type=float, default=10.0, help="Ridge 正则强度")
    ap.add_argument("--bins", type=int, default=10, help="分箱校准箱数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-lgbm", action="store_true", help="禁用 LightGBM（仅用 sklearn）")
    ap.add_argument("--out-dir", default="audit_out", help="报告输出目录")
    args = ap.parse_args()

    cfg = vars(args).copy()
    cfg["features"] = _list(args.features)
    cfg["suspect"] = _list(args.suspect)
    cfg["strict_features"] = _list(args.strict_features)
    cfg["_primary_method"] = args.primary_method
    if cfg["suspect"] and not set(cfg["suspect"]).issubset(set(cfg["features"])):
        raise ValueError("--suspect 必须全部包含于 --features")
    if cfg["baseline_feature"] and cfg["baseline_feature"] not in cfg["features"]:
        raise ValueError("--baseline-feature 必须包含于 --features")

    res = run(cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(res))
    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump({
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "availability": res["availability"],
            "summary": res["summary"].to_dict(orient="records"),
            "calibration": res["calibration"],
            "risks": res["risks"],
        }, f, ensure_ascii=False, indent=2, default=str)
    res["predictions"].to_csv(os.path.join(args.out_dir, "predictions.csv"), index=False)

    print(f"[leakage-audit] 已输出 {args.out_dir}/report.md、report.json、predictions.csv")
    print(f"[leakage-audit] 触发 {len(res['risks'])} 条规则：" +
          ", ".join(f"{x['level']}:{x['code']}" for x in res["risks"]))


if __name__ == "__main__":
    main()
