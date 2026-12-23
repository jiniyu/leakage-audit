---
name: leakage-audit
description: 对时间/分组建模数据做泄漏审计与基线稳健性评估。当用户需要核查特征是否发布后可知、诊断截止后编辑污染、对比随机 vs 留一分组 vs 时间切分的性能落差、做可疑特征消融、验证收缩校准或生成可复现审计报告时使用。输入一张 CSV + 列名配置，输出风险清单、Markdown/JSON 报告与逐行预测明细。触发词：时间泄漏、数据泄漏审计、特征消融、留一分组、LOGO、校准评估、基线稳健性、随机切分虚高。
agent_created: true
---

# Leakage Audit

## Overview

把「先审计再建模」这套方法论做成通用命令行工具。针对任何「早期特征 → 后期标签」或「时间/分组切分」的表格建模任务，自动检查四类最常见的失真：

1. **时间可得性泄漏**：评论/记录在预测截止时刻之后被修改，导致特征里混入了未来信息。
2. **切分方式失真**：随机切分让同组样本跨折，性能虚高；留一分组与按时间切分才反映真实泛化。
3. **可疑特征污染**：抓取时刻快照、发布后累积互动量等字段与标签强相关，但预测时不可知。
4. **复杂模型过拟合**：赢不过全局均值或单变量收缩校准时，说明增益不可信。

## Workflow Decision Tree

| 用户需求 | 采用方式 |
| :--- | :--- |
| 拿到一张段级/样本级表，想先看有没有泄漏 | 跑 `leakage_audit.py`，至少给 `--data --label --group --features` |
| 有预测截止时刻与最后修改时间 | 加 `--cutoff` + `--edit`（行级）或 `--edit-rate`（段级） |
| 想验证某几个特征是不是未来信息 | 加 `--suspect f1,f2` 做 `all` vs `safe` 消融 |
| 已有严格口径重算的特征列 | 加 `--strict-features` 做第三组对照 |
| 想看时间漂移 | 加 `--time` 启用时间切分 |
| 想知道直接外推 vs 收缩校准哪个更稳 | 加 `--baseline-feature` |
| 没有现成数据，想先看工具能查出什么 | 跑 `make_demo_data.py` 生成带植入泄漏的演示表 |

## Quick Start

```bash
pip install pandas numpy scikit-learn
# 可选：lightgbm（装了会自动加入对比，也可 --no-lgbm 跳过）

python scripts/make_demo_data.py --out examples/demo_table.csv
python scripts/leakage_audit.py \
  --data examples/demo_table.csv \
  --label late_rate --group app_id --time start \
  --cutoff cutoff_ts --edit-rate edit_rate --window-days window_days \
  --features early_rate,log_len,log_playtime,free_ratio,ea_ratio,author_num_reviews,votes_up \
  --baseline-feature early_rate \
  --suspect votes_up,author_num_reviews \
  --strict-features early_rate_strict,log_len_strict,log_playtime,free_ratio,ea_ratio \
  --out-dir audit_out
```

输出：

- `audit_out/report.md` — 风险清单、可得性诊断、切分×特征集×方法对照表、校准结果
- `audit_out/report.json` — 全部结构化结果，便于接入实验记录
- `audit_out/predictions.csv` — 每个切分/特征集/折的逐行预测，可自行复核

## 风险规则

| 规则码 | 级别 | 触发条件 |
| :--- | :--- | :--- |
| `POST_CUTOFF_EDIT` | HIGH | 行级 `edit > cutoff` 的样本占比 > 5% |
| `POST_CUTOFF_EDIT_RATE` | HIGH | 段级截止后编辑比例均值 > 5% |
| `RANDOM_GROUP_GAP` | HIGH | 留一分组 RMSE 比随机切分高 > 0.03 或 > 10% |
| `TIME_DRIFT` | MEDIUM | 时间切分 RMSE 比随机切分高 > 0.03 或 > 10% |
| `SUSPECT_FEATURE_HURTS` | HIGH | 去掉可疑特征后分组 RMSE 反而降低 > 0.02 |
| `SUSPECT_FEATURE_GAIN` | MEDIUM | 加入可疑特征后分组 RMSE 降低 > 0.008 或 > 8% |
| `NEAR_LABEL_PROXY` | HIGH | 单特征与标签 `|r| >= 0.90` |
| `CALIBRATION_SLOPE` | MEDIUM | 收缩校准斜率 `b > 1.25` 或 `b < 0` |

## Principles

- **随机切分只当探测器，不当结论**：以留一分组（`group`）与时间切分（`time`）为准。
- **基线与复杂模型必须同台**：`global_mean`、`direct_extrapolate`、`shrink_calibration`、`ridge`、`lgbm` 同时报告，避免"模型看起来不错但输给均值"。
- **报告两种 RMSE**：汇总口径与逐折平均口径都给出，避免样本量不均导致误判。
- **不替业务下结论**：自动规则只提示风险，字段在预测截止时刻是否可知仍需人工标注。

## Resources

- `scripts/leakage_audit.py` — 主审计 CLI。
- `scripts/make_demo_data.py` — 带植入泄漏的合成数据生成器。
- 运行 `make_demo_data.py` 可生成 150 行 / 5 组的 `examples/demo_table.csv`（生成物不入库）。
- `references/methodology.md` — 审计方法论、各规则的统计依据与判读顺序。
- `references/field_spec.md` — 输入参数表、输入 CSV 字段约定与输出文件/字段表。
