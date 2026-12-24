# Leakage Audit

建模前的表格数据泄漏审计 Skill。输入一张 CSV 和列名配置，检查特征在预测截止时刻是否可知、随机切分是否虚高、可疑特征是否带来虚假增益、复杂模型是否赢过简单基线，输出带风险等级和处置建议的 Markdown 报告、JSON 结果和逐行预测明细。

针对早期特征预测后期标签这类任务，例如用版本更新后头几天的评论预测后续推荐率，或用用户历史行为预测后续流失。随机切分只当泄漏探测器，结论以留一分组与时间切分为准。

## 什么时候用它

| 你要做的事 | 怎么配参数 |
| :--- | :--- |
| 拿到一张段级或样本级表，先查有没有泄漏 | 至少给 `--data --label --group --features` |
| 有预测截止时刻与最后修改时间 | 加 `--cutoff` 加 `--edit`（行级）或 `--edit-rate`（段级） |
| 验证某几个特征是不是未来信息 | 加 `--suspect f1,f2`，做 `all` 与 `safe` 消融 |
| 已有在截止时刻重算的特征列 | 加 `--strict-features` 做第三组对照 |
| 没有现成数据，想先看工具能查出什么 | 跑 `make_demo_data.py` 生成带植入泄漏的演示表 |

## 30 秒跑通

```bash
pip install pandas numpy scikit-learn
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

演示表有 150 行、5 个分组，故意植入了截止后编辑、点赞泄漏与组间漂移。终端会列出触发的规则，例如 `HIGH:POST_CUTOFF_EDIT_RATE`、`HIGH:RANDOM_GROUP_GAP`、`MEDIUM:SUSPECT_FEATURE_GAIN`。

自己的表最少只需标签、分组、至少一个特征三列：

```bash
python scripts/leakage_audit.py --data your_table.csv \
  --label late_rate --group app_id \
  --features early_rate,log_len,log_playtime
```

作为 WorkBuddy Skill 安装后，把 CSV 路径和列名交给它即可。全部参数见 `SKILL.md` 和 `references/field_spec.md`。

## 输入与输出

| 项目 | 说明 |
| :--- | :--- |
| 输入 | 一张 CSV，以及标签、分组、特征的列名；截止时刻、修改时间、时间列按需要补充 |
| 输出 | `report.md` 风险清单、可得性诊断、切分×特征集×方法对照表与校准结果；`report.json` 结构化结果；`predictions.csv` 逐行预测明细 |
| 主要规则 | `POST_CUTOFF_EDIT`、`RANDOM_GROUP_GAP`、`TIME_DRIFT`、`SUSPECT_FEATURE_GAIN`、`NEAR_LABEL_PROXY`、`CALIBRATION_SLOPE` |

`global_mean`、`direct_extrapolate`、`shrink_calibration`、`ridge`、`lgbm` 同台报告，整体 RMSE 与逐折平均 RMSE 都给出。自动规则只提示风险，字段在预测截止时刻是否可知仍需人工标注。

macOS 上若装了 `lightgbm` 但导入报 `libomp` 缺失，执行 `cp /opt/anaconda3/lib/libomp.dylib <你的python>/lib/`，或加 `--no-lgbm` 跳过。

## 文档

- [`SKILL.md`](SKILL.md) 触发条件、决策表、风险规则码与快速开始
- [`references/methodology.md`](references/methodology.md) 各规则的统计依据、基线与校准方法、判读顺序
- [`references/field_spec.md`](references/field_spec.md) 全部参数、输入 CSV 约定与输出字段表

## 目录结构

```
leakage-audit/
├── SKILL.md
├── scripts/
│   ├── leakage_audit.py
│   └── make_demo_data.py
├── references/
│   ├── methodology.md
│   └── field_spec.md
├── requirements.txt
└── README.md
```

MIT License.
