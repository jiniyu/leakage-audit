# 输入参数与输出字段规范

## 1. 命令行参数

| 参数 | 含义 | 类型 | 必填 | 默认值 |
| :--- | :--- | :--- | :--- | :--- |
| `--data` | 输入 CSV 路径 | 路径 | 是 | — |
| `--label` | 目标列名（连续值） | 字符串 | 是 | — |
| `--group` | 分组列名（如 `app_id` / `user_id`） | 字符串 | 是 | — |
| `--features` | 特征列名列表 | 字符串列表 | 是 | — |
| `--time` | 时间/排序列名；提供后启用时间切分 | 字符串 | 否 | 无 |
| `--cutoff` | 预测截止时间戳列名 | 字符串 | 否 | 无 |
| `--edit` | 最后修改时间戳列名（与 `--cutoff` 配合） | 字符串 | 否 | 无 |
| `--edit-rate` | 截止后被编辑的比例列名（段级，0~1 或 0~100） | 字符串 | 否 | 无 |
| `--window-days` | 标签观察窗口长度列名（单位：天） | 字符串 | 否 | 无 |
| `--baseline-feature` | 可直接外推并做收缩校准的特征列（须在 `--features` 内） | 字符串 | 否 | 无 |
| `--suspect` | 逗号分隔的可疑特征列（须在 `--features` 内） | 字符串列表 | 否 | 无 |
| `--strict-features` | 逗号分隔的严格口径特征列 | 字符串列表 | 否 | 无 |
| `--primary-method` | 逐折平均 RMSE 采用的主模型 | `ridge` / `lgbm` / `shrink_calibration` | 否 | `ridge` |
| `--alpha` | Ridge 正则强度 | 浮点数 | 否 | `10.0` |
| `--bins` | 分箱校准箱数 | 整数 | 否 | `10` |
| `--seed` | 随机切分与 LightGBM 随机种子 | 整数 | 否 | `42` |
| `--no-lgbm` | 禁用 LightGBM（仅用 sklearn） | 开关 | 否 | 关 |
| `--out-dir` | 报告输出目录 | 路径 | 否 | `audit_out` |

## 2. 输入 CSV 约定

最少只需三列：`--label`、`--group`、以及 `--features` 中的至少一列。其余列按你要启用的审计项提供。

| 列类别 | 示例列名 | 单位 / 格式 | 作用 |
| :--- | :--- | :--- | :--- |
| 标签 | `late_rate` | 浮点（连续值，非 NaN） | 评估目标 |
| 分组 | `app_id` | 整数或字符串 | 留一分组切分 |
| 特征 | `early_rate`, `log_len`, ... | 数值；缺失值所在行会被剔除 | 入模特征 |
| 时间 | `start` | 可排序的 Unix 秒或日期字符串 | 时间切分（前 75% / 后 25%） |
| 截止时刻 | `cutoff_ts` | Unix 秒 | 与 `--edit` 做行级比较 |
| 修改时刻 | `edit_ts` | Unix 秒 | 与 `--cutoff` 做行级比较 |
| 编辑比例 | `edit_rate` | 0~1 或 0~100 | 段级截止后编辑比例 |
| 窗口长度 | `window_days` | 天（浮点） | 标签窗口长度分布诊断 |
| 严格特征 | `early_rate_strict` | 数值 | 严格口径重算后的特征 |

> [!NOTE]
> `--cutoff` 与 `--edit` 必须成对提供才生效；`--edit-rate` 独立生效，适合已聚合成段级的表。两者可同时提供。

## 3. 输出文件

| 文件 | 格式 | 内容 |
| :--- | :--- | :--- |
| `report.md` | Markdown | 风险清单 + 可得性诊断 + 对照表 + 校准 + 判读顺序 |
| `report.json` | JSON | `config` / `availability` / `summary` / `calibration` / `risks` |
| `predictions.csv` | CSV | 每个 `feature_set` × `split` × `fold` 的逐行预测 |

### `report.json` 主要字段

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `availability.n_rows` / `n_groups` | int | 样本行数 / 分组数 |
| `availability.checks.post_cutoff_edit` | object | 行级截止后编辑检查（含 `rate`、`label_mean_changed` 等） |
| `availability.checks.post_cutoff_edit_rate` | object | 段级编辑比例检查（含 `mean`、`max`、`label_mean_high_quartile` 等） |
| `availability.checks.label_window_days` | object | 窗口长度分布（`median`/`q25`/`q75`/`min`/`max`/`short_lt_12`/`long_ge_30`） |
| `availability.feature_label_corr` | object | 特征与标签的 Pearson 相关，按绝对值降序 |
| `summary` | array | 每行一个 `split` × `feature_set` × `method` 的 `pooled_rmse`/`pooled_mae`/`pooled_r2`/`pooled_bias`/`n` |
| `calibration.shrink_coef` | object | 单变量校准系数 `a`、`b` 与解读 |
| `calibration.<method>` | object | 分箱校准结果 `ece` 与各箱 `pred_mean`/`true_mean`/`gap` |
| `risks` | array | `level` / `code` / `message` / `action` |

### `predictions.csv` 列

| 列 | 说明 |
| :--- | :--- |
| `--group` 列、`--label` 列 | 原始分组与标签 |
| `--time` 列、`--baseline-feature` 列 | 提供时保留 |
| `split` | `group` / `random` / `time` |
| `fold` | 分组切分时为测试组标识；其余为 `holdout` |
| `global_mean` / `direct_extrapolate` / `shrink_calibration` / `ridge` / `lgbm` | 各方法预测值（不适用时为空） |
| `feature_set` | `all` / `safe` / `strict` |

## 4. 环境依赖

- 必需：`pandas`、`numpy`、`scikit-learn`
- 可选：`lightgbm`（未安装或 `--no-lgbm` 时自动跳过 LGBM 列；macOS 若报 `libomp` 缺失，把 `/opt/anaconda3/lib/libomp.dylib` 复制到当前 Python 的 `lib/` 目录）
