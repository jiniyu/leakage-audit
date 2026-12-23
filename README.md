<div align="center">
  <h1>Leakage Audit</h1>
  <p><strong>先审计，再建模 —— 通用时间/分组泄漏审计与基线稳健性评估工具。</strong></p>
  <p>截止后编辑检查 · 随机 vs 留一分组 vs 时间切分 · 可疑特征消融 · 收缩校准 · 可复现报告</p>
  <p>
    <img src="https://img.shields.io/badge/python-3.9%2B-blue?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+">
    <img src="https://img.shields.io/badge/output-Markdown%20%2B%20JSON%20%2B%20CSV-orange?style=flat-square" alt="Output">
    <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="MIT">
  </p>
</div>

给「早期特征 → 后期标签」这类建模任务做的审计器。输入一张 CSV 和列名配置，它会把最容易让结论虚高的四件事一次性查清楚：**特征在预测截止时刻是否可知**、**随机切分是否虚高**、**可疑特征是否带来虚假增益**、**复杂模型是否真的跑得赢简单基线**。

它会输出一份带风险等级和处置建议的 Markdown 报告、一份可归档的 JSON、以及逐行预测明细，方便你复核每一个数字。

---

## 教程导航

| 步骤 | 你要做的事 | 做完的标志 |
| :--- | :--- | :--- |
| [第一步](#第一步准备环境) | 安装依赖、跑通演示数据 | 看到 4 条风险提示 |
| [第二步](#第二步准备输入表) | 按字段约定整理自己的 CSV | 确认标签列、分组列、特征列 |
| [第三步](#第三步选审计项与参数) | 按参数表拼命令 | 确定好完整命令 |
| [第四步](#第四步运行与读报告) | 生成报告并按判读顺序下结论 | 能解释每个 `HIGH` 风险 |
| [第五步](#第五步按结论修正建模) | 严格口径重算、消融、退回基线 | 报告里风险清零或有据可查 |
| [参考](#参考资料) | 查方法论与完整字段表 | — |

---

## 第一步：准备环境

> **目标**：装好依赖，并用内置演示数据跑通一次，看工具能查出什么。

```bash
python --version    # 需 3.9+
pip install pandas numpy scikit-learn
# 可选：pip install lightgbm（装了会自动加入 LGBM 对比；不装或加 --no-lgbm 也能跑）
```

**生成演示数据并审计**：

```bash
# 1) 生成 150 行 / 5 组的合成表，故意植入截止后编辑、点赞泄漏、组间漂移
python scripts/make_demo_data.py --out examples/demo_table.csv

# 2) 一键审计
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

**如何确认成功**：终端打印类似

```
[leakage-audit] 已输出 audit_out/report.md、report.json、predictions.csv
[leakage-audit] 触发 4 条规则：HIGH:POST_CUTOFF_EDIT_RATE, HIGH:RANDOM_GROUP_GAP, MEDIUM:SUSPECT_FEATURE_GAIN, ...
```

打开 `audit_out/report.md`，能看到风险清单、可得性诊断、三种切分 × 三套特征集 × 五种方法的 RMSE 对照表、以及单变量收缩校准系数。

> [!NOTE]
> macOS 上若安装 `lightgbm` 后导入报 `libomp` 缺失，执行 `cp /opt/anaconda3/lib/libomp.dylib <你的python>/lib/`；或直接用 `--no-lgbm` 跳过。

---

## 第二步：准备输入表

> **目标**：把数据整理成一张 CSV，确认哪些列是标签、分组、特征、时间、截止与修改时刻。

**最少只需三列**：标签、分组、至少一个特征。其余列按你想启用的审计项补充。

| 列类别 | 示例 | 格式要求 | 对应参数 |
| :--- | :--- | :--- | :--- |
| 标签 | `late_rate` | 连续数值，非 NaN | `--label` |
| 分组 | `app_id` | 整数或字符串，同一实体的多行共享该值 | `--group` |
| 特征 | `early_rate`, `log_len` | 数值；有缺失的行会被剔除 | `--features` |
| 时间 | `start` | 可排序的 Unix 秒或日期字符串 | `--time` |
| 截止时刻 | `cutoff_ts` | Unix 秒（预测允许的最后一刻） | `--cutoff` |
| 修改时刻 | `edit_ts` | Unix 秒（记录最后被修改的时间） | `--edit` |
| 编辑比例 | `edit_rate` | 0~1 或 0~100（段级"截止后被编辑的比例"） | `--edit-rate` |
| 窗口长度 | `window_days` | 天（浮点） | `--window-days` |
| 严格特征 | `early_rate_strict` | 数值（剔除截止后变更样本后重算） | `--strict-features` |

**如何确认成功**：用 pandas 读进来，确认 `label` 列是数值、`group` 列至少有几个不同取值：

```python
import pandas as pd
df = pd.read_csv("your_table.csv")
print(df.shape, df["app_id"].nunique(), df["late_rate"].describe())
```

---

## 第三步：选审计项与参数

> **目标**：按手头数据决定启用哪些检查，拼出一条完整命令。

按「必填 → 推荐 → 进阶」顺序加参数：

```bash
# 最小可跑：只做留一分组 + 随机切分对照
python scripts/leakage_audit.py --data your_table.csv \
  --label late_rate --group app_id \
  --features early_rate,log_len,log_playtime

# 推荐：加时间切分、截止后编辑检查、可疑特征消融、基线校准
python scripts/leakage_audit.py --data your_table.csv \
  --label late_rate --group app_id --time start \
  --cutoff cutoff_ts --edit edit_ts \
  --features early_rate,log_len,log_playtime,votes_up \
  --baseline-feature early_rate --suspect votes_up \
  --out-dir audit_out
```

### 参数字段表

所有参数都有明确含义；除 `--data`、`--label`、`--group`、`--features` 外均可选。

| 参数 | 含义 | 类型 | 是否必填 | 默认值 | 可选值 / 格式要求 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `--data` | 输入 CSV 路径 | 路径 | 是 | — | 存在的 CSV 文件 |
| `--label` | 目标列名 | 字符串 | 是 | — | 连续数值列 |
| `--group` | 分组列名 | 字符串 | 是 | — | 如 `app_id` / `user_id` |
| `--features` | 特征列名列表 | 字符串 | 是 | — | 逗号分隔，至少 1 列 |
| `--time` | 时间/排序列 | 字符串 | 否 | 无 | 提供后启用时间切分（前 75% / 后 25%） |
| `--cutoff` | 预测截止时刻列 | 字符串 | 否 | 无 | 与 `--edit` 成对生效，Unix 秒 |
| `--edit` | 最后修改时刻列 | 字符串 | 否 | 无 | 与 `--cutoff` 成对生效，Unix 秒 |
| `--edit-rate` | 截止后编辑比例列 | 字符串 | 否 | 无 | 段级检查，0~1 或 0~100 |
| `--window-days` | 标签观察窗口长度列 | 字符串 | 否 | 无 | 单位：天 |
| `--baseline-feature` | 基准特征列 | 字符串 | 否 | 无 | 须在 `--features` 中；用于外推与收缩校准 |
| `--suspect` | 可疑特征列 | 字符串 | 否 | 无 | 逗号分隔，须在 `--features` 中 |
| `--strict-features` | 严格口径特征列 | 字符串 | 否 | 无 | 逗号分隔，替代全特征做第三组对照 |
| `--primary-method` | 逐折平均 RMSE 所用模型 | 枚举 | 否 | `ridge` | `ridge` / `lgbm` / `shrink_calibration` |
| `--alpha` | Ridge 正则强度 | 浮点数 | 否 | `10.0` | 正数 |
| `--bins` | 分箱校准箱数 | 整数 | 否 | `10` | ≥ 2 |
| `--seed` | 随机种子 | 整数 | 否 | `42` | 任意整数 |
| `--no-lgbm` | 禁用 LightGBM | 开关 | 否 | 关 | 出现即生效 |
| `--out-dir` | 输出目录 | 路径 | 否 | `audit_out` | 不存在会自动创建 |

**如何确认成功**：先跑最小命令，确认没有 `输入表缺少列` 报错并能生成 `report.md`。

---

## 第四步：运行与读报告

> **目标**：生成报告，按正确顺序读结论，不被随机切分的乐观数字误导。

运行后在 `--out-dir` 下得到三个文件：

| 文件 | 用途 |
| :--- | :--- |
| `report.md` | 给人看的审计报告：风险清单、可得性诊断、对照表、校准 |
| `report.json` | 结构化结果，便于归档或接入实验记录 |
| `predictions.csv` | 逐行预测明细，可自行复核每个 RMSE |

**判读顺序**（报告末尾也附了同样的清单）：

1. **先看 `HIGH` 风险**：`POST_CUTOFF_EDIT*` 说明特征可能混入未来信息；`RANDOM_GROUP_GAP` 说明随机切分虚高。
2. **只读 `group` 与 `time` 两列**，把 `random` 当泄漏探测器，不当结论。
3. **对比 `all` / `safe` / `strict`**：去掉可疑特征后更好 → 直接删；加入可疑特征后更好 → 先证明预测时刻可知，否则是泄漏。
4. **看复杂模型是否跑赢 `global_mean` 与 `shrink_calibration`**：赢不了就别上复杂模型。
5. **看校准系数与 ECE**：`b < 1` 表示早期极端值要向均值收缩；ECE 越小越可信。

---

## 第五步：按结论修正建模

> **目标**：把审计发现落实到数据与模型，而不是只留一份报告。

| 审计发现 | 对应动作 |
| :--- | :--- |
| `POST_CUTOFF_EDIT` / `POST_CUTOFF_EDIT_RATE` | 在预测截止时刻重算特征，或剔除截止后被修改的样本，生成 `*_strict` 列后把 `--strict-features` 加进命令重跑 |
| `RANDOM_GROUP_GAP` | 分组切分（留一分组或按组 KFold），保证同一实体完整落在同一折 |
| `TIME_DRIFT` | 按 `--time` 排序做时间切分，并报告分时段性能 |
| `SUSPECT_FEATURE_GAIN` | 逐列标注可知性；无法证明截止前可知则移出特征集 |
| `NEAR_LABEL_PROXY` | 检查该字段生成时刻，若晚于截止则剔除 |
| 简单基线胜出 | 交付 `shrink_calibration` 等可解释基线，把复杂模型留给后续有信号的场景 |

---

## 参考资料

- [`references/methodology.md`](references/methodology.md) — 各规则的统计依据、基线与校准方法论、判读顺序。
- [`references/field_spec.md`](references/field_spec.md) — 全部参数、输入 CSV 约定、输出文件与字段表。
- [`examples/demo_table.csv`](examples/demo_table.csv) — 150 行 / 5 组演示表，含植入泄漏。

---

## 目录结构

```
leakage-audit/
├── SKILL.md                     # Skill 定义与工作流
├── scripts/
│   ├── leakage_audit.py         # 主审计 CLI
│   └── make_demo_data.py        # 带植入泄漏的合成数据生成器
├── examples/
│   └── demo_table.csv           # 150 行演示表
├── references/
│   ├── methodology.md           # 审计方法论与判读顺序
│   └── field_spec.md            # 参数与字段规范
├── requirements.txt
└── README.md
```

## 许可

MIT License.
