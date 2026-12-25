# 面向红外运动小目标位置预测的位移输出型模糊逻辑系统

[English](README.md) | **简体中文**

本仓库为 **ICISPC 2027** 录用会议论文的官方实现与完整复现代码包：

> **A Displacement-Output Fuzzy Logic Predictor for Infrared Small-Target Position**  
> Xiaoyu Ren（任笑宇）, Guangjiao Zhou（周广娇）, Zhanfeng Zhao（赵占锋）\*  
> *哈尔滨工业大学（威海）电子与信息工程学院，山东威海 264209*

---

## 方法简介

在红外暗弱小目标跟踪回路中，基于当前帧观测预测下一帧位置可用于缩小关联波门、抑制邻近杂波并在短时遮挡/漏检期间维持航迹。针对嵌入式节点对**低开销、小样本、可解释与安全退化**的要求，本文提出一种紧凑的**五输入、双输出位移型模糊逻辑系统（FLS）**：

- **输入–输出契约**：将 5 维局部描述子——目标 $3\times 3$ 邻域方差 $v_t$、均值 $m_t$、相对于 $7\times 7$ 背景环的局部对比度 $c_t$，以及上一帧位移 $(\Delta x_t, \Delta y_t)$——映射为下一帧位移 $\hat{\mathbf{y}}_t = (\Delta \hat{x}_{t+1}, \Delta \hat{y}_{t+1})$，再经积分 $\hat{\mathbf{P}}_{t+1} = \mathbf{P}_t + \hat{\mathbf{y}}_t$ 得到预测位置。
- **精确安全退化极限**：由于输入不含绝对坐标且输出采用零中心先验，当岭正则系数 $\lambda \to \infty$ 时，后件权重解析收缩至 $\mathbf{0}$，模型精确退化为强基线**持久性预测（Persistence，$\hat{\mathbf{P}}_{t+1}=\mathbf{P}_t$）**，在近静止序列上绝不产生有害外推。
- **闭式求解 + 验证门控因果 RLS 在线更新**：前件由最近邻聚类增量生成高斯隶属函数；后件由岭最小二乘闭式求解，并通过验证集门控（相对离线提升 $>0.5\%$ 方开启）的因果递推最小二乘（RLS）跟踪长时运动尺度漂移。
- **微控制器级开销**：模型仅含 **32–266 条规则**（384–3192 个参数，`float32` 下 $\le 12.8\text{ kB}$），单核 CPU（NumPy）每帧耗时 **0.01–0.28 ms**；在无硬件浮点单元（FPU）的 **16 MHz Arduino UNO**（ATmega328P）上，32 规则模型实测推理耗时 **13.7 ms/帧**（占 30 fps 帧预算的 41%）。

---

## 目录结构

```text
fls-ir-predictor2027/
├── config.py                        # 数据路径、序列列表、局部窗口参数、固定随机种子
├── reproduce_all.py                 # 一键复现总入口（自动运行论文全部表格与插图）
├── requirements.txt                 # 极简 Python 依赖（numpy, Pillow, matplotlib）
├── src/
│   ├── data.py                      # ATR-MIRSDT 标签解析与 3x3 / 7x7 局部特征提取
│   ├── nudt.py                      # NUDT-MIRSDT 图像及单像素质心掩码特征提取
│   ├── fls.py                       # Wang 型模糊基函数预测器（最近邻聚类、岭最小二乘、因果 RLS）
│   ├── baselines.py                 # Persistence, CV, Ridge Linear (+RLS), RBF-KRR, CV Kalman, MLP
│   ├── experiment.py                # 60/20/20 时间连续切分（段间 3 帧 gap）与零中心标准化
│   └── metrics.py                   # 欧氏定位误差与统计汇总
├── scripts/
│   ├── 01_dataset_stats.py          # 复现 Table 1：ATR-MIRSDT 6 条典型序列统计特征
│   ├── 02_main_comparison.py        # 复现 Table 2：10 种预测方法在 6 条序列上的主对比
│   ├── 03_lambda_path.py            # 复现 §3.4：岭正则化连续收缩路径
│   ├── 04_ablations.py              # 复现 Table 3 & §5.4：输入维度消融、前/后件消融及聚类半径扫描
│   ├── 05_online_sensitivity.py     # 复现 §5.4：在线 RLS (λ_f, p_0) 敏感性与逐帧误差曲线
│   ├── 06_robustness_and_cost.py    # 复现 Table 4 & §5.4：小样本比例、输入噪声稳健性与 CPU 耗时
│   ├── 07_cross_sequence.py         # 复现 §5.5：留一序列跨场景迁移实验
│   ├── 08_extended_atr18.py         # 复现 §5.1：ATR-MIRSDT 全部 18 条可用序列评测
│   ├── 09_multisplit.py             # 复现 §5.1：5 次随机连续切分稳健性检验
│   ├── 10_nudt_benchmark.py         # 复现 §5.1：NUDT-MIRSDT 113 条可用序列独立基准评测
│   └── 11_make_figures.py           # 复现 Fig. 1（系统架构图）与 Fig. 2（门控收益与 data19 误差曲线）
├── data_cache/                      # ATR-MIRSDT 派生 5 维标量特征缓存（18 个 .npz，共 273 KB）
├── data_cache_nudt/                 # NUDT-MIRSDT 派生 5 维标量特征缓存（120 个 .npz，共 454 KB）
├── arduino/                         # §5.4 嵌入式 16 MHz Arduino UNO 固件与串口实测脚本
│   ├── fls_predictor/               # Arduino 固件 (.ino) 与 PROGMEM 模型头文件（32 / 68 规则）
│   ├── export_arduino.py            # 将训练好的 .npz 模型导出为 PROGMEM C 头文件
│   ├── eval_arduino.py              # 通过串口发送 960 帧测试样本测量板载推理耗时与数值一致性
│   └── BENCHMARK_RESULTS.md         # 板载实测完整统计记录
└── results/                         # 自动生成的 CSV/Markdown 表格与 PDF/PNG 论文插图
```

---

## 快速开始（开箱即用复现）

### 1. 安装依赖

推荐使用 **Python 3.9+**，无需 GPU 或 PyTorch/TensorFlow 等深度学习框架：

```bash
git clone https://github.com/breakeryu/fls-ir-predictor2027.git
cd fls-ir-predictor2027
pip install -r requirements.txt
```

### 2. 一键复现全部结果

按照论文 *Data Availability* 的说明，仓库已附带提取后的**轻量级 5 维标量派生特征缓存**（`data_cache/` 与 `data_cache_nudt/`，合计约 730 KB，**不包含任何原始图像**）。克隆后可直接复现全部结果：

```bash
# 快速模式（约 1 分钟）：复现 6 条主序列的 Table 1-4、§3.4/§5.3-5.5 全部数值及 Fig. 1-2
python reproduce_all.py --fast

# 完整模式（约 5-8 分钟）：额外运行 18 序列 ATR 全量评测、5 次随机切分与 113 序列 NUDT 评测
python reproduce_all.py
```

运行完成后，所有表格（`.csv` 与可直接阅读的 `.md`）输出在 `results/tables/`，矢量与位图插图（`.pdf` 与 `.png`）输出在 `results/figures/`。

---

## 原始数据集获取与特征重提取

如需从原始图像帧重新提取 5 维局部外观/运动特征，请从以下官方公开渠道下载论文引用的两个基准数据集：

1. **ATR-MIRSDT**（回丙伟等，《中国科学数据》2020：*地/空背景下红外图像弱小飞机目标检测跟踪数据集*）
   - 论文 DOI：<https://doi.org/10.11922/csdata.2019.0074.zh>
   - 官方数据下载页（Science Data Bank 科学数据银行）：<https://doi.org/10.11922/sciencedb.902>
2. **NUDT-MIRSDT**（Li et al., *IEEE TNNLS* 2025 — DTUM）
   - 官方 GitHub 仓库（含网盘下载链接）：<https://github.com/TinaLRJ/Multi-frame-infrared-small-target-detection-DTUM>

### 目录放置格式

将下载解压后的数据集放入 `./data/` 目录（或通过环境变量 `ATR_MIRSDT_ROOT` 与 `NUDT_ROOT` 指定路径）：

```text
data/
├── ATR-MIRSDT/
│   ├── data_label/
│   │   ├── data1.txt
│   │   ├── data4.txt
│   │   └── ...
│   ├── data1/
│   │   ├── 0.bmp
│   │   ├── 1.bmp
│   │   └── ...
│   └── ...
└── NUDT-MIRSDT/
    ├── Sequence1/
    │   ├── images/
    │   │   ├── 00001.png ... 00100.png
    │   └── masks_centroid/
    │       ├── 00001.png ... 00100.png
    └── ...
```

随后附带 `--rebuild` 参数即可从原始 `.bmp` / `.png` 图像重新计算所有特征缓存并运行复现：

```bash
# Windows PowerShell
$env:ATR_MIRSDT_ROOT = "D:\datasets\ATR-MIRSDT"
$env:NUDT_ROOT = "D:\datasets\NUDT-MIRSDT"
python reproduce_all.py --rebuild

# Linux / macOS
export ATR_MIRSDT_ROOT=/path/to/ATR-MIRSDT
export NUDT_ROOT=/path/to/NUDT-MIRSDT
python reproduce_all.py --rebuild
```

---

## 论文图表与脚本一一对应表

| 论文位置 | 实验内容 | 单独运行命令 | 输出文件 | 论文对应核心数值 |
|---|---|---|---|---|
| **Table 1** (§4.1) | 6 条 ATR-MIRSDT 主序列统计 | `python scripts/01_dataset_stats.py` | `results/tables/table1_sequences.md` | 帧数、目标数、平均/最大步长 (0.27–2.76 px) |
| **Table 2** (§5.1) | 主对比实验（10 方法 × 6 序列） | `python scripts/02_main_comparison.py` | `results/tables/table2_main.md` | Persistence `0.923` → FLS `0.875` → **FLS+RLS `0.784` px** (−15.1%) |
| **Section 3.4** | 岭正则化收缩路径验证 | `python scripts/03_lambda_path.py` | `results/tables/lambda_path.md` | $\lambda = 0.01, 1, 1000 \to 0.971, 0.860, 0.923\text{ px}$ |
| **Table 3** (§5.3) | 输入子集与前/后件消融实验 | `python scripts/04_ablations.py` | `results/tables/table3_ablation.md` | 仅运动 `0.806`，仅外观 `0.907`，全输入 `0.784`；聚类均值后件 `1.977` |
| **Section 5.4** | 聚类半径与规则数扫描 | `python scripts/04_ablations.py` | `results/tables/rules_sweep.csv` | $r \in [0.15, 2.0]$ 规则数与误差变化规律 |
| **Section 5.4** | 在线 RLS $(\lambda_f, p_0)$ 敏感性 | `python scripts/05_online_sensitivity.py` | `results/tables/online_summary.md` | `data4` 最优 `0.738 px`，`data19` 最优 `1.239 px` |
| **Section 5.4** | CPU 单帧推理耗时与参数量 | `python scripts/06_robustness_and_cost.py` | `results/tables/complexity.md` | 32–266 规则 (384–3192 参数)，耗时 $\le 0.28\text{ ms/帧}$ |
| **Table 4** (§5.5) | 小样本比例 (100%–10%) 与输入噪声 | `python scripts/06_robustness_and_cost.py` | `results/tables/table4_robustness.md` | 25% 样本下 FLS+RLS `0.849` 仍优于 Persistence `0.923`；噪声 `0.793` |
| **Section 5.5** | 留一序列跨场景迁移实验 | `python scripts/07_cross_sequence.py` | `results/tables/cross_sequence.md` | 跨序列宏平均 `1.053 px`（验证模型为逐场景学习器） |
| **Section 5.1** | ATR-MIRSDT 全部 18 条可用序列 | `python scripts/08_extended_atr18.py` | `results/tables/extended_atr18.md` | Persistence `0.981`，Linear `1.029`，**FLS+RLS `0.852` px** (−13.1%) |
| **Section 5.1** | 5 次重复随机连续切分 | `python scripts/09_multisplit.py` | `results/tables/multisplit.md` | FLS+RLS `0.804 ± 0.536` vs. Persistence `0.930 ± 0.688` px |
| **Section 5.1** | NUDT-MIRSDT 113 条序列独立评测 | `python scripts/10_nudt_benchmark.py` | `results/tables/nudt_summary.md` | Persistence `0.698` → FLS+RLS `0.556` (−20.4%)；Linear+RLS `0.513` |
| **Figures 1 & 2** | 系统架构图与逐帧误差分析图 | `python scripts/11_make_figures.py` | `results/figures/fig1_*.pdf`, `fig2_*.pdf` | 架构流程图、门控收益柱状图与 `data19` 漂移跟踪曲线 |
| **Section 5.4** | 16 MHz Arduino UNO 硬件实测 | `arduino/fls_predictor/fls_predictor.ino` | `arduino/BENCHMARK_RESULTS.md` | 32 规则 `13.7 ms/帧` (30 fps 预算的 41%)；68 规则 `32.1 ms/帧` |

---

## Arduino UNO 嵌入式硬件评测（Section 5.4）

如需在 **Arduino UNO（ATmega328P @ 16 MHz）** 开发板上复现微控制器耗时测试：

1. 将训练好的 FLS 模型（如 32 规则的 `data19` 或 68 规则的 `data7`）导出为 `PROGMEM` 头文件：
   ```bash
   python arduino/export_arduino.py data19 --out arduino/fls_predictor/model.h
   ```
2. 使用 Arduino IDE 打开 `arduino/fls_predictor/fls_predictor.ino` 并烧录至开发板（模型参数表全部存于 Flash `PROGMEM`，2 KB SRAM 中仅保留单帧激活向量）。
3. 安装串口依赖 `pip install pyserial`，流式发送 6 条序列共 960 个测试帧进行板载计时与精度比对：
   ```bash
   python arduino/eval_arduino.py --port COM3 --model data19
   ```
完整的硬件实测记录见 [`arduino/BENCHMARK_RESULTS.md`](arduino/BENCHMARK_RESULTS.md)。

---

## 引用格式

如果本仓库的代码或适用边界分析对您的研究有所帮助，欢迎引用我们的论文：

```bibtex
@inproceedings{ren2027displacement,
  title     = {A Displacement-Output Fuzzy Logic Predictor for Infrared Small-Target Position},
  author    = {Ren, Xiaoyu and Zhou, Guangjiao and Zhao, Zhanfeng},
  booktitle = {Proceedings of the International Conference on Imaging, Signal Processing and Communications (ICISPC)},
  publisher = {IOS Press},
  year      = {2027}
}
```

使用相关数据集时，也请同时引用 **ATR-MIRSDT**（`doi:10.11922/csdata.2019.0074.zh`）与 **NUDT-MIRSDT**（`doi:10.1109/TNNLS.2023.3331004`）原始论文。

---

## 致谢与开源协议

本研究受山东省重大科技创新工程项目（Grant No. 2022ZLGX04）资助。代码基于 [MIT License](LICENSE) 开源。
