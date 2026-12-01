# 复现说明

本文件说明如何重新得到论文中的数值结果，特别是定理 1 的严格下界。所有程序都在 bh_small_m 文件夹中，路径相对于该文件夹。

## 1. 运行环境

计算在 Windows 11、Intel Core Ultra 9 185H（16 核、22 线程）、31.6 GB 内存上完成。软件版本如下。

| 软件 | 版本 |
|---|---|
| Python | 3.11.15 |
| numpy | 2.4.4 |
| scipy | 1.17.1 |
| numba | 0.67.0 |
| python-flint（提供 Arb 区间算术） | 0.9.0 |

下文用 `python` 代指装有上述软件包的 Python 解释器。

## 2. 程序

| 文件 | 内容 |
|---|---|
| blockfdr.py | 单因子区块模型的精确 FDR，留一法向下递推（式 2.1） |
| main/verify_upward.py | 独立的精确 FDR，按 R = k 分解的向上递推 |
| main/cert_arb.py | FDR 的严格下界（定理 1） |
| main/test_cert_arb.py | cert_arb.py 的检验 |
| main/plan_deltas.py | 由一对粗步长试算，为严格下界的各段分配步长 |
| main/deltas_G.json、deltas_I.json、deltas_D.json | G、I、D 所用的各段步长 |
| main/window_dp.py | 窗口上界（命题 4）的有限 q 递推 |
| main/limit_window.py、main/limit_model.py | 窗口上界和 FDR 在 q → 0 时的极限形式 |
| main/halfwindow.py、main/hw_finiteq.py、main/hw_multi.py | 半窗口上界（命题 5），q → 0 与有限 q |
| main/kmin_curve.py、main/fixedq_opt.py | 对 (μ, b0) 或 (μ, b0, β) 的局部优化与最小 K 的二分 |
| main/gpu_mc.py | GPU 直接模拟（分层抽样，需要 PyTorch 与 CUDA） |

## 3. 严格下界的重算

cert_arb.py 的参数依次为 K、m1、q、μ、b0、步长、积分截断 Ymax、模式（lower 为严格下界，mid 为去掉导数项的中点近似），选项 `--deltas` 给出各段步长文件，`--split` 在 y 轴上每隔给定长度加分段点，`--workers` 为进程数，`--log` 为逐组结果文件（中断后用相同参数重新运行会接着计算，全部算完时直接汇总）。参数按十进制字符串或分数精确理解。在 main 文件夹中运行：

| 反例 | 命令（`python cert_arb.py` 之后的参数） | 小段数 | 本机用时 | 应得到的 FDR/q 下界 |
|---|---|---|---|---|
| A | `100 1 1/1000 6.24122827558536 0.435368701424218 1e-4 7 lower` | 140051 | 36 秒（8 进程） | 1.0012876676 |
| E | `150 1 1/100 5.1961 0.3240 1e-4 7 lower` | 140073 | 约 1 分钟（8 进程） | 1.0009675086 |
| H | `400 1 1/20 4.775866 0.222191 5e-5 7 lower` | 280295 | 约 9 分钟（8 进程） | 1.0009328512 |
| F | `86 1 1/1000 6.212166948980419 0.43952739322924966 5e-6 7 lower` | 2800042 | 约 7 分钟（8 进程） | 1.0000358072 |
| J | `124 1 1/100 5.15204 0.328745 5e-6 7 lower` | 2800060 | 约 9 分钟（8 进程） | 1.0000268353 |
| G | `237 1 1/20 4.640486 0.231594 1e-4 7 lower --deltas deltas_G.json` | 14253563 | 约 2.4 小时（8 进程） | 1.0000081574 |
| I | `220 2 1/20 4.563563 0.271154 1e-4 7 lower --deltas deltas_I.json` | 14094831 | 约 2.0 小时（8 进程） | 1.0000101140 |
| B | `100 2 1.0679e-4 7.310522019665308 0.5391889564524895 1e-4 8 lower` | 160046 | 113 秒（3 进程） | 1.0029525414 |
| C | `60 1 3.7004e-12 13.5 0.7929783151673631 1e-4 9.5 lower` | 190029 | 64 秒（3 进程） | 1.0016005306 |
| D | `44 1 1.5084e-133 48.92553491439938 0.9772385088179252 1e-4 27 lower --deltas deltas_D.json --split 0.25` | 606701 | 128 秒（3 进程） | 1.0001014006 |

表中用时取自 2026-11-27 的运行记录（main/certarb_results.log 与 certarb_results3.log），括号里是并行进程数。每行都应同时报告 `dropped=0`。输出中的 `Delta` 是双精度临界值与精确临界值之差的上界，`adj` 是由此从结果中扣除的量。全部最终输出汇总在 main/certarb_final_reaggregated.log。逐组结果文件 main/certarb_*.chk 体积很大（G、I 各约 125 MB），不随论文提供；用上表命令可以重新生成。

各段步长文件由 plan_deltas.py 从一对粗算结果得到。以 G 为例，先运行 `237 1 1/20 4.640486 0.231594 1e-4 7 lower --log certarb_G_cal_lower.chk` 与 `... 1e-4 7 mid --log certarb_G_cal_mid1e-4.chk`，再运行 `python plan_deltas.py certarb_G_cal_lower.chk certarb_G_cal_mid1e-4.chk 237 1 1/20 4.640486 0.231594 7 1e-4 <目标损失与 q 之比> <步长上限> deltas_G.json`。步长只影响下界的大小，不影响它是否成立，所以重算时也可以直接使用随附的 deltas 文件。

## 4. 检验

`python test_cert_arb.py a b c d e f g` 运行 cert_arb.py 的全部检验：小 K 时下界不超过精确值、b0 = 0 时与 (K − m1)/K 比较、中点版本与精确值一致、导数上界不小于抽样得到的导数、交给递推的双精度数不大于高精度重算的区间下端点等。`python ../test_blockfdr.py` 检验留一法递推与完全穷举的一致性。

## 5. 精确值

表 1 的精确值一列可以用两种递推分别重算。留一法递推：

```
python -c "import sys; sys.path.insert(0, '..'); import blockfdr as B; print(B.fdr_block([99, 1], [0.0, 6.24122827558536], [0.435368701424218, 1.0], [True, False], 0.001, n_gl=24, L=12.0) / 0.001)"
```

应得到 1.0014796153。向上递推见 main/verify_upward.py 中的 `fdr_total(K, m1, q, mu, b0, n_gl)`，例如 `fdr_total(100, 1, 0.001, 6.24122827558536, 0.435368701424218, n_gl=12) / 0.001` 给出同一个值。

## 6. 一般高斯备择与固定 q 的窗口阈值

论文表 2、表 3 和表 B6 的数值来自两个搜索程序，在 main 文件夹中运行：

| 内容 | 命令 | 本机用时（16 进程） | 输出 |
|---|---|---|---|
| 固定 q 的窗口阈值（q = 0.05、0.01、0.001，m1 = 1–4） | `python search8_window_fixedq.py --procs 16` | 12 分钟 | search8.log、search8.jsonl |
| q = 0.001、K = 85 和 86 时对一般单个高斯备择 (μ, b0, β) 求最大值 | `python search7_general_alt.py --K 85 86 --procs 16` | 21 分钟 | search7.log、search7.jsonl |
| 阈值以下每个 K 的窗口上界（初稿表 B4），以及两个同侧备择时 K = 218–220 的半窗口上界复算 | `python search8_allK.py --procs 16` | 33 分钟 | search8_allK.log、search8_allK.jsonl |

两个程序都先复算已知值作为检验（K = 86、β = 1 时的 1.0000449490，q = 0.01、K = 20 时窗口上界的 0.975447），结果写在各自日志的开头。μ ∈ [0, 3] 的补充网格、β 接近 1 时的积分精度核验、载荷 b 接近 1 时窗口上界与解析极限的比较，输出分别在 main/search7_smallmu.log、main/search7_quadcheck.log 和 main/search8_b1check.log；COUNTEREXAMPLES.md 的"第 7、8 项数值搜索"一节汇总了全部结果。
