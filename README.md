# 当代人工智能作业四：Seq2Seq 序列生成

在 **Multi30k** 数据集上实现英文→德文翻译，对比 **RNN Seq2Seq**、**RNN+Bahdanau Attention** 与**从零实现的 Transformer Seq2Seq**，并在测试集上用 BLEU / ROUGE-L / BERTScore 统一评估。

> GitHub 仓库：https://github.com/4a2b2/lab4

本仓库在基础实验之上完成了两个改进闭环：① 为 Transformer 增量/beam 解码实现 KV cache 并验证逐 token 输出完全一致与加速；② 统一三模型 checkpoint/解码协议，并完成 beam 宽度 × 长度惩罚网格与 BERTScore 对照实验。

## 目录结构

```
.
├── code/                      # 源代码（提交时包含）
│   ├── config.py              # 超参数、路径、随机种子
│   ├── tokenizer.py           # 轻量正则分词器 + 词表
│   ├── data.py                # 数据下载/预处理/词表/DataLoader
│   ├── models.py              # 三种模型实现（Transformer 含 KV cache）
│   ├── train.py               # 训练循环（损失、验证 BLEU、梯度范数、计时）
│   ├── evaluate.py            # beam search 解码 + BLEU/ROUGE-L/BERTScore
│   ├── main.py                # 训练入口
│   ├── test_all.py            # 统一协议测试集评估（默认 avg(best,last) + beam K=5, α=0.6）
│   ├── verify_kv_cache.py     # KV cache 正确性与解码加速验证（全测试集逐句比对）
│   ├── run_grid.py            # 三模型贪心基线 + Transformer beam/α 解码网格
│   ├── make_figures.py        # 基础图表 + 训练总览/KV cache/解码网格图
│   ├── build_report.py        # 按模板重建 report.docx
│   └── results/               # 小型结果 JSON（随仓库提交，便于核对；日志不提交）
├── figures/                   # 生成的图表（report 引用）
├── report.pdf                 # 实验报告（按模板，8 页）
├── report.docx                # 实验报告可编辑源文件
├── requirements.txt
└── README.md
```

`code/checkpoints/`、`code/results/data_cache.pkl` 与日志不随仓库提交；小型结果 JSON（`test_metrics.json`、`test_protocol.json`、`decoding_grid.json`、`kv_cache_verification.json`、`predictions.json`、`*_meta.json`、`*_log.json`）已纳入版本管理，便于核对报告中的数值。

## 环境

- Python 3.10+（开发环境 Python 3.13）
- 依赖见 `requirements.txt`，安装：

```bash
pip install -r requirements.txt
```

> 说明：`torch` 为 CPU 版本；如有 GPU 请安装对应 CUDA 版本，代码会自动使用 `cuda`。

国内网络访问 HuggingFace 较慢/超时，建议设置镜像（数据与 BERTScore 模型都从 HuggingFace 下载）：

```bash
# Linux / macOS
export HF_ENDPOINT=https://hf-mirror.com
# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

## 复现步骤

在 `code/` 目录下依次执行（确保已设置 `HF_ENDPOINT`）：

```bash
# 1. 训练三个模型（RNN / RNN+Attention / Transformer），CPU 上约需 4~5 小时
python main.py --all
# 也可单独训练：python main.py --model rnn | attn | transformer

# 2. 统一协议测试集评估：三模型统一 avg(best,last) 权重、beam K=5、长度惩罚 0.6
#    生成 results/test_metrics.json、test_protocol.json、predictions.json
python test_all.py --ckpt avg --beam 5 --length-penalty 0.6

# 3. KV cache 正确性与加速验证（测试集 1000 句逐句比对贪心与 beam）
python verify_kv_cache.py

# 4. 统一贪心基线 + Transformer beam K∈{1,3,5,8} × α∈{0,0.6,1.0} 网格
#    BERTScore 默认对贪心、默认 (5,0.6)、BLEU-4 最优配置计算；默认配置可复用 test_all 结果
python run_grid.py --bertscore selected

# 5. 生成图表（含训练总览、KV cache 加速图、beam 网格图）
python make_figures.py

# 6. 按模板重建报告 docx（用 Word 打开后另存为 report.pdf）
#    需先将课程模板 report.docx 放在项目根目录；脚本会以它作为样式载体并原地覆盖，
#    因此提交包中只保留最终 report.pdf（第 6 步仅适用于保留了该 docx 的工作目录）
python build_report.py
```

> 上述脚本中 BERTScore（`microsoft/deberta-large-mnli`，CPU）耗时较长：`test_all.py` 评估 3 个模型约 10~18 分钟（受 CPU 负载影响），`run_grid.py` 已复用默认配置结果，只对贪心和最优配置补算。

## 关键配置（见 `code/config.py`）

| 项目 | 取值 |
|---|---|
| 数据集 | bentrevett/multi30k（train 29000 / valid 1014 / test 1000，划分不改动） |
| 分词 | 正则分词（小写 + 标点切分），词表仅在训练集构建，min_freq=2 |
| 特殊符号 | `<pad>` `<unk>` `<sos>` `<eos>`，max_len=48（训练目标含 `<sos>/<eos>`，解码上限 49） |
| 优化器 | Adam(lr=1e-3, weight_decay=1e-4)，梯度裁剪 max_norm=1.0 |
| 学习率调度 | ReduceLROnPlateau(factor=0.5, patience=2) |
| 模型规模 | RNN: E=H=128, 1层 1.96M；Attention: 5.06M；Transformer: d=128,h=4,ffn=256, 2+2层 2.43M |
| 统一评估 checkpoint | `avg(best,last)`：三模型一致，训练结束另存为 `*_swa.pt` 兼容权重（`--ckpt swa` 与 `avg` 等价；Attention/Transformer 的 best 与 last 文件相同） |
| 解码策略 | Transformer 默认启用 KV cache；beam search（NUM_BEAMS=5，长度惩罚 α=0.6；设为 1 退回贪心） |
| 评估指标 | BLEU-1/2/4 (sacrebleu)、ROUGE-L (rouge_score，Unicode 感知分词保留德语变音字母，不使用英文词干)、BERTScore (microsoft/deberta-large-mnli，默认参数，Average F1) |
| 随机种子 | 42（保证可复现） |

## 改进实验与结果

### 1. 统一协议后的三模型测试集结果（avg(best,last) + Beam K=5, α=0.6）

| 模型 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |
|---|---|---|---|---|---|
| RNN | 49.31 | 34.22 | 18.34 | 49.31 | 68.00 |
| RNN+Attention | 56.34 | 43.06 | 27.25 | 58.57 | 72.85 |
| Transformer | 62.28 | 48.80 | 31.98 | 60.94 | 75.55 |

### 2. Transformer KV cache（`verify_kv_cache.py`，完整测试集 1,000 句，CPU）

| 解码方式 | 未缓存 (s) | KV cache (s) | 加速比 | 逐句输出一致 |
|---|---|---|---|---|
| 贪心 K=1 | 23.55 | 9.67 | 2.44× | 1000/1000 |
| Beam K=5, α=0.6 | 64.61 | 27.36 | 2.36× | 1000/1000 |

实现要点（`code/models.py`）：`MultiHeadAttention` 支持 `past_kv/use_cache`；解码器每层缓存自注意力与交叉注意力 K/V；`PositionalEncoding` 按绝对位置 `offset` 注入；beam 每步按 `parent` 用 `_reorder_cache` 同步重排缓存；`translate(..., use_cache=True/False)` 两条路径在贪心与 beam 下逐句完全一致。

### 3. 解码网格（`run_grid.py`，Transformer，测试集 1,000 句）

- 统一权重下的贪心基线：RNN 16.66 / Attention 24.45 / Transformer 29.04（BLEU-4）。
- 默认 Beam K=5, α=0.6：Transformer 31.98 / 60.94（BLEU-4 / ROUGE-L）。
- 网格（K∈{1,3,5,8}，α∈{0,0.6,1.0}）中：BLEU-4 最优为 **K=8, α=0.6（32.25，ROUGE-L 60.98，BERTScore 75.60）**；ROUGE-L 最优为 **K=8, α=1.0（61.09）**。BERTScore 仅对贪心（74.59）、默认 (5,0.6)（75.55）与 BLEU-4 最优配置计算，其余配置只算 BLEU/ROUGE。相对默认 (5,0.6) 增益有限（约 +0.26 BLEU-4、+0.05 BERTScore），而解码耗时由约 21s 增至约 35s，因此默认 (5,0.6) 综合性价比最高。
- K=5 时 α 由 0 增至 1.0：BLEU-4 32.09→31.79，ROUGE-L 60.87→61.00，说明长度惩罚对不同指标方向不同。

## 说明

- 词表与预处理数据缓存在 `code/results/data_cache.pkl`，二次运行无需重新下载；缓存内记录数据集/分词配置指纹，修改 `MIN_FREQ`、`MAX_LEN` 等配置后会自动重建。
- `test_all.py` 在非默认协议（非 `avg`、非 K=5/α=0.6 或跳过 BERTScore）下将结果写入带协议后缀的独立文件，不覆盖报告依据；默认协议下若已有结果协议一致，部分模型重评结果会合并进主结果 `test_metrics.json` 等，否则仅全量评估三模型时覆盖主结果。
- BERTScore 首次运行会下载 `microsoft/deberta-large-mnli` 权重（约 1.5GB），请确保网络可用（或配置上述镜像）。
- 报告 PDF 请保持与 `report.docx` 同步；重建报告后需用 Word 重新导出 `report.pdf`（模板版式，8 页，不超过 8 页上限）。

## 提交包

提交压缩包命名为 `学号_姓名_Seq2Seq.zip`（本实验：`10242140474_乔奕博_Seq2Seq.zip`），解压后包含：

```
code/                # 源代码与 results 下的小型结果 JSON
report.pdf           # 实验报告（按模板，8 页）
README.md            # 运行说明
requirements.txt
```

压缩包不包含模型权重（`code/checkpoints/`）、数据集缓存（`code/results/data_cache.pkl`）、运行时日志（`*.log`）、图表中间文件与模板 docx；复现时先运行 `pip install -r requirements.txt`，再按“复现步骤”依次训练与评估即可。
