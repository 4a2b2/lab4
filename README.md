# 当代人工智能作业四：Seq2Seq 序列生成

在 **Multi30k** 数据集上实现英文→德文翻译，对比 **RNN Seq2Seq**、**RNN+Bahdanau Attention** 与**从零实现的 Transformer Seq2Seq**，并在测试集上用 BLEU / ROUGE-L / BERTScore 统一评估。

> GitHub 仓库：https://github.com/4a2b2/lab4

## 目录结构

```
.
├── code/                  # 源代码（提交时包含）
│   ├── config.py          # 超参数、路径、随机种子
│   ├── tokenizer.py       # 轻量正则分词器 + 词表
│   ├── data.py            # 数据下载/预处理/词表/DataLoader
│   ├── models.py          # 三种模型实现
│   ├── train.py           # 训练循环（损失、验证 BLEU、梯度范数、计时）
│   ├── evaluate.py        # beam search 解码 + BLEU/ROUGE-L/BERTScore
│   ├── main.py            # 训练入口
│   ├── test_all.py        # 测试集统一评估
│   └── make_figures.py    # 生成可视化图表
├── figures/               # 生成的图表（report 引用）
├── report.pdf             # 实验报告（≤8 页，最终提交版）
├── 实验报告_新版.docx      # 实验报告可编辑源文件
├── requirements.txt
└── README.md
```

训练产物 `code/checkpoints/` 与 `code/results/` 不随提交上传（数据集与模型文件不上传）。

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

# 2. 在测试集上统一评估，生成 results/test_metrics.json 与 results/predictions.json
python test_all.py

# 3. 生成可视化图表（损失曲线、验证 BLEU、梯度范数、训练耗时、注意力热力图）
python make_figures.py
```

## 关键配置（见 `code/config.py`）

| 项目 | 取值 |
|---|---|
| 数据集 | bentrevett/multi30k（train 29000 / valid 1014 / test 1000，划分不改动） |
| 分词 | 正则分词（小写 + 标点切分），词表仅在训练集构建，min_freq=2 |
| 特殊符号 | `<pad>` `<unk>` `<sos>` `<eos>`，max_len=48 |
| 优化器 | Adam(lr=1e-3, weight_decay=1e-4)，梯度裁剪 max_norm=1.0 |
| 学习率调度 | ReduceLROnPlateau(factor=0.5, patience=2) |
| 模型规模 | RNN: E=H=128, 1层 ≈2.0M；Transformer: d=128,h=4,ffn=256, 2+2层 ≈2.4M |
| 解码策略 | beam search（NUM_BEAMS=5，长度惩罚 α=0.6；设为 1 退回贪心解码） |
| checkpoint | 每模型保存 best/last，并额外保存最后 3 个 epoch 平均权重 `*_swa.pt`，测试优先加载 |
| 评估指标 | BLEU-1/2/4 (sacrebleu)、ROUGE-L、BERTScore (microsoft/deberta-large-mnli) |
| 随机种子 | 42（保证可复现） |

## 说明

- 词表与预处理数据缓存在 `code/results/data_cache.pkl`，二次运行无需重新下载。
- BERTScore 首次运行会下载 `microsoft/deberta-large-mnli` 权重（约 1.5GB），请确保网络可用（或配置上述镜像）。
