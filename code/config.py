"""全局配置：超参数、路径、随机种子。

所有实验共用此配置，便于复现与对比。RNN 与 Transformer 在此处统一
设定相近的参数量规模（embedding 维度 / 隐藏维度），保证对比公平。
"""
import os
import random
import numpy as np
import torch

# ---------------- 路径 ----------------
ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(ROOT, "checkpoints")
RESULT_DIR = os.path.join(ROOT, "results")
FIGURE_DIR = os.path.abspath(os.path.join(ROOT, "..", "figures"))
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# ---------------- 设备 ----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- 随机种子（保证可复现） ----------------
SEED = 42


def set_seed(seed=SEED):
    """重置所有随机数生成器；按模型训练前调用可保证单独/批量训练随机性等价。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()
torch.backends.cudnn.deterministic = True

# ---------------- 数据 / 词表 ----------------
DATASET_NAME = "bentrevett/multi30k"
SRC_LANG = "en"
TGT_LANG = "de"
MIN_FREQ = 2          # 词表最低词频
MAX_LEN = 48          # 序列最大长度（截断），Multi30k 句子较短
DECODE_MAX_LEN = MAX_LEN + 1  # 训练目标为 <sos> + 最多 MAX_LEN 词 + <eos>，解码最多预测 MAX_LEN+1 个 token
PAD_IDX = 0
UNK_IDX = 1
SOS_IDX = 2
EOS_IDX = 3
SPECIALS = ["<pad>", "<unk>", "<sos>", "<eos>"]

# ---------------- 训练通用 ----------------
BATCH_SIZE = 64
EPOCHS = 15                                   # 默认训练轮数
EPOCHS_PER_MODEL = {"rnn": 12, "attn": 10, "transformer": 15}
GRAD_CLIP = 1.0
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
VALID_EVERY = 2       # 每 N 个 epoch 做一次验证集 BLEU（自回归解码较耗时）
NUM_BEAMS = 5              # beam search 宽度（1 表示贪心解码）
BEAM_LENGTH_PENALTY = 0.6  # GNMT 长度惩罚 alpha，避免偏向过短译文
LABEL_SMOOTHING = 0.1 # 标签平滑，改善生成质量
TF_DECAY = 0.04       # scheduled sampling：每 epoch 教师强制比例衰减量
TF_MIN = 0.5          # 教师强制比例下限

# ---------------- 模型规模（控制参数量相近） ----------------
# RNN
RNN_EMB_DIM = 128
RNN_HID_DIM = 128
RNN_LAYERS = 1
# Transformer
TFM_D_MODEL = 128
TFM_NHEAD = 4
TFM_FFN_DIM = 256
TFM_ENC_LAYERS = 2
TFM_DEC_LAYERS = 2
