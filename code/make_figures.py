"""生成可视化图表：损失曲线、验证 BLEU、梯度范数、注意力热力图、训练时间。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
from data import prepare_data
from models import Seq2SeqRNN
from tokenizer import tokenize

# CJK 字体
for f in ["Microsoft YaHei", "SimHei"]:
    try:
        matplotlib.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        pass
matplotlib.rcParams["axes.unicode_minus"] = False

OUT = C.FIGURE_DIR
COLORS = {"rnn": "#3b82f6", "attn": "#10b981", "transformer": "#f59e0b"}
LABELS = {"rnn": "RNN Seq2Seq", "attn": "RNN+Attention", "transformer": "Transformer"}


def load(name):
    with open(os.path.join(C.RESULT_DIR, f"{name}_log.json"), encoding="utf-8") as f:
        return json.load(f)


def fig_loss():
    plt.figure(figsize=(8, 5))
    for name in ("rnn", "attn", "transformer"):
        log = load(name)
        epochs = [r["epoch"] for r in log]
        plt.plot(epochs, [r["train_loss"] for r in log], "-", color=COLORS[name],
                 label=f"{LABELS[name]} 训练")
        plt.plot(epochs, [r["val_loss"] for r in log], "--", color=COLORS[name],
                 label=f"{LABELS[name]} 验证")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("训练 / 验证损失曲线")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "loss_curves.png"), dpi=150); plt.close()


def fig_val_bleu():
    plt.figure(figsize=(8, 5))
    for name in ("rnn", "attn", "transformer"):
        log = load(name)
        xs, ys = [], []
        for r in log:
            if "val_bleu4" in r:
                xs.append(r["epoch"]); ys.append(r["val_bleu4"])
        plt.plot(xs, ys, "-o", color=COLORS[name], label=LABELS[name])
    plt.xlabel("Epoch"); plt.ylabel("验证集 BLEU-4"); plt.title("验证集 BLEU-4 收敛对比")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "val_bleu_curves.png"), dpi=150); plt.close()


def fig_grad_norm():
    plt.figure(figsize=(8, 5))
    for name in ("rnn", "attn", "transformer"):
        log = load(name)
        plt.plot([r["epoch"] for r in log], [r["grad_norm"] for r in log],
                 "-o", color=COLORS[name], label=LABELS[name])
    plt.xlabel("Epoch"); plt.ylabel("平均梯度范数 (clip 前)"); plt.title("训练过程梯度范数变化")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "grad_norm.png"), dpi=150); plt.close()


def fig_train_time():
    plt.figure(figsize=(7, 4.5))
    names = ["rnn", "attn", "transformer"]
    times = []
    for n in names:
        with open(os.path.join(C.RESULT_DIR, f"{n}_meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        times.append(meta["total_train_time_sec"] / 60.0)
    plt.bar([LABELS[n] for n in names], times, color=[COLORS[n] for n in names])
    for i, t in enumerate(times):
        plt.text(i, t + 0.2, f"{t:.1f} 分钟", ha="center")
    plt.ylabel("总训练时间 (分钟)"); plt.title("三模型训练总耗时对比")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "train_time.png"), dpi=150); plt.close()


def fig_attention_heatmap():
    """RNN+Attention 在一个样本上的编码器-解码器注意力热力图。"""
    _, _, test_loader, src_vocab, tgt_vocab = prepare_data()
    model = Seq2SeqRNN(len(src_vocab), len(tgt_vocab), attention=True).to(C.DEVICE)
    ckpt = os.path.join(C.CKPT_DIR, "attn_best.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(C.CKPT_DIR, "attn_last.pt")
    model.load_state_dict(torch.load(ckpt, map_location=C.DEVICE))
    model.eval()

    # 取第 2 个测试样本
    from datasets import load_dataset
    raw = load_dataset(C.DATASET_NAME)
    src_tokens = tokenize(raw["test"][2]["en"])
    ref_tokens = tokenize(raw["test"][2]["de"])

    # 手动贪心解码并收集注意力权重
    src_ids = [src_vocab.encode(src_tokens)]
    src = torch.tensor(src_ids, dtype=torch.long, device=C.DEVICE)
    src_lens = torch.tensor([len(src_tokens)], dtype=torch.long, device=C.DEVICE)
    with torch.no_grad():
        enc_out, hidden = model.encoder(src, src_lens)
        input_tok = torch.tensor([C.SOS_IDX], device=C.DEVICE)
        weights_list, out_tokens = [], []
        for _ in range(len(ref_tokens) + 5):
            pred, hidden, w = model.decoder(input_tok, hidden, enc_out, src)
            weights_list.append(w.squeeze(0).cpu().numpy())   # [Ls]
            nxt = pred.argmax(1)
            out_tokens.append(nxt.item())
            input_tok = nxt
            if nxt.item() == C.EOS_IDX:
                break
    # 取到第一个 eos
    gen_tokens = [t for t in tgt_vocab.decode(out_tokens)]
    matrix = np.stack(weights_list[:len(gen_tokens)])   # [T, Ls]

    plt.figure(figsize=(10, max(4, len(gen_tokens) * 0.45)))
    plt.imshow(matrix, cmap="Blues", aspect="auto")
    plt.xticks(range(len(src_tokens)), src_tokens, rotation=45, ha="right", fontsize=9)
    plt.yticks(range(len(gen_tokens)), gen_tokens, fontsize=9)
    plt.xlabel("源端 (English)"); plt.ylabel("生成的目标端 (Deutsch)")
    plt.title("RNN+Attention 注意力热力图（样本）")
    plt.colorbar(fraction=0.02, pad=0.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "attention_heatmap.png"), dpi=150); plt.close()


def main():
    fig_loss(); fig_val_bleu(); fig_grad_norm(); fig_train_time()
    try:
        fig_attention_heatmap()
    except Exception as e:
        print(f"[fig] 注意力热力图跳过: {e}")
    print(f"[fig] 图表已保存到 {OUT}")


if __name__ == "__main__":
    main()
