"""生成可视化图表：损失曲线、验证 BLEU、梯度范数、注意力热力图、训练时间。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

import config as C
from data import prepare_data
from models import Seq2SeqRNN
from tokenizer import tokenize

# CJK 字体：从系统已安装字体中挑选首个可用的中文字体
_available_fonts = {f.name for f in font_manager.fontManager.ttflist}
for _f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
           "WenQuanYi Micro Hei", "Arial Unicode MS"]:
    if _f in _available_fonts:
        matplotlib.rcParams["font.sans-serif"] = [_f, "DejaVu Sans"]
        break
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
    # 与统一评估协议一致：使用 avg(best,last) 权重
    best_path = os.path.join(C.CKPT_DIR, "attn_best.pt")
    last_path = os.path.join(C.CKPT_DIR, "attn_last.pt")
    if os.path.exists(best_path) and os.path.exists(last_path):
        from train import average_state_dicts
        best = torch.load(best_path, map_location=C.DEVICE)
        last = torch.load(last_path, map_location=C.DEVICE)
        state = average_state_dicts([best, last])
    else:
        ckpt = best_path if os.path.exists(best_path) else last_path
        state = torch.load(ckpt, map_location=C.DEVICE)
    model.load_state_dict(state)
    model.eval()

    # 取第 3 个测试样本（索引 2，与报告图 3 的说明对应），与训练预处理一致截断到 MAX_LEN
    from datasets import load_dataset
    raw = load_dataset(C.DATASET_NAME)
    src_tokens = tokenize(raw["test"][2]["en"])[:C.MAX_LEN]
    ref_tokens = tokenize(raw["test"][2]["de"])[:C.MAX_LEN]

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

    fig_h = max(2.8, len(gen_tokens) * 0.42)
    plt.figure(figsize=(6.4, fig_h))
    plt.imshow(matrix, cmap="Blues", aspect="auto")
    plt.xticks(range(len(src_tokens)), src_tokens, rotation=45, ha="right", fontsize=8)
    plt.yticks(range(len(gen_tokens)), gen_tokens, fontsize=8)
    plt.xlabel("源端 (English)", fontsize=9); plt.ylabel("生成的目标端 (Deutsch)", fontsize=9)
    plt.title("RNN+Attention 注意力热力图（样本）", fontsize=10)
    plt.colorbar(fraction=0.03, pad=0.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "attention_heatmap.png"), dpi=150); plt.close()


def fig_kv_speedup():
    """KV cache 验证结果的耗时对比图。"""
    path = os.path.join(C.RESULT_DIR, "kv_cache_verification.json")
    if not os.path.exists(path):
        print("[fig] 缺少 kv_cache_verification.json，跳过 KV 加速图")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cases = data["cases"]
    keys = [("greedy", "贪心解码"), ("beam5", "Beam K=5, α=0.6")]
    labels, unc, cac, sp = [], [], [], []
    for key, label in keys:
        if key in cases:
            c = cases[key]
            labels.append(label); unc.append(c["uncached_sec"])
            cac.append(c["cached_sec"]); sp.append(c["speedup"])
    x = np.arange(len(labels)); w = 0.35
    plt.figure(figsize=(6.8, 2.6))
    plt.bar(x - w / 2, unc, w, label="未缓存（每步重算前缀）", color="#94a3b8")
    plt.bar(x + w / 2, cac, w, label="KV cache 增量解码", color="#f59e0b")
    for i in range(len(x)):
        plt.text(x[i] - w / 2, unc[i] + max(unc) * 0.01, f"{unc[i]:.1f}s",
                 ha="center", fontsize=8)
        plt.text(x[i] + w / 2, cac[i] + max(unc) * 0.01,
                 f"{cac[i]:.1f}s\n×{sp[i]:.2f}", ha="center", fontsize=8)
    plt.xticks(x, labels)
    plt.ylabel("测试集 1000 句解码耗时 (秒)")
    plt.title("Transformer KV cache 加速对比（输出逐 token 完全一致）")
    plt.legend(fontsize=8); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "kv_cache_speedup.png"), dpi=150); plt.close()


def fig_beam_grid():
    """Transformer beam 宽度 × 长度惩罚网格的 BLEU-4 / ROUGE-L 曲线。"""
    path = os.path.join(C.RESULT_DIR, "decoding_grid.json")
    if not os.path.exists(path):
        print("[fig] 缺少 decoding_grid.json，跳过解码网格图")
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = data["transformer_beam_grid"]
    greedy = next((r for r in rows if r["beam"] == 1), None)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
    alphas = sorted(set(r["alpha"] for r in rows if r["beam"] > 1))
    for alpha in alphas:
        sel = sorted([r for r in rows if r["beam"] > 1 and r["alpha"] == alpha],
                     key=lambda r: r["beam"])
        xs = [r["beam"] for r in sel]
        axes[0].plot(xs, [r["bleu4"] for r in sel], "-o", label=f"α={alpha}")
        axes[1].plot(xs, [r["rouge_l"] for r in sel], "-o", label=f"α={alpha}")
    if greedy is not None:
        axes[0].scatter([1], [greedy["bleu4"]], marker="*", s=90, color="#ef4444",
                        label="贪心 (K=1)", zorder=5)
        axes[1].scatter([1], [greedy["rouge_l"]], marker="*", s=90, color="#ef4444",
                        label="贪心 (K=1)", zorder=5)
    axes[0].set_title("Transformer beam 网格：BLEU-4")
    axes[1].set_title("Transformer beam 网格：ROUGE-L")
    for ax in axes:
        ax.set_xlabel("beam 宽度 K"); ax.set_xticks(sorted(set(r["beam"] for r in rows)))
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[0].set_ylabel("BLEU-4"); axes[1].set_ylabel("ROUGE-L")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "decoding_grid.png"), dpi=150); plt.close()


def fig_training_overview():
    """报告用紧凑双联图：左损失曲线，右验证 BLEU-4 曲线（减少报告页数）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    ax = axes[0]
    for name in ("rnn", "attn", "transformer"):
        log = load(name)
        ep = [r["epoch"] for r in log]
        ax.plot(ep, [r["train_loss"] for r in log], "--", color=COLORS[name],
                alpha=0.75, label=f"{LABELS[name]} 训练")
        ax.plot(ep, [r["val_loss"] for r in log], "-", color=COLORS[name],
                label=f"{LABELS[name]} 验证")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("训练 / 验证损失")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=1)
    ax = axes[1]
    for name in ("rnn", "attn", "transformer"):
        log = load(name)
        xs = [r["epoch"] for r in log if "val_bleu4" in r]
        ys = [r["val_bleu4"] for r in log if "val_bleu4" in r]
        ax.plot(xs, ys, "-o", color=COLORS[name], label=LABELS[name])
    ax.set_xlabel("Epoch"); ax.set_ylabel("验证集 BLEU-4")
    ax.set_title("验证集 BLEU-4 收敛"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "training_overview.png"), dpi=170); plt.close()


def main():
    fig_loss(); fig_val_bleu(); fig_grad_norm(); fig_train_time()
    try:
        fig_training_overview()
    except Exception as e:
        print(f"[fig] 训练总览图跳过: {e}")
    for fn in (fig_attention_heatmap, fig_kv_speedup, fig_beam_grid):
        try:
            fn()
        except Exception as e:
            print(f"[fig] {fn.__name__} 跳过: {e}")
    print(f"[fig] 图表已保存到 {OUT}")


if __name__ == "__main__":
    main()
