"""在测试集上按统一协议评估三个模型：BLEU-1/2/4、ROUGE-L、BERTScore。

统一协议（修复原版不同模型实际加载不同 checkpoint 的不一致）：
- checkpoint 默认对三个模型统一使用 avg(best, last)：浮点权重等权平均。
  Attention / Transformer 的 best 与 last 文件本就相同，平均后不变；
  RNN 使用 best 与 last 平均，等价于仓库中已有的 rnn_swa.pt。
- 解码默认统一为 beam search（K=5，长度惩罚 alpha=0.6），可用命令行参数做对比实验。
- 数据固定使用原始 test 集 1000 句，不修改划分。

保存：results/test_metrics.json、results/predictions.json、results/test_protocol.json。
"""
import argparse
import json
import os

import torch

import config as C
from data import prepare_data
from models import Seq2SeqRNN, TransformerSeq2Seq
from evaluate import evaluate_all, get_references
from train import average_state_dicts

DEVICE = C.DEVICE
NAMES = ["rnn", "attn", "transformer"]


def _load_state(name, suffix):
    path = os.path.join(C.CKPT_DIR, f"{name}_{suffix}.pt")
    if not os.path.exists(path):
        return None, path
    return torch.load(path, map_location=DEVICE), path


def load_state(name, policy="avg"):
    """按统一 checkpoint 策略读取权重，返回 (state_dict, 可读标签)。"""
    if policy == "avg":
        best, p_best = _load_state(name, "best")
        last, p_last = _load_state(name, "last")
        if best is None or last is None:
            raise FileNotFoundError(
                f"avg 策略需要 {name}_best.pt 与 {name}_last.pt，请先完成训练")
        return (average_state_dicts([best, last]),
                f"avg({os.path.basename(p_best)}, {os.path.basename(p_last)})")
    state, path = _load_state(name, policy)
    if state is None:
        raise FileNotFoundError(path)
    return state, os.path.basename(path)


def load_model(name, src_vocab, tgt_vocab, ckpt_policy="avg"):
    if name in ("rnn", "attn"):
        model = Seq2SeqRNN(len(src_vocab), len(tgt_vocab), attention=(name == "attn"))
    else:
        model = TransformerSeq2Seq(len(src_vocab), len(tgt_vocab))
    state, label = load_state(name, ckpt_policy)
    model.load_state_dict(state)
    print(f"  [load] {name} <- {label} (policy={ckpt_policy})")
    return model.to(DEVICE)


def main():
    ap = argparse.ArgumentParser(description="统一协议测试集评估")
    ap.add_argument("--ckpt", choices=["avg", "best", "last", "swa"], default="avg",
                    help="checkpoint 策略，默认 avg=best/last 平均，三模型一致")
    ap.add_argument("--beam", type=int, default=C.NUM_BEAMS, help="beam 宽度，1 表示贪心")
    ap.add_argument("--length-penalty", type=float, default=C.BEAM_LENGTH_PENALTY,
                    help="beam 长度惩罚 alpha")
    ap.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    ap.add_argument("--no-bertscore", action="store_true", help="跳过 BERTScore 以加速")
    args = ap.parse_args()

    _, _, test_loader, src_vocab, tgt_vocab = prepare_data()
    refs = get_references(split="test")
    src_refs = get_references(lang="en", split="test")

    all_metrics = {}
    all_hyps = {}
    for name in args.models:
        model = load_model(name, src_vocab, tgt_vocab, args.ckpt)
        print(f"[test] 评估 {name} | beam={args.beam} alpha={args.length_penalty} ...")
        metrics, hyps = evaluate_all(
            model, test_loader, tgt_vocab, refs,
            beam_size=args.beam, length_penalty=args.length_penalty,
            with_bertscore=not args.no_bertscore)
        all_metrics[name] = metrics
        all_hyps[name] = hyps
        print(f"  {metrics}")

    with open(os.path.join(C.RESULT_DIR, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    protocol = {
        "checkpoint_policy": args.ckpt,
        "beam": args.beam,
        "length_penalty": args.length_penalty,
        "bertscore": not args.no_bertscore,
        "models": args.models,
        "n_samples": len(refs),
    }
    with open(os.path.join(C.RESULT_DIR, "test_protocol.json"), "w", encoding="utf-8") as f:
        json.dump(protocol, f, ensure_ascii=False, indent=2)

    # 输出示例：取前 6 条，便于报告展示
    examples = []
    for i in range(6):
        item = {"index": i, "source": src_refs[i], "reference": refs[i]}
        for name in NAMES:
            item[name] = all_hyps[name][i] if name in all_hyps else ""
        examples.append(item)
    with open(os.path.join(C.RESULT_DIR, "predictions.json"), "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)
    print("[test] 结果已保存到 results/test_metrics.json、test_protocol.json 与 predictions.json")


if __name__ == "__main__":
    main()
