"""在测试集上统一评估三个模型：BLEU-1/2/4、ROUGE-L、BERTScore。
保存：results/test_metrics.json、results/predictions.json（含输出示例）。
"""
import json
import os

import config as C
from data import prepare_data
from models import Seq2SeqRNN, TransformerSeq2Seq
from evaluate import evaluate_all, get_references, decode_dataset
from tokenizer import detokenize

DEVICE = C.DEVICE
NAMES = ["rnn", "attn", "transformer"]


def load_model(name, src_vocab, tgt_vocab):
    if name in ("rnn", "attn"):
        model = Seq2SeqRNN(len(src_vocab), len(tgt_vocab), attention=(name == "attn"))
    else:
        model = TransformerSeq2Seq(len(src_vocab), len(tgt_vocab))
    # 优先加载最后 N 个 epoch 的平均权重（SWA），否则回退 best/last
    for suffix in ("swa", "best", "last"):
        ckpt = os.path.join(C.CKPT_DIR, f"{name}_{suffix}.pt")
        if os.path.exists(ckpt):
            break
    print(f"  [load] {name} <- {os.path.basename(ckpt)}")
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return model.to(DEVICE)


def main():
    import torch
    _, _, test_loader, src_vocab, tgt_vocab = prepare_data()
    refs = get_references(split="test")
    src_refs = get_references(lang="en", split="test")

    all_metrics = {}
    all_hyps = {}
    for name in NAMES:
        model = load_model(name, src_vocab, tgt_vocab)
        print(f"[test] 评估 {name} ...")
        metrics, hyps = evaluate_all(model, test_loader, tgt_vocab, refs)
        all_metrics[name] = metrics
        all_hyps[name] = hyps
        print(f"  {metrics}")

    with open(os.path.join(C.RESULT_DIR, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)

    # 输出示例：取前 6 条，便于报告展示
    examples = []
    for i in range(6):
        examples.append({
            "index": i,
            "source": src_refs[i],
            "reference": refs[i],
            "rnn": all_hyps["rnn"][i],
            "attn": all_hyps["attn"][i],
            "transformer": all_hyps["transformer"][i],
        })
    with open(os.path.join(C.RESULT_DIR, "predictions.json"), "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)
    print("[test] 结果已保存到 results/test_metrics.json 与 results/predictions.json")


if __name__ == "__main__":
    import torch
    main()
