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
    if state is None and policy == "swa":
        # 兼容旧产物：缺少 *_swa.pt 时回退到统一的 avg(best,last)
        best, p_best = _load_state(name, "best")
        last, p_last = _load_state(name, "last")
        if best is not None and last is not None:
            return (average_state_dicts([best, last]),
                    f"avg({os.path.basename(p_best)}, {os.path.basename(p_last)}) [swa fallback]")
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

    protocol = {
        "checkpoint_policy": args.ckpt,
        "beam": args.beam,
        "length_penalty": args.length_penalty,
        "bertscore": not args.no_bertscore,
        "models": list(args.models),
        "n_samples": len(refs),
    }

    def _same_protocol(proto):
        return (proto is not None
                and proto.get("checkpoint_policy") == protocol["checkpoint_policy"]
                and proto.get("beam") == protocol["beam"]
                and abs(proto.get("length_penalty", -1) - protocol["length_penalty"]) < 1e-9
                and bool(proto.get("bertscore")) == protocol["bertscore"]
                and proto.get("n_samples") == protocol["n_samples"])

    metrics_path = os.path.join(C.RESULT_DIR, "test_metrics.json")
    proto_path = os.path.join(C.RESULT_DIR, "test_protocol.json")
    pred_path = os.path.join(C.RESULT_DIR, "predictions.json")
    existing_metrics, existing_proto, existing_preds = None, None, None
    if os.path.exists(metrics_path) and os.path.exists(proto_path):
        try:
            with open(metrics_path, encoding="utf-8") as f:
                existing_metrics = json.load(f)
            with open(proto_path, encoding="utf-8") as f:
                existing_proto = json.load(f)
        except Exception:
            existing_metrics, existing_proto = None, None
    same_protocol = _same_protocol(existing_proto)

    is_default = (args.ckpt == "avg" and args.beam == C.NUM_BEAMS
                  and abs(args.length_penalty - C.BEAM_LENGTH_PENALTY) < 1e-9
                  and not args.no_bertscore)
    full_run = set(args.models) == set(NAMES)
    merge = is_default and same_protocol and not full_run
    canonical = is_default and (full_run or same_protocol)

    if canonical:
        out_metrics, out_proto, out_pred = metrics_path, proto_path, pred_path
        merged_metrics = dict(existing_metrics) if merge else {}
        merged_metrics.update(all_metrics)
        if os.path.exists(pred_path):
            try:
                with open(pred_path, encoding="utf-8") as f:
                    existing_preds = json.load(f)
            except Exception:
                existing_preds = None
        old_map = {}
        if merge and isinstance(existing_preds, list):
            old_map = {item.get("index"): item for item in existing_preds if isinstance(item, dict)}
        examples = []
        for i in range(6):
            item = {"index": i, "source": src_refs[i], "reference": refs[i]}
            for name in NAMES:
                if name in all_hyps:
                    item[name] = all_hyps[name][i]
                else:
                    item[name] = old_map.get(i, {}).get(name, "") if merge else ""
            examples.append(item)
        protocol_out = dict(protocol)
        protocol_out["models"] = [n for n in NAMES if n in merged_metrics]
    else:
        tag = f"{args.ckpt}_k{args.beam}_a{str(args.length_penalty).replace('.', 'p')}"
        if args.no_bertscore:
            tag += "_nobs"
        out_metrics = os.path.join(C.RESULT_DIR, f"test_metrics_{tag}.json")
        out_proto = os.path.join(C.RESULT_DIR, f"test_protocol_{tag}.json")
        out_pred = os.path.join(C.RESULT_DIR, f"predictions_{tag}.json")
        merged_metrics = all_metrics
        protocol_out = protocol
        examples = []
        for i in range(6):
            item = {"index": i, "source": src_refs[i], "reference": refs[i]}
            for name in NAMES:
                item[name] = all_hyps[name][i] if name in all_hyps else ""
            examples.append(item)
        print("[test] 当前协议非默认或与已有结果协议不一致，写入独立结果文件，不覆盖主结果 "
              "(test_metrics.json / test_protocol.json / predictions.json)")

    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(merged_metrics, f, ensure_ascii=False, indent=2)
    with open(out_proto, "w", encoding="utf-8") as f:
        json.dump(protocol_out, f, ensure_ascii=False, indent=2)
    with open(out_pred, "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)
    print(f"[test] 结果已保存到 {out_metrics}、{out_proto} 与 {out_pred}")


if __name__ == "__main__":
    main()
