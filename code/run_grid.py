"""统一 checkpoint 下的解码策略实验。

内容：
1) 三个模型统一使用 avg(best,last) 权重，在完整测试集上做贪心解码基线
   （BLEU-1/2/4、ROUGE-L）。
2) 对 Transformer 做 beam 宽度 × 长度惩罚小网格：
   K ∈ {1,3,5,8}，alpha ∈ {0.0,0.6,1.0}（K=1 时 alpha 无效，仅算一次）。
   所有配置都计算 BLEU-1/2/4 与 ROUGE-L；
   --bertscore selected 时对贪心、默认 (5,0.6) 与 BLEU-4 最优配置补算 BERTScore
   （默认配置若与 test_metrics.json 协议一致则直接复用），--bertscore all 时全部计算。

结果保存到 results/decoding_grid.json。
"""
import argparse
import json
import os
import time

import torch

import config as C
from data import prepare_data
from evaluate import (get_references, decode_dataset, compute_bleu,
                      compute_rouge_l, compute_bertscore)
from test_all import load_model, NAMES


def _metrics(hyps, refs, with_bertscore=False):
    res = {}
    res.update(compute_bleu(hyps, refs))
    res["rouge_l"] = compute_rouge_l(hyps, refs)
    res["bertscore_f1"] = compute_bertscore(hyps, refs) if with_bertscore else None
    return res


def main():
    ap = argparse.ArgumentParser(description="统一评估协议与 beam/长度惩罚网格")
    ap.add_argument("--ckpt", default="avg", choices=["avg", "best", "last", "swa"])
    ap.add_argument("--beams", nargs="+", type=int, default=[1, 3, 5, 8])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.6, 1.0])
    ap.add_argument("--bertscore", choices=["selected", "all", "none"], default="selected")
    ap.add_argument("--force-bertscore", action="store_true",
                    help="不复用 test_metrics.json 中默认配置 (K=5, alpha=0.6) 的 BERTScore")
    ap.add_argument("--out", default=os.path.join(C.RESULT_DIR, "decoding_grid.json"))
    args = ap.parse_args()

    _, _, test_loader, src_vocab, tgt_vocab = prepare_data()
    refs = get_references(split="test")
    n = len(refs)

    # 若 test_all.py 已在相同协议下算过默认配置的 BERTScore，可直接复用
    cached_default_bs = None
    if not args.force_bertscore:
        try:
            with open(os.path.join(C.RESULT_DIR, "test_protocol.json"), encoding="utf-8") as f:
                proto = json.load(f)
            with open(os.path.join(C.RESULT_DIR, "test_metrics.json"), encoding="utf-8") as f:
                tm = json.load(f)
            proto_models = proto.get("models") or []
            t_m = tm.get("transformer", {})
            if (proto.get("checkpoint_policy") == args.ckpt and proto.get("beam") == 5
                    and abs(proto.get("length_penalty", -1) - 0.6) < 1e-9
                    and proto.get("bertscore")
                    and proto.get("n_samples") == n
                    and "transformer" in proto_models
                    and t_m.get("bertscore_f1") is not None
                    and t_m.get("n_samples") == n):
                cached_default_bs = t_m["bertscore_f1"]
        except Exception:
            cached_default_bs = None

    result = {
        "protocol": {
            "dataset": C.DATASET_NAME,
            "split": "test",
            "n_samples": n,
            "checkpoint_policy": args.ckpt,
            "max_len": C.DECODE_MAX_LEN,
            "bertscore_backbone": "microsoft/deberta-large-mnli",
            "bertscore_scope": args.bertscore,
            "beam_values": args.beams,
            "alpha_values": args.alphas,
        },
        "greedy": {},
        "transformer_beam_grid": [],
    }

    # ---------- 1) 三个模型的贪心基线（统一 avg 权重） ----------
    transformer_greedy_hyps = None
    for name in NAMES:
        model = load_model(name, src_vocab, tgt_vocab, args.ckpt)
        t0 = time.perf_counter()
        hyps = decode_dataset(model, test_loader, tgt_vocab, beam_size=1,
                              length_penalty=C.BEAM_LENGTH_PENALTY)
        dt = time.perf_counter() - t0
        m = _metrics(hyps, refs, with_bertscore=False)
        m["decode_sec"] = round(dt, 2)
        result["greedy"][name] = m
        if name == "transformer":
            transformer_greedy_hyps = hyps
        print(f"[greedy] {name}: bleu4={m['bleu4']:.2f}, rouge_l={m['rouge_l']:.2f}, "
              f"{dt:.1f}s")
        del model

    # ---------- 2) Transformer beam/长度惩罚网格 ----------
    model = load_model("transformer", src_vocab, tgt_vocab, args.ckpt)
    grid_hyps = {}
    rows = []
    for K in args.beams:
        alphas = [0.0] if K == 1 else args.alphas
        for alpha in alphas:
            if K == 1 and transformer_greedy_hyps is not None:
                # K=1 即贪心，直接复用已解码结果与耗时，避免重复解码
                hyps_for_metrics = transformer_greedy_hyps
                dt = result["greedy"]["transformer"]["decode_sec"]
            else:
                t0 = time.perf_counter()
                hyps_for_metrics = decode_dataset(model, test_loader, tgt_vocab,
                                                  beam_size=K, length_penalty=alpha)
                dt = time.perf_counter() - t0
            m = _metrics(hyps_for_metrics, refs, with_bertscore=False)
            m["beam"] = K
            m["alpha"] = alpha
            m["decode_sec"] = round(float(dt), 2)
            rows.append(m)
            grid_hyps[(K, alpha)] = hyps_for_metrics
            print(f"[grid] K={K} alpha={alpha:.1f}: bleu4={m['bleu4']:.2f}, "
                  f"rouge_l={m['rouge_l']:.2f}, {m['decode_sec']:.1f}s")

    # 选出 BLEU-4 / ROUGE-L 最优配置
    best_bleu = max(rows, key=lambda r: (r["bleu4"], r["rouge_l"]))
    best_rouge = max(rows, key=lambda r: (r["rouge_l"], r["bleu4"]))
    result["best_by_bleu4"] = {"beam": best_bleu["beam"], "alpha": best_bleu["alpha"],
                               "bleu4": best_bleu["bleu4"]}
    result["best_by_rouge_l"] = {"beam": best_rouge["beam"], "alpha": best_rouge["alpha"],
                                 "rouge_l": best_rouge["rouge_l"]}

    # ---------- 3) 选定配置补算 BERTScore ----------
    selected = set()
    if args.bertscore == "all":
        selected = set(grid_hyps.keys())
    elif args.bertscore == "selected":
        selected = {(1, 0.0), (5, 0.6),
                    (best_bleu["beam"], best_bleu["alpha"])}
    for row in rows:
        key = (row["beam"], row["alpha"])
        if key in selected:
            if key == (5, 0.6) and cached_default_bs is not None:
                row["bertscore_f1"] = cached_default_bs
                print("[bert] 复用 test_metrics.json 中默认配置 BERTScore "
                      f"{cached_default_bs}")
                continue
            print(f"[bert] 计算 K={row['beam']} alpha={row['alpha']:.1f} ...")
            row["bertscore_f1"] = compute_bertscore(grid_hyps[key], refs)
        else:
            row["bertscore_f1"] = None

    # 贪心 Transformer 若已算 BERTScore，同步到 greedy 表
    for row in rows:
        if row["beam"] == 1:
            result["greedy"]["transformer"]["bertscore_f1"] = row["bertscore_f1"]
            break

    result["transformer_beam_grid"] = rows
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[grid] 已保存 {args.out}")


if __name__ == "__main__":
    main()
