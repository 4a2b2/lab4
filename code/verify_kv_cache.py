"""验证 Transformer KV cache 的正确性与加速效果。

对完整测试集 1000 句分别用「未缓存前缀重算」与「KV cache 增量解码」运行：
- 贪心解码（beam=1）
- beam search（beam=5, alpha=0.6）
逐句比较输出 token 是否完全一致，并统计解码耗时与加速比。
结果保存到 results/kv_cache_verification.json。
"""
import argparse
import json
import os
import time

import torch

import config as C
from data import prepare_data
from models import TransformerSeq2Seq
from test_all import load_state


@torch.no_grad()
def decode_all(model, loader, beam_size, length_penalty, use_cache):
    outputs = []
    t0 = time.perf_counter()
    for src, src_lens, _ in loader:
        src = src.to(C.DEVICE)
        src_lens = src_lens.to(C.DEVICE)
        out = model.translate(src, src_lens, max_len=C.DECODE_MAX_LEN,
                              beam_size=beam_size,
                              length_penalty=length_penalty,
                              use_cache=use_cache)
        outputs.append(out.cpu())
    return outputs, time.perf_counter() - t0


def compare_outputs(a_list, b_list):
    """逐 batch/逐句比较两组输出，返回 (总句数, 不一致句数, 是否全部一致)。"""
    assert len(a_list) == len(b_list)
    total = mismatched = 0
    for a, b in zip(a_list, b_list):
        if a.shape != b.shape:
            mismatched += max(a.size(0), b.size(0))
            total += max(a.size(0), b.size(0))
            continue
        total += a.size(0)
        same_rows = (a == b).all(dim=1)
        mismatched += int((~same_rows).sum().item())
    return total, mismatched, mismatched == 0


def main():
    ap = argparse.ArgumentParser(description="KV cache 正确性与速度验证")
    ap.add_argument("--out", default=os.path.join(C.RESULT_DIR, "kv_cache_verification.json"))
    args = ap.parse_args()

    _, _, test_loader, src_vocab, tgt_vocab = prepare_data()
    model = TransformerSeq2Seq(len(src_vocab), len(tgt_vocab)).to(C.DEVICE)
    state, label = load_state("transformer", "avg")
    model.load_state_dict(state)
    model.eval()
    print(f"[kv] 模型权重: {label}; device={C.DEVICE}; #sentences={len(test_loader.dataset)}")

    # 预热：先用首个 batch 跑一次两种路径，减少首次调用冷启动对计时的干扰
    warm_src, warm_lens, _ = next(iter(test_loader))
    warm_src, warm_lens = warm_src.to(C.DEVICE), warm_lens.to(C.DEVICE)
    for use_cache in (False, True):
        for beam in (1, 5):
            model.translate(warm_src, warm_lens, max_len=C.DECODE_MAX_LEN,
                            beam_size=beam, length_penalty=0.6, use_cache=use_cache)

    cases = {}
    configs = [("greedy", 1, 0.6), ("beam5", 5, 0.6)]
    for name, beam, alpha in configs:
        uncached_out, t_uncached = decode_all(model, test_loader, beam, alpha, use_cache=False)
        cached_out, t_cached = decode_all(model, test_loader, beam, alpha, use_cache=True)
        total, mismatched, identical = compare_outputs(uncached_out, cached_out)
        cases[name] = {
            "beam": beam,
            "alpha": alpha,
            "n_sentences": total,
            "mismatched_sentences": mismatched,
            "identical": identical,
            "uncached_sec": round(t_uncached, 3),
            "cached_sec": round(t_cached, 3),
            "speedup": round(t_uncached / t_cached, 3),
        }
        print(f"[kv] {name}: identical={identical} ({total - mismatched}/{total}), "
              f"uncached={t_uncached:.2f}s, cached={t_cached:.2f}s, "
              f"speedup={t_uncached / t_cached:.2f}x")

    payload = {
        "model": "transformer",
        "checkpoint_policy": "avg(best,last)",
        "weight_label": label,
        "device": str(C.DEVICE),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "max_len": C.DECODE_MAX_LEN,
        "n_sentences": len(test_loader.dataset),
        "cases": cases,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[kv] 已保存 {args.out}")


if __name__ == "__main__":
    main()
