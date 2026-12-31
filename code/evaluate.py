"""评估：beam search 解码 + 指标计算。
指标：BLEU-1 / BLEU-2 / BLEU-4（sacrebleu）、ROUGE-L（rouge_score）、
BERTScore（microsoft/deberta-large-mnli，返回 Average F1，默认参数）。
"""
import re
import sys

import numpy as np
import torch
from sacrebleu.metrics import BLEU
from rouge_score import rouge_scorer
from rouge_score.tokenizers import Tokenizer as RougeTokenizer
from bert_score import score as bertscore_score
from datasets import load_dataset

import config as C
from tokenizer import detokenize

DEVICE = C.DEVICE


@torch.no_grad()
def decode_dataset(model, loader, tgt_vocab, beam_size=None, length_penalty=None):
    """对整个数据集解码（默认 beam search），返回 hypotheses（list[str]）。

    生成结果在首个 <eos> 处截断（不再人为按句号截断）；贪心路径仍生成至长度上限，
    beam 在全部候选结束后提前停止。beam_size=1 时退化为贪心解码，便于消融对比。
    """
    if beam_size is None:
        beam_size = C.NUM_BEAMS
    if length_penalty is None:
        length_penalty = C.BEAM_LENGTH_PENALTY
    model.eval()
    hyps = []
    for src, src_lens, _ in loader:
        src = src.to(DEVICE)
        src_lens = src_lens.to(DEVICE)
        out_ids = model.translate(src, src_lens, max_len=C.DECODE_MAX_LEN,
                                  beam_size=beam_size,
                                  length_penalty=length_penalty)   # [B, L]
        for row in out_ids.cpu().tolist():
            hyps.append(detokenize(tgt_vocab.decode(row)))
    return hyps


def get_references(lang="de", split="test"):
    """取原始参考译文（真实 gold，避免 <unk> 影响）。"""
    raw = load_dataset(C.DATASET_NAME)
    return [ex[lang] for ex in raw[split]]


def compute_bleu(hyps, refs):
    """返回 BLEU-1 / BLEU-2 / BLEU-4（含 brevity penalty，sacrebleu tokenize=13a）。

    本实验分词阶段统一小写化，故评估时参考也做小写比较（lowercase=True），
    避免首字母大小写差异造成的非语义性扣分。
    """
    res = {}
    for n in (1, 2, 4):
        metric = BLEU(max_ngram_order=n, smooth_method="exp", tokenize="13a",
                      lowercase=True)
        res[f"bleu{n}"] = round(metric.corpus_score(hyps, [refs]).score, 4)
    return res


class _UnicodeTokenizer(RougeTokenizer):
    """Unicode 感知的小写分词器：保留德语变音字母（ä/ö/ü/ß），仅按空白/标点切分。

    rouge_score 默认分词器在转小写后用 [^a-z0-9]+ 过滤并搭载英文 Porter 词干，
    会把德语词中的变音字母直接抹掉（如 "läuft" -> "l", "uft"），因此这里替换为
    面向德语等拉丁语种的安全实现。
    """

    @staticmethod
    def tokenize(text):
        return re.sub(r"[\W_]+", " ", text.lower()).split()


_ROUGE_SCORER = None


def compute_rouge_l(hyps, refs):
    global _ROUGE_SCORER
    if _ROUGE_SCORER is None:
        _ROUGE_SCORER = rouge_scorer.RougeScorer(
            ["rougeL"], tokenizer=_UnicodeTokenizer())
    f1s = [_ROUGE_SCORER.score(h, r)["rougeL"].fmeasure for h, r in zip(hyps, refs)]
    return round(float(np.mean(f1s)) * 100, 4)


def compute_bertscore(hyps, refs):
    """BERTScore，backbone microsoft/deberta-large-mnli，默认参数，返回 Average F1。"""
    # 兼容 transformers 5.x：bert_score 0.3.x 内部 sent_encode 调用
    # tokenizer.encode(truncation=True) 时未显式传 max_length，新版 fast
    # tokenizer 会用一个超大默认值触发 enable_truncation 的 OverflowError。
    # 这里把 sent_encode 替换为带 max_length=512 的安全版本（Multi30k 句短，512 足够）。
    import bert_score.utils as _bsu
    if not getattr(_bsu, "_patched_encode", False):
        def _safe_sent_encode(tokenizer, sent):
            sent = sent.strip()
            if not sent:
                return tokenizer.build_inputs_with_special_tokens([])
            return tokenizer.encode(sent, add_special_tokens=True,
                                    truncation=True, max_length=512)
        # score/scorer 通过 from .utils import sent_encode 绑定了原函数引用，需一并替换
        for _mod_name in ("bert_score.utils", "bert_score.score", "bert_score.scorer"):
            _mod = sys.modules.get(_mod_name)
            if _mod is not None and hasattr(_mod, "sent_encode"):
                _mod.sent_encode = _safe_sent_encode
        _bsu._patched_encode = True
    _, _, F1 = bertscore_score(
        hyps, refs, model_type="microsoft/deberta-large-mnli",
        lang="de", device=DEVICE, batch_size=32)
    return round(float(F1.mean().item()) * 100, 4)


def evaluate_all(model, loader, tgt_vocab, refs, beam_size=None, length_penalty=None,
                 with_bertscore=True):
    """统一评估入口；beam_size/length_penalty 可显式指定以支持解码对比实验。"""
    hyps = decode_dataset(model, loader, tgt_vocab, beam_size=beam_size,
                          length_penalty=length_penalty)
    metrics = {}
    metrics.update(compute_bleu(hyps, refs))
    metrics["rouge_l"] = compute_rouge_l(hyps, refs)
    if with_bertscore:
        metrics["bertscore_f1"] = compute_bertscore(hyps, refs)
    metrics["n_samples"] = len(hyps)
    return metrics, hyps
