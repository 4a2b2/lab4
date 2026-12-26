"""轻量级正则分词器与词表。

不依赖 spacy / torchtext，保证在无网络环境下可复现。
对英文 / 德文做：小写化 -> 在标点两侧加空格 -> 按空白切分。
"""
import re
from collections import Counter

import config as C

# 在标点符号两侧插入空格，保证标点被单独切出
_PUNCT_RE = re.compile(r"([.,!?;:\"'`()\[\]{}\-/])")
_MULTI_SPACE_RE = re.compile(r"\s+")


def tokenize(text: str) -> list:
    text = text.lower().strip()
    text = _PUNCT_RE.sub(r" \1 ", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip().split()


def detokenize(tokens: list) -> str:
    """将 token 序列还原为可用于 BLEU / 展示的字符串。"""
    text = " ".join(tokens)
    # 去掉标点前的空格
    text = re.sub(r"\s+([.,!?;:)\]\"'])", r"\1", text)
    # 去掉左括号类后的空格
    text = re.sub(r"([(\[\"'])\s+", r"\1", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


class Vocab:
    """基于词频的词表，包含 <pad>/<unk>/<sos>/<eos> 特殊符号。"""

    def __init__(self, tokens_list: list, min_freq: int = 2):
        counter = Counter()
        for tokens in tokens_list:
            counter.update(tokens)
        # 特殊符号固定下标
        self.itos = list(C.SPECIALS)
        for tok, freq in counter.most_common():
            if freq >= min_freq:
                self.itos.append(tok)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens: list) -> list:
        return [self.stoi.get(t, C.UNK_IDX) for t in tokens]

    def decode(self, ids: list) -> list:
        out = []
        for i in ids:
            if i in (C.EOS_IDX, C.PAD_IDX):
                break
            if i in (C.SOS_IDX,):
                continue
            tok = self.itos[i] if 0 <= i < len(self.itos) else "<unk>"
            out.append(str(tok))
        return out
