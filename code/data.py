"""数据加载与预处理：下载 Multi30k -> 分词 -> 构建词表 -> DataLoader。

严格保持数据集原有的 train / validation / test 划分，不做任何修改。
词表仅在训练集上构建，避免信息泄露。
"""
import os
import pickle

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

import config as C
from tokenizer import tokenize, Vocab

CACHE = os.path.join(C.RESULT_DIR, "data_cache.pkl")
CACHE_VERSION = 1


def _cache_meta():
    """缓存对应的数据/分词配置指纹，配置变化时自动失效。"""
    return {
        "cache_version": CACHE_VERSION,
        "dataset": C.DATASET_NAME,
        "src_lang": C.SRC_LANG,
        "tgt_lang": C.TGT_LANG,
        "min_freq": C.MIN_FREQ,
        "max_len": C.MAX_LEN,
        "specials": list(C.SPECIALS),
    }


def _tokenize_split(dataset, max_len):
    """将一个 split 分词为纯 token 列表（字符串），不在此阶段加入特殊符号。"""
    src_list, tgt_list = [], []
    for ex in dataset:
        src_list.append(tokenize(ex[C.SRC_LANG])[:max_len])
        tgt_list.append(tokenize(ex[C.TGT_LANG])[:max_len])
    return src_list, tgt_list


def prepare_data(force_rebuild: bool = False):
    """加载并预处理数据，返回 (train_loader, valid_loader, test_loader, src_vocab, tgt_vocab)。"""
    meta = _cache_meta()
    if os.path.exists(CACHE) and not force_rebuild:
        try:
            with open(CACHE, "rb") as f:
                cached = pickle.load(f)
        except Exception:
            cached = None
        if isinstance(cached, dict) and cached.get("meta") == meta:
            return _make_loaders(*cached["data"])
        if isinstance(cached, tuple) and len(cached) == 5:
            # 旧版缓存没有配置指纹，无法确认其是否与当前 MIN_FREQ/MAX_LEN 等一致，
            # 为避免静默复用过期数据，统一重新构建。
            print("[data] 检测到旧版无指纹缓存，将按当前配置重新构建 ...")
        elif cached is not None:
            print("[data] 数据缓存与当前配置不匹配或已损坏，将重新构建 ...")

    print("[data] 下载/加载 Multi30k ...")
    raw = load_dataset(C.DATASET_NAME)
    print("[data] splits:", {k: len(v) for k, v in raw.items()})

    train_src, train_tgt = _tokenize_split(raw["train"], C.MAX_LEN)
    valid_src, valid_tgt = _tokenize_split(raw["validation"], C.MAX_LEN)
    test_src, test_tgt = _tokenize_split(raw["test"], C.MAX_LEN)

    # 词表只在训练集的纯 token 上构建（避免特殊符号/整数 id 污染词表）
    src_vocab = Vocab(train_src, min_freq=C.MIN_FREQ)
    tgt_vocab = Vocab(train_tgt, min_freq=C.MIN_FREQ)

    def to_ids(src_list, tgt_list):
        # 源端不加 <sos>/<eos>；目标端编码后包裹 <sos> ... <eos>
        src_ids = [src_vocab.encode(s) for s in src_list]
        tgt_ids = [[C.SOS_IDX] + tgt_vocab.encode(t) + [C.EOS_IDX] for t in tgt_list]
        return src_ids, tgt_ids

    train = to_ids(train_src, train_tgt)
    valid = to_ids(valid_src, valid_tgt)
    test = to_ids(test_src, test_tgt)

    with open(CACHE, "wb") as f:
        pickle.dump({"meta": meta, "data": (train, valid, test, src_vocab, tgt_vocab)}, f)
    print(f"[data] 词表 src={len(src_vocab)} tgt={len(tgt_vocab)}，已缓存到 {CACHE}")
    return _make_loaders(train, valid, test, src_vocab, tgt_vocab)


class TranslationDataset(Dataset):
    def __init__(self, src_ids, tgt_ids):
        self.src = src_ids
        self.tgt = tgt_ids

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        return torch.tensor(self.src[idx], dtype=torch.long), \
               torch.tensor(self.tgt[idx], dtype=torch.long)


def collate_fn(batch):
    """pad 后返回，保持样本原始顺序。

    注意：不在此处按长度重排。验证/测试集 shuffle=False，若 batch 内重排，
    解码结果顺序将与原始参考顺序错位，导致 BLEU 计算失效。
    RNN 的 pack_padded_sequence 使用 enforce_sorted=False 自动处理未排序输入。
    """
    srcs, tgts = zip(*batch)
    src_lens = torch.tensor([len(s) for s in srcs], dtype=torch.long)
    src = pad_sequence(srcs, batch_first=True, padding_value=C.PAD_IDX)
    tgt = pad_sequence(tgts, batch_first=True, padding_value=C.PAD_IDX)
    return src, src_lens, tgt


def _make_loaders(train, valid, test, src_vocab, tgt_vocab):
    train_ds = TranslationDataset(*train)
    valid_ds = TranslationDataset(*valid)
    test_ds = TranslationDataset(*test)
    train_loader = DataLoader(train_ds, batch_size=C.BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn)
    valid_loader = DataLoader(valid_ds, batch_size=C.BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=C.BATCH_SIZE, shuffle=False,
                             collate_fn=collate_fn)
    return train_loader, valid_loader, test_loader, src_vocab, tgt_vocab
