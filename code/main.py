"""入口脚本：训练模型。

用法：
    python main.py --model rnn          # 训练基础 RNN Seq2Seq
    python main.py --model attn         # 训练 RNN + Attention
    python main.py --model transformer  # 训练 Transformer Seq2Seq
    python main.py --all                # 依次训练三个模型
"""
import argparse

import torch

import config as C
from data import prepare_data
from models import Seq2SeqRNN, TransformerSeq2Seq
from train import train_model


def build_model(name, src_vocab, tgt_vocab):
    if name == "rnn":
        return Seq2SeqRNN(len(src_vocab), len(tgt_vocab), attention=False)
    if name == "attn":
        return Seq2SeqRNN(len(src_vocab), len(tgt_vocab), attention=True)
    if name == "transformer":
        return TransformerSeq2Seq(len(src_vocab), len(tgt_vocab))
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rnn", "attn", "transformer", "all"], default="all",
                    help="要训练的模型，all 表示依次训练三个模型")
    ap.add_argument("--all", action="store_true",
                    help="依次训练三个模型（等价于 --model all）")
    args = ap.parse_args()

    model_name = "all" if args.all else args.model
    train_loader, valid_loader, test_loader, src_vocab, tgt_vocab = prepare_data()
    names = ["rnn", "attn", "transformer"] if model_name == "all" else [model_name]
    for name in names:
        # 每个模型从相同随机状态开始：无论 --all 还是单独训练，随机性保持一致
        C.set_seed(C.SEED)
        model = build_model(name, src_vocab, tgt_vocab).to(C.DEVICE)
        train_model(model, name, train_loader, valid_loader, tgt_vocab)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
