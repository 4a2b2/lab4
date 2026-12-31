"""训练循环：支持三种模型，记录损失、验证 BLEU、梯度范数、训练时间。"""
import json
import os
import time

import torch
import torch.nn as nn
from tqdm import tqdm

import config as C
from evaluate import decode_dataset, get_references, compute_bleu
from models import TransformerSeq2Seq, count_parameters

DEVICE = C.DEVICE


def average_state_dicts(state_dicts):
    """对若干 state_dict 等权平均（浮点参数平均，整型缓冲保持不变）。"""
    n = len(state_dicts)
    avg = {}
    for k, v in state_dicts[0].items():
        if v.is_floating_point():
            avg[k] = sum(sd[k].float() for sd in state_dicts) / n
        else:
            avg[k] = v.clone()
    return avg


def run_epoch(model, loader, optimizer, criterion, teacher_forcing=1.0, clip=True):
    """训练一个 epoch，返回 (平均损失, 平均梯度范数)。"""
    model.train()
    total_loss, total_norm, n_batches = 0.0, 0.0, 0
    pbar = tqdm(loader, desc="train", leave=False, mininterval=30)
    for src, src_lens, tgt in pbar:
        src, src_lens, tgt = src.to(DEVICE), src_lens.to(DEVICE), tgt.to(DEVICE)
        optimizer.zero_grad()
        # 根据模型类型选择前向签名
        if isinstance(model, TransformerSeq2Seq):
            logits = model(src, tgt[:, :-1])
        else:
            logits = model(src, src_lens, tgt, teacher_forcing_ratio=teacher_forcing)
        # logits: [B, L, V]，目标: tgt[:, 1:]  -> 展平
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
        total_norm += float(grad_norm)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.3f}")
    return total_loss / max(n_batches, 1), total_norm / max(n_batches, 1)


@torch.no_grad()
def validate_loss(model, loader, criterion):
    model.eval()
    total_loss, n = 0.0, 0
    for src, src_lens, tgt in loader:
        src, src_lens, tgt = src.to(DEVICE), src_lens.to(DEVICE), tgt.to(DEVICE)
        if isinstance(model, TransformerSeq2Seq):
            logits = model(src, tgt[:, :-1])
        else:
            logits = model(src, src_lens, tgt, teacher_forcing_ratio=1.0)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


def validate_bleu(model, loader, tgt_vocab, refs):
    # 训练期验证保持贪心解码以控制耗时；测试评估再用 beam search
    hyps = decode_dataset(model, loader, tgt_vocab, beam_size=1)
    return compute_bleu(hyps, refs)["bleu4"], hyps


def train_model(model, name, train_loader, valid_loader, tgt_vocab):
    n_params = count_parameters(model)
    print(f"[{name}] 参数量: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2)
    # label smoothing：缓解模型对高频词的过度自信，显著改善生成质量与 EOS 学习
    criterion = nn.CrossEntropyLoss(ignore_index=C.PAD_IDX, label_smoothing=C.LABEL_SMOOTHING)

    refs = get_references(split="validation")
    log = []
    best_bleu = -1.0
    best_path = os.path.join(C.CKPT_DIR, f"{name}_best.pt")
    swa_path = os.path.join(C.CKPT_DIR, f"{name}_swa.pt")
    best_state = None
    n_epochs = C.EPOCHS_PER_MODEL.get(name, C.EPOCHS)

    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        ep_t0 = time.time()
        # scheduled sampling：教师强制比例随训练线性衰减，缓解 exposure bias，
        # 让模型学会在自身预测上继续生成并在句末输出 EOS。
        uses_tf = not isinstance(model, TransformerSeq2Seq)
        tf_ratio = max(C.TF_MIN, 1.0 - C.TF_DECAY * (epoch - 1))
        tr_loss, grad_norm = run_epoch(model, train_loader, optimizer, criterion,
                                       teacher_forcing=tf_ratio)
        val_loss = validate_loss(model, valid_loader, criterion)
        scheduler.step(val_loss)
        rec = {"epoch": epoch, "train_loss": round(tr_loss, 4),
               "val_loss": round(val_loss, 4), "grad_norm": round(grad_norm, 4)}
        if uses_tf:
            # Transformer 始终以完整目标前缀并行训练，不记录无意义的 tf_ratio
            rec["tf_ratio"] = round(tf_ratio, 3)
        if epoch % C.VALID_EVERY == 0 or epoch == n_epochs:
            val_bleu, _ = validate_bleu(model, valid_loader, tgt_vocab, refs)
            rec["val_bleu4"] = round(val_bleu, 4)
            if val_bleu > best_bleu:
                best_bleu = val_bleu
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                torch.save(best_state, best_path)
                rec["best"] = True
        rec["epoch_time"] = round(time.time() - ep_t0, 2)
        rec["lr"] = optimizer.param_groups[0]["lr"]
        log.append(rec)
        print(f"[{name}] epoch {epoch:02d} | train_loss {tr_loss:.4f} | "
              f"val_loss {val_loss:.4f} | grad_norm {grad_norm:.3f} | "
              f"lr {rec['lr']:.2e} | {rec['epoch_time']}s")

    total_time = time.time() - t0
    # 最终权重与兼容权重：*_swa.pt 保存与统一评估 avg 策略完全一致的 avg(best,last)
    last_state = {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}
    last_path = os.path.join(C.CKPT_DIR, f"{name}_last.pt")
    torch.save(last_state, last_path)
    avg_state = average_state_dicts([best_state, last_state]) if best_state is not None \
        else last_state
    torch.save(avg_state, swa_path)
    print(f"[{name}] 已保存 avg(best,last) 兼容权重: {swa_path}")
    meta = {"name": name, "params": n_params, "epochs": n_epochs,
            "batch_size": C.BATCH_SIZE, "lr": C.LR,
            "label_smoothing": C.LABEL_SMOOTHING,
            "tf_min": C.TF_MIN, "tf_decay": C.TF_DECAY,
            "total_train_time_sec": round(total_time, 2),
            "best_val_bleu4": round(best_bleu, 4),
            "device": str(DEVICE)}
    with open(os.path.join(C.RESULT_DIR, f"{name}_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    with open(os.path.join(C.RESULT_DIR, f"{name}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[{name}] 训练完成，总耗时 {total_time:.1f}s，最佳 val BLEU-4 {best_bleu:.3f}")
    return log, meta
