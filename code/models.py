"""模型实现：
1) RNN Seq2Seq (GRU Encoder + Decoder)
2) RNN Seq2Seq + Bahdanau Attention（加分项）
3) 从零实现的 Transformer Seq2Seq（PE + MHA + FFN + 残差 + LN，加分项）

所有模型统一接口：forward(...) 训练时返回 logits；translate(...) 支持贪心 / beam search 解码。
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

DEVICE = C.DEVICE


# ============================================================
#  通用工具
# ============================================================
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================
#  1. 基础 RNN Seq2Seq (GRU)
# ============================================================
class EncoderGRU(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=C.PAD_IDX)
        self.rnn = nn.GRU(emb_dim, hid_dim, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lens):
        emb = self.dropout(self.embedding(src))            # [B, Ls, E]
        # enforce_sorted=False：允许未按长度排序的 batch（评估需保持原始样本顺序）。
        # 此时 outputs 与最终 hidden 均已按原始 batch 顺序返回，无需再手动还原。
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        outputs, hidden = self.rnn(packed)                 # hidden [n_layers, B, H]
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        return outputs, hidden                             # outputs [B, Ls, H]


class DecoderGRU(nn.Module):
    """无 attention：每步仅用上一时刻输出与隐藏状态。"""
    def __init__(self, vocab_size, emb_dim, hid_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=C.PAD_IDX)
        self.rnn = nn.GRU(emb_dim, hid_dim, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.fc_out = nn.Linear(hid_dim, vocab_size)
        # 权重共享：仅在输出维度与词嵌入维度一致时共享，避免配置不等时形状不匹配
        if hid_dim == emb_dim:
            self.fc_out.weight = self.embedding.weight
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden):
        emb = self.dropout(self.embedding(input_token.unsqueeze(1)))  # [B,1,E]
        out, hidden = self.rnn(emb, hidden)                            # out [B,1,H]
        pred = self.fc_out(out.squeeze(1))                             # [B, V]
        return pred, hidden


class Seq2SeqRNN(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, attention=False):
        super().__init__()
        self.attention = attention
        self.encoder = EncoderGRU(src_vocab_size, C.RNN_EMB_DIM, C.RNN_HID_DIM,
                                  C.RNN_LAYERS, C.DROPOUT)
        if attention:
            self.decoder = AttentionDecoderGRU(
                tgt_vocab_size, C.RNN_EMB_DIM, C.RNN_HID_DIM, C.RNN_LAYERS, C.DROPOUT)
        else:
            self.decoder = DecoderGRU(
                tgt_vocab_size, C.RNN_EMB_DIM, C.RNN_HID_DIM, C.RNN_LAYERS, C.DROPOUT)
        self.tgt_vocab_size = tgt_vocab_size

    def forward(self, src, src_lens, tgt, teacher_forcing_ratio=1.0):
        B, tgt_len = tgt.shape
        outputs = torch.zeros(B, tgt_len - 1, self.tgt_vocab_size, device=DEVICE)
        enc_out, hidden = self.encoder(src, src_lens)
        input_token = tgt[:, 0]                                    # <sos>
        for t in range(1, tgt_len):
            if self.attention:
                pred, hidden, _ = self.decoder(input_token, hidden, enc_out, src)
            else:
                pred, hidden = self.decoder(input_token, hidden)
            outputs[:, t - 1] = pred
            input_token = tgt[:, t] if random.random() < teacher_forcing_ratio else pred.argmax(1)
        return outputs

    @torch.no_grad()
    def translate(self, src, src_lens, max_len=50, beam_size=1, length_penalty=0.6):
        if beam_size and beam_size > 1:
            return self._beam_translate(src, src_lens, max_len, beam_size, length_penalty)
        B = src.size(0)
        enc_out, hidden = self.encoder(src, src_lens)
        input_token = torch.full((B,), C.SOS_IDX, device=DEVICE, dtype=torch.long)
        generated = []
        for _ in range(max_len):
            if self.attention:
                pred, hidden, _ = self.decoder(input_token, hidden, enc_out, src)
            else:
                pred, hidden = self.decoder(input_token, hidden)
            next_tok = pred.argmax(1)
            generated.append(next_tok)
            input_token = next_tok
        return torch.stack(generated, dim=1)           # [B, max_len]

    @torch.no_grad()
    def _beam_translate(self, src, src_lens, max_len, beam_size, length_penalty):
        """批处理 beam search（RNN / RNN+Attention 共用）。

        返回 [B, T] 的目标 token 张量（含 <eos> 或 <pad>），可直接交给 Vocab.decode。
        """
        B = src.size(0)
        K = beam_size
        V = self.tgt_vocab_size
        enc_out, hidden = self.encoder(src, src_lens)
        n_layers, _, H = hidden.shape
        enc_b = enc_out.repeat_interleave(K, dim=0)     # [B*K, Ls, H]
        src_b = src.repeat_interleave(K, dim=0)         # [B*K, Ls]
        hidden = hidden.unsqueeze(2).expand(n_layers, B, K, H) \
                         .reshape(n_layers, B * K, H).contiguous()

        scores = torch.full((B, K), -1e9, device=DEVICE)
        scores[:, 0] = 0.0                              # 初始仅第 0 条 beam 有效
        seqs = torch.full((B, K, 1), C.SOS_IDX, dtype=torch.long, device=DEVICE)
        finished = torch.zeros((B, K), dtype=torch.bool, device=DEVICE)

        for _ in range(max_len):
            last = seqs[:, :, -1].reshape(B * K)
            if self.attention:
                pred, hidden, _ = self.decoder(last, hidden, enc_b, src_b)
            else:
                pred, hidden = self.decoder(last, hidden)
            logp = F.log_softmax(pred, dim=-1).view(B, K, V)
            # 已结束的 beam 冻结：只允许以 0 概率续接 EOS，分数不再变化
            eos_only = torch.full_like(logp, -1e9)
            eos_only[:, :, C.EOS_IDX] = 0.0
            logp = torch.where(finished.unsqueeze(-1), eos_only, logp)

            top_scores, top_idx = (scores.unsqueeze(-1) + logp) \
                .view(B, K * V).topk(K, dim=-1)
            parent = top_idx // V
            tok = top_idx % V
            t = seqs.size(2)
            parent_seq = seqs.gather(1, parent.unsqueeze(-1).expand(B, K, t))
            seqs = torch.cat([parent_seq, tok.unsqueeze(-1)], dim=-1)
            finished = finished.gather(1, parent) | (tok == C.EOS_IDX)
            scores = top_scores
            hidden = hidden.view(n_layers, B, K, H).gather(
                2, parent.unsqueeze(0).unsqueeze(-1).expand(n_layers, B, K, H)
            ).reshape(n_layers, B * K, H).contiguous()
            if finished.all():
                break

        return self._select_best(seqs, scores, finished, length_penalty)

    @staticmethod
    def _select_best(seqs, scores, finished, length_penalty):
        """按长度惩罚归一化分数选每条样本的最佳 beam，并截断到首个 EOS/PAD。"""
        B, K, _ = seqs.shape
        tokens = seqs[:, :, 1:]                          # 去掉 SOS，[B,K,T]
        T = tokens.size(2)
        ar = torch.arange(T, device=DEVICE)
        is_eos = tokens == C.EOS_IDX
        has_eos = is_eos.any(dim=-1)
        first_idx = is_eos.float().argmax(dim=-1)        # 无 EOS 时为 0
        lengths = torch.where(has_eos, first_idx + 1,
                              torch.full_like(first_idx, T)).float()
        lp = ((5.0 + lengths) / 6.0) ** length_penalty
        norm = scores / lp
        best = norm.argmax(dim=-1)                       # [B]
        rows = torch.arange(B, device=DEVICE)
        best_tok = tokens[rows, best]
        best_has = has_eos[rows, best]
        best_first = first_idx[rows, best]
        valid = (~best_has.unsqueeze(-1)) | (ar.unsqueeze(0) <= best_first.unsqueeze(-1))
        return torch.where(valid, best_tok, torch.full_like(best_tok, C.PAD_IDX))


# ============================================================
#  2. RNN + Bahdanau Attention
# ============================================================
class BahdanauAttention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn = nn.Linear(hid_dim * 2, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, enc_out, src):
        mask = (src != C.PAD_IDX).float()                # [B, Ls]
        h = hidden[-1].unsqueeze(1).expand(-1, enc_out.size(1), -1)  # [B, Ls, H]
        energy = torch.tanh(self.attn(torch.cat([h, enc_out], dim=2)))  # [B, Ls, H]
        score = self.v(energy).squeeze(2)                # [B, Ls]
        score = score.masked_fill(mask == 0, -1e10)
        weights = F.softmax(score, dim=1)                # [B, Ls]
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)  # [B, H]
        return context, weights


class AttentionDecoderGRU(nn.Module):
    """输入 = concat(上一词向量, 上下文向量)；预测 = concat(RNN输出, 上下文, 词向量)。"""
    def __init__(self, vocab_size, emb_dim, hid_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=C.PAD_IDX)
        self.attention = BahdanauAttention(hid_dim)
        self.rnn = nn.GRU(emb_dim + hid_dim, hid_dim, num_layers=n_layers,
                          batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.fc_out = nn.Linear(hid_dim * 2 + emb_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, enc_out, src):
        emb = self.dropout(self.embedding(input_token.unsqueeze(1)))  # [B,1,E]
        context, weights = self.attention(hidden, enc_out, src)       # [B,H], [B,Ls]
        rnn_input = torch.cat([emb, context.unsqueeze(1)], dim=2)     # [B,1,E+H]
        out, hidden = self.rnn(rnn_input, hidden)                     # [B,1,H]
        pred = self.fc_out(torch.cat([out.squeeze(1), context, emb.squeeze(1)], dim=1))
        return pred, hidden, weights


# ============================================================
#  3. 从零实现 Transformer Seq2Seq
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=None, dropout=0.1):
        super().__init__()
        if max_len is None:
            # 至少覆盖配置的最大序列长度（源/目标截断长度 + 特殊符号），并保留 512 下限
            max_len = max(512, C.MAX_LEN + 2)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))          # [1, max_len, d]
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, offset=0):
        # offset 用于 KV cache 增量解码：当前位置从 offset 开始取位置编码
        end = offset + x.size(1)
        if end > self.pe.size(1):
            raise ValueError(
                f"位置编码长度不足: 需要 {end}，当前 max_len={self.pe.size(1)}，"
                "请增大 PositionalEncoding 的 max_len 或检查 config.MAX_LEN")
        return self.dropout(x + self.pe[:, offset:end])


class MultiHeadAttention(nn.Module):
    """手写多头注意力：Q/K/V 投影 -> 缩放点积 -> 拼接 -> 输出投影。"""
    def __init__(self, d_model, nhead):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.dk = d_model // nhead
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)

    def _project_q(self, query):
        B = query.size(0)
        return self.Wq(query).view(B, -1, self.nhead, self.dk).transpose(1, 2)

    def _project_kv(self, key, value):
        B = key.size(0)
        k = self.Wk(key).view(B, -1, self.nhead, self.dk).transpose(1, 2)
        v = self.Wv(value).view(B, -1, self.nhead, self.dk).transpose(1, 2)
        return k, v

    def _attend(self, query, k, v, mask=None):
        B = query.size(0)
        q = self._project_q(query)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dk)  # [B,h,Lq,Lk]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e10)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.Wo(out), attn

    def forward(self, query, key, value, mask=None, past_kv=None, use_cache=False):
        """标准训练/并行前向；use_cache=True 时额外返回当前 (k, v) 缓存。

        past_kv 非空表示增量解码：key/value 只包含当前新 token，拼接在旧缓存之后。
        """
        k, v = self._project_kv(key, value)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        out, attn = self._attend(query, k, v, mask)
        if use_cache:
            return out, attn, (k, v)
        return out, attn

    def forward_with_kv(self, query, kv, mask=None):
        """增量解码：复用已缓存的 K/V，只投影并计算当前 query。"""
        return self._attend(query, kv[0], kv[1], mask)


class FeedForward(nn.Module):
    def __init__(self, d_model, ffn_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, ffn_dim, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead)
        self.ffn = FeedForward(d_model, ffn_dim, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        attn_out, _ = self.self_attn(x, x, x, src_mask)
        x = self.ln1(x + self.dropout(attn_out))     # 残差 + LN（post-norm）
        ffn_out = self.ffn(x)
        x = self.ln2(x + self.dropout(ffn_out))
        return x


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, ffn_dim, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead)
        self.cross_attn = MultiHeadAttention(d_model, nhead)
        self.ffn = FeedForward(d_model, ffn_dim, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, memory_mask):
        self_out, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.ln1(x + self.dropout(self_out))
        cross_out, cross_attn = self.cross_attn(x, memory, memory, memory_mask)
        x = self.ln2(x + self.dropout(cross_out))
        x = self.ln3(x + self.dropout(self.ffn(x)))
        return x, cross_attn

    def forward_step(self, x, memory, self_mask, memory_mask,
                     past_self_kv=None, past_cross_kv=None):
        """KV cache 增量解码的单步前向（x 只含当前位置 token，形状 [N,1,d]）。

        返回 (更新后的 x, 新 self-attn KV, cross-attn KV)。
        """
        self_out, _, self_kv = self.self_attn(
            x, x, x, self_mask, past_kv=past_self_kv, use_cache=True)
        x = self.ln1(x + self.dropout(self_out))
        if past_cross_kv is None:
            # 第一步从编码器 memory 计算 cross-attn 的 K/V 并缓存，后续步骤复用
            cross_out, _, cross_kv = self.cross_attn(
                x, memory, memory, memory_mask, use_cache=True)
        else:
            cross_out, _ = self.cross_attn.forward_with_kv(x, past_cross_kv, memory_mask)
            cross_kv = past_cross_kv
        x = self.ln2(x + self.dropout(cross_out))
        x = self.ln3(x + self.dropout(self.ffn(x)))
        return x, self_kv, cross_kv


class TransformerSeq2Seq(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size):
        super().__init__()
        self.d_model = C.TFM_D_MODEL
        self.src_embed = nn.Embedding(src_vocab_size, C.TFM_D_MODEL, padding_idx=C.PAD_IDX)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, C.TFM_D_MODEL, padding_idx=C.PAD_IDX)
        self.pe = PositionalEncoding(C.TFM_D_MODEL, dropout=C.DROPOUT)
        self.encoders = nn.ModuleList([
            TransformerEncoderLayer(C.TFM_D_MODEL, C.TFM_NHEAD, C.TFM_FFN_DIM, C.DROPOUT)
            for _ in range(C.TFM_ENC_LAYERS)])
        self.decoders = nn.ModuleList([
            TransformerDecoderLayer(C.TFM_D_MODEL, C.TFM_NHEAD, C.TFM_FFN_DIM, C.DROPOUT)
            for _ in range(C.TFM_DEC_LAYERS)])
        self.fc_out = nn.Linear(C.TFM_D_MODEL, tgt_vocab_size)
        # 权重共享（target embedding 与输出投影），减少参数量、稳定训练
        self.fc_out.weight = self.tgt_embed.weight

    def _build_masks(self, src, tgt):
        B, Ls = src.shape
        Lt = tgt.shape[1]
        # key padding mask: [B,1,1,L]
        src_pad = (src != C.PAD_IDX).view(B, 1, 1, Ls)
        tgt_pad = (tgt != C.PAD_IDX).view(B, 1, 1, Lt)
        # 因果 mask: [1,1,Lt,Lt]，下三角为 1
        causal = torch.tril(torch.ones(Lt, Lt, device=DEVICE)).view(1, 1, Lt, Lt)
        tgt_mask = causal * tgt_pad
        memory_mask = src_pad
        return src_pad, tgt_mask, memory_mask

    def encode(self, src):
        x = self.pe(self.src_embed(src) * math.sqrt(self.d_model))
        src_mask = (src != C.PAD_IDX).view(src.size(0), 1, 1, -1)
        for layer in self.encoders:
            x = layer(x, src_mask)
        return x, src_mask

    def forward(self, src, tgt):
        memory, memory_mask = self.encode(src)
        x = self.pe(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        _, tgt_mask, _ = self._build_masks(src, tgt)
        for layer in self.decoders:
            x, _ = layer(x, memory, tgt_mask, memory_mask)
        return self.fc_out(x)

    def _decode_step(self, tokens, pos, memory, memory_mask, history_mask, cache=None):
        """增量解码一步：只处理当前位置 token，并返回更新后的逐层 KV cache。

        tokens: [N] 当前输入 token；pos: 当前绝对位置（用于位置编码）；
        history_mask: [N,1,1,pos+1] 对历史 token 的 padding mask；
        cache: 每层 ((self_k,self_v), (cross_k,cross_v))，首次为 None。
        """
        x = self.pe(self.tgt_embed(tokens).unsqueeze(1) * math.sqrt(self.d_model),
                    offset=pos)
        new_cache = []
        for i, layer in enumerate(self.decoders):
            past_self, past_cross = cache[i] if cache is not None else (None, None)
            x, self_kv, cross_kv = layer.forward_step(
                x, memory, history_mask, memory_mask,
                past_self_kv=past_self, past_cross_kv=past_cross)
            new_cache.append((self_kv, cross_kv))
        return self.fc_out(x[:, 0, :]), new_cache

    @staticmethod
    def _reorder_cache(cache, parent, B, K):
        """beam 重排后同步重排 KV cache：parent 为 [B,K] 的父 beam 下标。"""
        if cache is None:
            return None
        new_cache = []
        for self_kv, cross_kv in cache:
            def gather(t):
                nhead, L, dk = t.size(1), t.size(2), t.size(3)
                t = t.view(B, K, nhead, L, dk)
                idx = parent.view(B, K, 1, 1, 1).expand(B, K, nhead, L, dk)
                return t.gather(1, idx).reshape(B * K, nhead, L, dk)
            new_cache.append(((gather(self_kv[0]), gather(self_kv[1])),
                              (gather(cross_kv[0]), gather(cross_kv[1]))))
        return new_cache

    @torch.no_grad()
    def translate(self, src, src_lens=None, max_len=50, beam_size=1, length_penalty=0.6,
                  use_cache=True):
        if beam_size and beam_size > 1:
            return self._beam_translate(src, max_len, beam_size, length_penalty,
                                        use_cache=use_cache)
        if use_cache:
            return self._greedy_translate_cached(src, max_len)
        return self._greedy_translate_uncached(src, max_len)

    @torch.no_grad()
    def _greedy_translate_uncached(self, src, max_len):
        B = src.size(0)
        memory, memory_mask = self.encode(src)
        ys = torch.full((B, 1), C.SOS_IDX, device=DEVICE, dtype=torch.long)
        for _ in range(max_len):
            x = self.pe(self.tgt_embed(ys) * math.sqrt(self.d_model))
            _, tgt_mask, _ = self._build_masks(src, ys)
            h = x
            for layer in self.decoders:
                h, _ = layer(h, memory, tgt_mask, memory_mask)
            logits = self.fc_out(h[:, -1, :])        # [B, V]
            next_tok = logits.argmax(1, keepdim=True)
            ys = torch.cat([ys, next_tok], dim=1)
        return ys[:, 1:]                                # 去掉起始 <sos>

    @torch.no_grad()
    def _greedy_translate_cached(self, src, max_len):
        """KV cache 贪心解码：每步只前向当前 token，与未缓存版本输出一致。"""
        B = src.size(0)
        memory, memory_mask = self.encode(src)
        ys = torch.full((B, 1), C.SOS_IDX, device=DEVICE, dtype=torch.long)
        tokens = torch.full((B,), C.SOS_IDX, device=DEVICE, dtype=torch.long)
        cache = None
        for pos in range(max_len):
            history_mask = (ys != C.PAD_IDX).view(B, 1, 1, -1)
            logits, cache = self._decode_step(tokens, pos, memory, memory_mask,
                                              history_mask, cache)
            next_tok = logits.argmax(1)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            tokens = next_tok
        return ys[:, 1:]                                # 去掉起始 <sos>

    @torch.no_grad()
    def _beam_translate(self, src, max_len, beam_size, length_penalty, use_cache=True):
        """Transformer 批处理 beam search。返回 [B, T] 目标 token 张量。"""
        if use_cache:
            return self._beam_translate_cached(src, max_len, beam_size, length_penalty)
        return self._beam_translate_uncached(src, max_len, beam_size, length_penalty)

    @torch.no_grad()
    def _beam_translate_uncached(self, src, max_len, beam_size, length_penalty):
        B = src.size(0)
        K = beam_size
        V = self.fc_out.out_features
        memory, memory_mask = self.encode(src)
        memory_b = memory.repeat_interleave(K, dim=0)          # [B*K, Ls, d]
        mask_b = memory_mask.repeat_interleave(K, dim=0)       # [B*K, 1, 1, Ls]

        scores = torch.full((B, K), -1e9, device=DEVICE)
        scores[:, 0] = 0.0
        ys = torch.full((B, K, 1), C.SOS_IDX, dtype=torch.long, device=DEVICE)
        finished = torch.zeros((B, K), dtype=torch.bool, device=DEVICE)

        for _ in range(max_len):
            ys_flat = ys.reshape(B * K, -1)
            Lt = ys_flat.size(1)
            x = self.pe(self.tgt_embed(ys_flat) * math.sqrt(self.d_model))
            tgt_pad = (ys_flat != C.PAD_IDX).view(B * K, 1, 1, Lt)
            causal = torch.tril(torch.ones(Lt, Lt, device=DEVICE)).view(1, 1, Lt, Lt)
            tgt_mask = causal * tgt_pad
            h = x
            for layer in self.decoders:
                h, _ = layer(h, memory_b, tgt_mask, mask_b)
            logp = F.log_softmax(self.fc_out(h[:, -1, :]), dim=-1).view(B, K, V)
            eos_only = torch.full_like(logp, -1e9)
            eos_only[:, :, C.EOS_IDX] = 0.0
            logp = torch.where(finished.unsqueeze(-1), eos_only, logp)

            top_scores, top_idx = (scores.unsqueeze(-1) + logp) \
                .view(B, K * V).topk(K, dim=-1)
            parent = top_idx // V
            tok = top_idx % V
            t = ys.size(2)
            parent_ys = ys.gather(1, parent.unsqueeze(-1).expand(B, K, t))
            ys = torch.cat([parent_ys, tok.unsqueeze(-1)], dim=-1)
            finished = finished.gather(1, parent) | (tok == C.EOS_IDX)
            scores = top_scores
            if finished.all():
                break

        return Seq2SeqRNN._select_best(ys, scores, finished, length_penalty)

    @torch.no_grad()
    def _beam_translate_cached(self, src, max_len, beam_size, length_penalty):
        """KV cache beam search：逐步扩展而非每步重算整段前缀。"""
        B = src.size(0)
        K = beam_size
        N = B * K
        V = self.fc_out.out_features
        memory, memory_mask = self.encode(src)
        memory_b = memory.repeat_interleave(K, dim=0)          # [B*K, Ls, d]
        mask_b = memory_mask.repeat_interleave(K, dim=0)       # [B*K, 1, 1, Ls]

        scores = torch.full((B, K), -1e9, device=DEVICE)
        scores[:, 0] = 0.0
        ys = torch.full((B, K, 1), C.SOS_IDX, dtype=torch.long, device=DEVICE)
        finished = torch.zeros((B, K), dtype=torch.bool, device=DEVICE)
        cur = torch.full((N,), C.SOS_IDX, dtype=torch.long, device=DEVICE)
        cache = None

        for pos in range(max_len):
            history_mask = (ys.reshape(N, -1) != C.PAD_IDX).view(N, 1, 1, -1)
            logits, cache = self._decode_step(cur, pos, memory_b, mask_b,
                                              history_mask, cache)
            logp = F.log_softmax(logits, dim=-1).view(B, K, V)
            eos_only = torch.full_like(logp, -1e9)
            eos_only[:, :, C.EOS_IDX] = 0.0
            logp = torch.where(finished.unsqueeze(-1), eos_only, logp)

            top_scores, top_idx = (scores.unsqueeze(-1) + logp) \
                .view(B, K * V).topk(K, dim=-1)
            parent = top_idx // V
            tok = top_idx % V
            t = ys.size(2)
            parent_ys = ys.gather(1, parent.unsqueeze(-1).expand(B, K, t))
            ys = torch.cat([parent_ys, tok.unsqueeze(-1)], dim=-1)
            finished = finished.gather(1, parent) | (tok == C.EOS_IDX)
            scores = top_scores
            if finished.all():
                break
            cache = self._reorder_cache(cache, parent, B, K)
            cur = tok.reshape(N)

        return Seq2SeqRNN._select_best(ys, scores, finished, length_penalty)
