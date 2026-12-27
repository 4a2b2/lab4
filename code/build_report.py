"""按实验报告模板重建 实验报告_新版.docx（严格控制在 5 页以内）。

以现有 实验报告_新版.docx 为模板载体（保留模板的页面设置、页眉页脚、
样式、公式段落、编号与个人信息表），清空正文后按真实实验产物重新组织内容：
- results/test_metrics.json             统一协议测试集指标（avg checkpoint + beam 5/0.6）
- results/decoding_grid.json            贪心基线与 Transformer beam/alpha 网格
- results/kv_cache_verification.json    KV cache 一致性与耗时验证
- results/*_meta.json / *_log.json      训练规模与曲线
- results/predictions.json              输出示例

运行：python code/build_report.py
导出 PDF：用 Word 打开生成的 docx 另存为 report.pdf（或运行 README 中的 PowerShell 命令）。
"""
import copy
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.table import Table

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DOCX = os.path.join(ROOT, "实验报告_新版.docx")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "code", "results")


def load_json(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def f2(x):
    return "-" if x is None else f"{x:.2f}"


doc = Document(DOCX)
body = doc.element.body
sectPr = body.find(qn("w:sectPr"))

# ---------- 1. 从当前文档中保留模板元素 ----------
eq_paras = [copy.deepcopy(p._p) for p in doc.paragraphs if p.style.name == "公式"]
info_tbl = copy.deepcopy(doc.tables[0]._tbl)
info_data = [[c.text.strip() for c in row.cells] for row in doc.tables[0].rows]


def _numpr_after(heading_text):
    seen = False
    for p in doc.paragraphs:
        if p.style.name == "Heading 1" and p.text.strip() == heading_text:
            seen = True
            continue
        if seen and p._p.pPr is not None and p._p.pPr.numPr is not None:
            return copy.deepcopy(p._p.pPr.numPr)
    raise RuntimeError(f"未找到 {heading_text} 后的编号段落")


num_pr = {
    "goal": _numpr_after("实验目的"),
    "env": _numpr_after("实验环境"),
    "disc": _numpr_after("讨论"),
}

for ch in list(body):
    if ch is not sectPr:
        body.remove(ch)


def place(el):
    sectPr.addprevious(el)
    return el


def para(text, style="Body Text", numbering=None, align=None, size=None, bold=False):
    p = doc.add_paragraph(style=style)
    if numbering is not None:
        pPr = p._p.get_or_add_pPr()
        pPr.insert(1, copy.deepcopy(numbering))
    run = p.add_run(text)
    if size:
        run.font.size = Pt(size)
    if bold:
        run.font.bold = True
    if align is not None:
        p.alignment = align
    place(p._p)
    return p


def caption(text, keep_next=True):
    p = para(text, style="Caption", align=WD_ALIGN_PARAGRAPH.CENTER, size=10.5)
    p.paragraph_format.keep_with_next = keep_next
    return p


def figure(name, width_cm, cap_text):
    path = os.path.join(FIG, name)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    spacing = pPr.makeelement(qn("w:spacing"), {
        qn("w:before"): "40", qn("w:after"): "30",
        qn("w:line"): "240", qn("w:lineRule"): "auto",
    })
    pPr.append(spacing)
    p.add_run().add_picture(path, width=Cm(width_cm))
    place(p._p)
    caption(cap_text, keep_next=False)


def make_table(rows, widths_cm, font_size=9.0):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tbl = t._tbl
    tblPr = tbl.tblPr
    # 固定列宽：显式写入 tblGrid 与 tblW，避免 Word 自动压缩列宽导致表头换行
    for tag in ("w:tblLayout", "w:tblCellMar"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    layout = tblPr.makeelement(qn("w:tblLayout"), {qn("w:type"): "fixed"})
    tblPr.append(layout)
    total_tw = int(sum(widths_cm) / 2.54 * 1440)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = tblPr.makeelement(qn("w:tblW"), {})
        tblPr.append(tblW)
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(total_tw))
    cell_mar = tblPr.makeelement(qn("w:tblCellMar"), {})
    for side, val in (("top", 0), ("left", 60), ("bottom", 0), ("right", 60)):
        el = cell_mar.makeelement(qn(f"w:{side}"), {})
        el.set(qn("w:w"), str(val)); el.set(qn("w:type"), "dxa")
        cell_mar.append(el)
    tblPr.append(cell_mar)
    grid_el = tbl.find(qn("w:tblGrid"))
    for gc, w in zip(grid_el.findall(qn("w:gridCol")), widths_cm):
        gc.set(qn("w:w"), str(int(w / 2.54 * 1440)))
    for j, w in enumerate(widths_cm):
        for row in t.rows:
            row.cells[j].width = Cm(w)
    for i, row in enumerate(rows):
        trPr = t.rows[i]._tr.get_or_add_trPr()
        cant = trPr.makeelement(qn("w:cantSplit"), {})
        trPr.append(cant)
        for j, val in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)
            if i == 0:
                r.font.bold = True
    place(t._tbl)
    return t


# ---------- 2. 读取真实实验产物 ----------
test = load_json("test_metrics.json")
grid = load_json("decoding_grid.json")
kv = load_json("kv_cache_verification.json")
preds = load_json("predictions.json")
meta = {n: load_json(f"{n}_meta.json") for n in ("rnn", "attn", "transformer")}
LABEL = {"rnn": "RNN", "attn": "RNN+Attention", "transformer": "Transformer"}

# ---------- 3. 标题与基本信息 ----------
para("实验四：基于 Seq2Seq 的英德机器翻译", style="Title",
     align=WD_ALIGN_PARAGRAPH.CENTER)

info = Table(info_tbl, body)
info_cols = [1280, 1900, 1280, 3700]
grid_tbl = info_tbl.find(qn("w:tblGrid"))
for gc, w in zip(grid_tbl.findall(qn("w:gridCol")), info_cols):
    gc.set(qn("w:w"), str(w))
for row in info.rows:
    for j, w in enumerate(info_cols):
        row.cells[j].width = Cm(w / 567)
for i, row in enumerate(info.rows):
    for j, val in enumerate(info_data[i]):
        c = row.cells[j]
        p = c.paragraphs[0]
        if p.runs:
            p.runs[0].text = val
            for extra in p.runs[1:]:
                extra.text = ""
        else:
            p.add_run(val)
place(info_tbl)

# ---------- 4. 实验目的 ----------
para("实验目的", style="Heading 1")
para("本实验在 Multi30k 英德平行语料上实现序列到序列（Seq2Seq）神经机器翻译，"
     "对比循环神经网络、加性注意力与从零实现的 Transformer，并掌握数据预处理、"
     "模型训练、解码优化与多指标评测的完整流程。", style="First Paragraph")
para("具体目标包括：", style="Body Text")
for t in [
    "理解编码器—解码器框架、Bahdanau 注意力、Transformer 自注意力与 KV cache 增量解码的原理。",
    "从零实现 RNN Seq2Seq、RNN+Attention 与 Transformer 三种模型并完成训练。",
    "使用 BLEU、ROUGE-L 与 BERTScore 统一评估，并在统一协议下量化 beam search、长度惩罚、权重平均与解码加速的收益。",
]:
    para(t, style="Compact", numbering=num_pr["goal"])

# ---------- 5. 实验环境 ----------
para("实验环境", style="Heading 1")
para("本实验的软硬件环境如下：", style="First Paragraph")
for t in [
    "操作系统：Windows 11 64 位（训练在 CPU 上完成，评测在同一 CPU 环境）",
    "编程语言：Python 3.13；深度学习框架：PyTorch 2.15.0（CPU 版）",
    "主要依赖：datasets、transformers、sacrebleu、rouge_score、bert_score、matplotlib",
]:
    para(t, style="Compact", numbering=num_pr["env"])

# ---------- 6. 实验原理 ----------
para("实验原理", style="Heading 1")
para("问题定义", style="Heading 2")
para("给定英德平行句对训练集合：", style="First Paragraph")
place(eq_paras[0])
para("其中 xᵢ 为英文源句，yᵢ 为对应的德文译文，共 29,000 对。"
     "目标是学习参数为 θ 的条件概率模型 pθ(y|x)，通过贪心或 beam search 解码逐词生成译文。",
     style="First Paragraph")
para("优化目标", style="Heading 2")
para("模型通过最小化负对数似然进行训练：", style="First Paragraph")
place(eq_paras[1])
para("其中 ℓ(·,·) 为交叉熵损失，训练采用 label smoothing = 0.1 与梯度裁剪（max_norm = 1.0）。"
     "Bahdanau 注意力以 score(hₜ,hₛ)=vᵀtanh(W[hₜ;hₛ]) 对齐源端位置；"
     "Transformer 多头自注意力为 Attention(Q,K,V)=softmax(QKᵀ/√dₖ)V。",
     style="First Paragraph")
para("解码与缓存。beam search 每步保留累计对数概率最高的 K 个候选，按长度归一化分数 "
     "s(ŷ)=log P(ŷ|x)/[(5+|ŷ|)/6]^α 选择最优译文。Transformer 增量解码时第 t 步只计算当前 "
     "token 的 qₜ 并复用缓存的 K₁..ₜ、V₁..ₜ，避免重复投影历史前缀；beam 重排时按 parent "
     "同步重排各层缓存。", style="Body Text")

# ---------- 7. 实验方法 ----------
para("实验方法", style="Heading 1")
para("数据处理", style="Heading 2")
para("使用 bentrevett/multi30k，train/valid/test = 29,000/1,014/1,000 句对，原始划分保持不变。"
     "预处理为小写化 + 正则分词（标点两侧加空格），仅在训练集构建词表（min_freq = 2，"
     "源端 5,896、目标端 7,843，含 <pad>/<unk>/<sos>/<eos>），最大句长 48；"
     "batch 内按长度 padding，RNN 使用 pack_padded_sequence。", style="First Paragraph")

para("模型实现", style="Heading 2")
para(f"三种模型均为编码器—解码器结构：RNN 为单层 GRU（E=H=128，{meta['rnn']['params']/1e6:.2f}M 参数）；"
     f"Attention 在解码端加入 Bahdanau 加性注意力（{meta['attn']['params']/1e6:.2f}M）；"
     f"Transformer 手写位置编码、4 头注意力、FFN 与 post-norm 残差（d=128，2+2 层，"
     f"{meta['transformer']['params']/1e6:.2f}M 参数）。统一采用 Adam（lr=1e-3，weight_decay=1e-4）、"
     "dropout=0.2、label smoothing=0.1、梯度裁剪 1.0、ReduceLROnPlateau（factor=0.5，patience=2），"
     "随机种子 42；RNN/Attention 的教师强制比例按 epoch 从 1.0 线性衰减至下限 0.5，"
     "Transformer 则始终以完整目标前缀并行训练。", style="First Paragraph")
para("解码与权重。训练期验证以贪心解码控制耗时；测试统一在 <eos> 处自然停止。"
     "训练代码保留最后 3 个 epoch 权重副本并保存 *_swa.pt；统一评估默认对每个模型取 "
     "avg(best,last)（实测 RNN 的 avg(best,last) 与 rnn_swa.pt 完全一致，"
     "Attention/Transformer 的 best 与 last 文件相同）。Transformer.translate 默认启用 KV cache："
     "每层缓存自注意力与交叉注意力的 K/V，位置编码按绝对位置 offset 取值，beam 时通过 "
     "_reorder_cache 同步重排；保留 use_cache=False 分支作为一致性对照。", style="Body Text")

para("统一评估协议与解码网格", style="Heading 2")
para("原测试脚本按 swa→best→last 回退，导致三模型实际加载的 checkpoint 不一致。"
     "本工作更新 test_all.py：默认对三个模型统一使用 avg(best,last) 权重、同一 beam（K=5，α=0.6）"
     "与同一测试集（1,000 句），并记录协议到 test_protocol.json。进一步由 run_grid.py 在同一权重"
     "与测试集上比较三模型贪心基线，并对 Transformer 做 beam 宽度 K∈{1,3,5,8} × 长度惩罚 "
     "α∈{0,0.6,1.0} 小网格：所有配置计算 BLEU-1/2/4 与 ROUGE-L，对贪心、默认 (5,0.6) 及 "
     "BLEU-4 最优配置计算 BERTScore（backbone 固定为 microsoft/deberta-large-mnli，默认参数，"
     "取 Average F1×100）。", style="Body Text")

# ---------- 8. 实验结果与分析 ----------
para("实验结果与分析", style="Heading 1")
para("定量结果", style="Heading 2")
para("表 1 为统一协议（avg(best,last) + Beam K=5, α=0.6）下三种模型在测试集上的结果。",
     style="First Paragraph")
caption("表 1　统一协议下三种模型测试集性能")
rows = [["模型", "BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L", "BERTScore F1"]]
for n in ("rnn", "attn", "transformer"):
    m = test[n]
    rows.append([LABEL[n], f2(m["bleu1"]), f2(m["bleu2"]), f2(m["bleu4"]),
                 f2(m["rouge_l"]), f2(m["bertscore_f1"])])
make_table(rows, [3.5, 2.5, 2.5, 2.5, 2.7, 3.3])
b = {n: test[n]["bleu4"] for n in test}
bt = test["transformer"]; br = test["rnn"]; ba = test["attn"]
para(f"Transformer 在全部指标上最优，BLEU-4 达 {f2(bt['bleu4'])}，较 RNN 提升 "
     f"{bt['bleu4']-br['bleu4']:.2f}；RNN+Attention 较 RNN 提升 "
     f"{ba['bleu4']-br['bleu4']:.2f}（ROUGE-L +{ba['rouge_l']-br['rouge_l']:.2f}，"
     f"BERTScore +{ba['bertscore_f1']-br['bertscore_f1']:.2f}），验证注意力缓解信息瓶颈的作用；"
     "但 Attention 参数量为 5.06M，高于 RNN 的 1.96M，故该增益包含容量与注意力的共同贡献。",
     style="Body Text")

caption("表 2　统一权重下贪心与 Beam 解码对比（测试集 1,000 句）")
rows = [["模型", "贪心 BLEU-4", "Beam BLEU-4", "ΔBLEU-4", "贪心 ROUGE-L", "Beam ROUGE-L"]]
for n in ("rnn", "attn", "transformer"):
    g = grid["greedy"][n]
    rows.append([LABEL[n], f2(g["bleu4"]), f2(test[n]["bleu4"]),
                 f"+{test[n]['bleu4']-g['bleu4']:.2f}", f2(g["rouge_l"]),
                 f2(test[n]["rouge_l"])])
make_table(rows, [3.4, 2.6, 2.6, 2.4, 2.8, 2.8], font_size=8.8)
d_r = test["rnn"]["bleu4"] - grid["greedy"]["rnn"]["bleu4"]
d_a = test["attn"]["bleu4"] - grid["greedy"]["attn"]["bleu4"]
d_t = test["transformer"]["bleu4"] - grid["greedy"]["transformer"]["bleu4"]
para(f"表 2 显示 beam 搜索对三个模型均有稳定提升（BLEU-4 分别 +{d_r:.2f}、+{d_a:.2f}、"
     f"+{d_t:.2f}），且不增加训练成本；同时统一权重后，三模型的对比不再受 checkpoint 选择差异影响。",
     style="Body Text")

caption("表 3　模型规模与训练概况")
rows = [["模型", "参数量", "Epoch", "训练时间", "最佳验证 BLEU-4"]]
for n in ("rnn", "attn", "transformer"):
    m = meta[n]
    rows.append([LABEL[n], f"{m['params']/1e6:.2f}M", str(m["epochs"]),
                 f"{m['total_train_time_sec']/60:.1f} min", f2(m["best_val_bleu4"])])
make_table(rows, [3.6, 2.4, 2.0, 2.8, 4.2])

para("可视化分析", style="Heading 2")
para("训练过程与输出示例如图 1—图 2、表 4 所示。", style="First Paragraph")
figure("training_overview.png", 15.0, "图 1　训练/验证损失与验证集 BLEU-4 曲线")
para(f"图 1 显示三模型损失均持续下降：RNN 前期收敛快但验证损失停在约 3.5；Attention 最终约 3.05；"
     f"Transformer 初始损失较高（约 10.1）但最终验证损失最低（约 2.76），验证 BLEU-4 在后期达到 "
     f"{f2(meta['transformer']['best_val_bleu4'])}，体现自注意力的拟合能力与较长预热需求。",
     style="Body Text")
figure("attention_heatmap.png", 7.4, "图 2　RNN+Attention 注意力对齐热力图（样本）")
para("图 2 中生成德语名词（如 Hut、orangefarbenen）时注意力集中在对应英文词上，说明加性注意力"
     "学到了跨语言对齐；功能词注意力较分散，与英德语序差异有关。", style="Body Text")
caption("表 4　测试集输出示例对比（统一协议 Beam K=5, α=0.6）")
ex1, ex2 = preds[0], preds[1]
rows = [
    ["项目", "示例 1", "示例 2"],
    ["源句 (EN)", ex1["source"], ex2["source"]],
    ["参考译文 (DE)", ex1["reference"], ex2["reference"]],
    ["RNN", ex1["rnn"], ex2["rnn"]],
    ["RNN+Attention", ex1["attn"], ex2["attn"]],
    ["Transformer", ex1["transformer"], ex2["transformer"]],
]
make_table(rows, [3.4, 7.3, 7.2], font_size=8.0)
para("由表 4 可见，RNN 易重复词（etwas etwas）与漏译；Attention 能较完整译出颜色和名词；"
     "Transformer 词序与语法最接近参考，但低频专名（Boston Terrier）仍会产出 <unk>。",
     style="Body Text")

para("改进验证：KV cache、统一协议与解码网格", style="Heading 2")
caption("表 5　Transformer KV cache 正确性与解码耗时（测试集 1,000 句，CPU）")
rows = [["解码方式", "未缓存 (s)", "KV cache (s)", "加速比", "逐句输出一致"]]
for key, name in (("greedy", "贪心 K=1"), ("beam5", "Beam K=5, α=0.6")):
    c = kv["cases"][key]
    rows.append([name, f"{c['uncached_sec']:.2f}", f"{c['cached_sec']:.2f}",
                 f"{c['speedup']:.2f}×", f"{c['n_sentences']-c['mismatched_sentences']}/{c['n_sentences']}"])
make_table(rows, [3.8, 2.4, 2.8, 2.2, 3.2], font_size=8.8)
kg, kb = kv["cases"]["greedy"], kv["cases"]["beam5"]
para(f"在完整测试集上，KV cache 与未缓存前缀重算的输出逐句完全一致（贪心与 beam 均 "
     f"{kg['n_sentences']}/{kg['n_sentences']}），验证了位置编码 offset、交叉注意力缓存与 "
     f"beam 缓存重排的正确性；贪心解码由 {kg['uncached_sec']:.1f}s 降至 {kg['cached_sec']:.1f}s"
     f"（{kg['speedup']:.2f}×），beam 解码由 {kb['uncached_sec']:.1f}s 降至 {kb['cached_sec']:.1f}s"
     f"（{kb['speedup']:.2f}×），因此测试评估默认启用 KV cache。", style="Body Text")

caption("表 6　Transformer 解码网格（测试集 1,000 句，avg 权重）")
rows = [["K", "α", "BLEU-4", "ROUGE-L", "BERTScore F1"]]
for r in grid["transformer_beam_grid"]:
    rows.append([str(r["beam"]), f"{r['alpha']:.1f}", f2(r["bleu4"]),
                 f2(r["rouge_l"]), f2(r.get("bertscore_f1"))])
make_table(rows, [1.8, 1.8, 2.6, 2.8, 3.2], font_size=8.5)
bb = grid["best_by_bleu4"]; brt = grid["best_by_rouge_l"]
grid_rows = grid["transformer_beam_grid"]


def _row(K, a):
    return next(r for r in grid_rows if r["beam"] == K and abs(r["alpha"] - a) < 1e-9)


best_row = _row(bb["beam"], bb["alpha"])
defrow = _row(5, 0.6)
grow = _row(1, 0.0)
a0row, a1row = _row(5, 0.0), _row(5, 1.0)
rouge_row = _row(brt["beam"], brt["alpha"])
bs_note = (f"、BERTScore {f2(best_row.get('bertscore_f1'))}"
           if best_row.get("bertscore_f1") is not None else "")
para(f"表 6 中 BERTScore 仅对贪心、默认 (5,0.6) 与 BLEU-4 最优配置计算，其余为 “-”。"
     f"贪心→默认 (5,0.6) 的 BLEU-4/ROUGE-L 为 {f2(grow['bleu4'])}→{f2(defrow['bleu4'])} / "
     f"{f2(grow['rouge_l'])}→{f2(defrow['rouge_l'])}；网格内 BLEU-4 最优为 "
     f"K={bb['beam']}, α={bb['alpha']:.1f}（BLEU-4 {f2(best_row['bleu4'])}、ROUGE-L "
     f"{f2(best_row['rouge_l'])}{bs_note}），ROUGE-L 最优为 K={brt['beam']}, α={brt['alpha']:.1f}"
     f"（{f2(rouge_row['rouge_l'])}）。K=5 时 α 由 0 增至 1.0，BLEU-4 由 {f2(a0row['bleu4'])} "
     f"变为 {f2(a1row['bleu4'])}，ROUGE-L 由 {f2(a0row['rouge_l'])} 变为 {f2(a1row['rouge_l'])}，"
     f"说明 α 改变长度偏好且对不同指标的影响方向不同；K=8 相对 K=5 的指标增益有限，而解码耗时"
     f"由默认的 {defrow['decode_sec']:.1f}s 增至 {best_row['decode_sec']:.1f}s，"
     "故默认 (5,0.6) 综合性价比最高，最终测试评估采用该设置并启用 KV cache。", style="Body Text")

# ---------- 9. 讨论 ----------
para("讨论", style="Heading 1")
para("通过统一协议与改进实验，观察到以下现象：", style="First Paragraph")
for t in [
    f"统一 checkpoint 与解码后，Transformer 仍以 BLEU-4 {f2(bt['bleu4'])}、BERTScore "
    f"{f2(bt['bertscore_f1'])} 全面领先；Attention 较 RNN 提升 {ba['bleu4']-br['bleu4']:.2f} BLEU-4，"
    "但其 5.06M 参数大于 RNN 的 1.96M，且训练耗时约为 RNN 的 3.4 倍，需结合参数量与时间解读。",
    f"解码策略是零训练成本的收益来源：beam 使三模型 BLEU-4 分别提升 {d_r:.2f}、{d_a:.2f}、"
    f"{d_t:.2f}；网格显示默认 (5,0.6) 已接近最优，增大 K 或调整 α 的边际收益变小而解码耗时增加。",
    f"KV cache 在保证输出逐句一致的前提下将 Transformer 贪心/beam 解码加速 "
    f"{kg['speedup']:.2f}×/{kb['speedup']:.2f}×，显著降低了自回归评估开销；但训练阶段 CPU 上 "
    "Transformer 仍约为 RNN 的 5.5 倍，主要来自 15 轮训练与逐层矩阵运算。",
    "注意力热力图与输出示例表明：Attention 学到了名词语义对齐；Transformer 词序更自然；"
    "三模型对低频专名仍产出 <unk>，长句偶有重复，受词表规模、29k 训练数据与单随机种子限制。",
]:
    para(t, style="Compact", numbering=num_pr["disc"])

# ---------- 10. 实验总结 ----------
para("实验总结", style="Heading 1")
para(f"本实验从零实现了 RNN Seq2Seq、RNN+Attention 与 Transformer，在 Multi30k 上完成训练与"
     f"统一评测。Transformer 以 BLEU-4 {f2(bt['bleu4'])}、BERTScore {f2(bt['bertscore_f1'])} 最优；"
     f"Attention 以少量结构改动显著提升 RNN；beam search 与长度惩罚在不增加训练成本下进一步改善"
     f"指标，KV cache 在输出不变的前提下将解码加速约 {kb['speedup']:.1f} 倍。"
     "后续可引入 BPE 子词、warmup 学习率、延长训练与 GPU 训练以改善未登录词与长句生成质量。",
     style="First Paragraph")

# ---------- 11. 参考文献 ----------
para("参考文献", style="参考文献标题")
for t in [
    "[1] Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. NeurIPS, 2017.",
    "[2] Bahdanau D, Cho K, Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR, 2015.",
    "[3] Sutskever I, Vinyals O, Le Q V. Sequence to Sequence Learning with Neural Networks. NeurIPS, 2014.",
    "[4] Zhang T, Kishore V, Wu F, et al. BERTScore: Evaluating Text Generation with BERT. ICLR, 2020.",
    "[5] Wu Y, Schuster M, Chen Z, et al. Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation. arXiv:1609.08144, 2016.",
]:
    para(t, style="参考文献条目")

doc.save(DOCX)
print("saved:", DOCX)
