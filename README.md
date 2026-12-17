# Multi30k 英德 Seq2Seq 机器翻译实验

本目录是《当代人工智能》第四次作业的完整实现：从零实现 GRU 编码器-解码器、Bahdanau 注意力
与 Transformer 三种 Seq2Seq 模型，在 Multi30k（en→de）上训练并在测试集上用
BLEU-1/2/4、ROUGE-L、BERTScore（`microsoft/deberta-large-mnli`）统一评测。

## 1. 目录结构

```
code/
  data.py          # arrow 数据读取、分词、词表、长度分桶 DataLoader
  models.py        # RNN(+Bahdanau attention) / 从零实现的 Transformer / 贪心与 beam search
  train.py         # 训练脚本（记录损失、验证 BLEU、梯度范数、训练时间）
  evaluate.py      # 测试集生成 + BLEU / ROUGE-L / BERTScore
  visualize.py     # 训练曲线、梯度范数、注意力热力图、生成过程、注意力统计
data/multi30k/     # 作业提供的数据集（train / validation / test）
checkpoints/       # 训练产物：best.pt、history.json、metrics_*.json、predictions_*.json
figures/           # 报告用图与统计结果
report.docx        # 由实验报告模板生成的最终报告（提交时导出为 report.pdf）
make_report.py     # 读取实验结果并填充报告模板
requirements.txt
```

## 2. 环境

实验在 **CPU** 上完成（Windows 11，20 核，无 GPU），Python 3.13，PyTorch 2.9.0（CPU 版）。

```bash
pip install -r requirements.txt
```

BERTScore 需要 `microsoft/deberta-large-mnli`。首次运行时 `transformers` 会自动下载；
若网络受限，可先下载到本地目录，并用 `--deberta <本地目录>` 指向它（本实验即采用这种方式）。
其余依赖：`pyarrow` 读取数据集，`sacrebleu` 计算 BLEU。

## 3. 训练

三个模型共享同一套数据处理与训练循环，超参数已内置为默认值：

```bash
python code/train.py --model rnn          --hidden 352 --epochs 10 --threads 20
python code/train.py --model rnn_attn     --hidden 352 --epochs 10 --threads 20
python code/train.py --model transformer  --epochs 8  --threads 20
```

- 词表只由训练集统计（min_freq=2），不会改动原始 train/valid/test 划分。
- 每个 epoch 输出训练/验证损失、验证 BLEU、学习率与耗时；`best.pt` 按验证 BLEU 保存。
- `history.json` 记录逐 epoch 曲线和逐 step 梯度范数（同时写入 `grad_norms.npz`）。
- Transformer 使用 7e-4 峰值学习率 + 400 步预热（Noam 形式），RNN 使用 1e-3 + 验证损失减半。

## 4. 评测

```bash
# 测试集 1000 句，beam=4，输出 BLEU-1/2/4、ROUGE-L、BERTScore
python code/evaluate.py --name rnn         --beam 4 --batch-size 16
python code/evaluate.py --name rnn_attn    --beam 4 --batch-size 16
python code/evaluate.py --name transformer --beam 4 --batch-size 16
```

评测文本统一小写、去标点；BLEU 使用 sacrebleu（13a 分词、effective order），
ROUGE-L 为句子级 LCS F 值（β=1.2）的平均，BERTScore 使用
`microsoft/deberta-large-mnli` 第 18 层隐状态、默认参数、取 Average F1。

## 5. 可视化与报告

```bash
python code/visualize.py     # 生成 figures/fig1~fig4 及注意力统计、定性样例
python make_report.py        # 基于 实验报告模板.docx 生成 report.docx
```

`report.docx` 可直接导出 PDF（本实验使用 LibreOffice 转换），
模板中的标题层级、字体、编号和公式均保持不变。

## 6. 实验结果摘要

测试集（1 000 句，beam=4，CPU）上的结果：

| 模型 | 参数量 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore-F1 |
|---|---|---|---|---|---|---|
| RNN | 9.06M | 49.86 | 38.57 | 22.58 | 49.78 | 74.07 |
| RNN+Attention | 9.62M | 54.50 | 42.44 | 25.23 | 52.91 | 75.34 |
| Transformer | 9.05M | 66.92 | 56.55 | 40.42 | 65.97 | 82.96 |

训练设置：batch=128，Adam，label smoothing=0.1，梯度裁剪 1.0；RNN/RNN+Attention 训练 10 个 epoch，
Transformer 训练 8 个 epoch。三种模型在同一台 20 核 CPU 上并行训练，总耗时约 51/65/48 分钟。

## 7. 实现要点

- **RNN**：2 层 GRU，词向量 256、隐状态 352，dropout 0.3；注意力变体在解码每一步用
  Bahdanau 加性注意力对编码器输出加权，参数仅增加 0.56M。
- **Transformer**：d_model=256、8 头、编码/解码各 3 层、FFN 1024、正弦位置编码、
  Post-LN、输出与目标词向量共享权重；未使用 `nn.Transformer` 封装。
- **批处理**：按源句长度分桶，桶内降序，配合 `pack_padded_sequence` 减少 padding。
- **解码**：验证用贪心，测试用 beam search（beam=4，长度惩罚 0.6）。
- **可复现性**：固定随机种子；所有超参数与词表大小写入 `checkpoints/*/config.json`。
