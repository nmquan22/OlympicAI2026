# Essay Gap · coherence và candidate scoring

[Đề](https://www.kaggle.com/competitions/essay-gap-aicc-round-2), [reference BERT](https://github.com/AI-Community-Contest/solutions/blob/main/round-2/essay-gap.ipynb). Input before/after và4 options; output sampleID,answer, metric macroF1 bốn lớp. Reference dùng pretrained bert-base-uncased nên không so score của nó như đối chứng cùng weights. Ba lượt này dùng random init + BPE training-fold only.

| Paper đã đọc | Chuyển idea | Giới hạn |
|---|---|---|
| [Deep Averaging Networks](https://aclanthology.org/P15-1162/) | Pooled context/option là ứng viên nhanh | Không có pretrained embeddings như nhiều setting trong paper |
| [Decomposable Attention](https://aclanthology.org/D16-1244/) | So representation, abs difference và product | R01 chỉ giữ compare features, chưa có token cross-attention |
| [ESIM](https://aclanthology.org/P17-1152/) | Recurrent contextualization trước comparison | R02 BiGRU đơn giản, chưa tái lập ESIM đầy đủ |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Self-attention cho joint context–option representation | Scratch2-layer encoder, không dùng translation model/pretraining |
| [ALBERT](https://arxiv.org/abs/1909.11942) | Sentence order/coherence có thể khác topic similarity | Không tải ALBERT; sentence-order auxiliary còn là bước sau |

R01 shared mean-pooling scorer; R02 shared packed BiGRU; R03 scratch segmented Transformer. Mỗi candidate đi qua cùng scalar head; softmax trên4 điểm. Canary tráo thứ tự candidates phải tráo logits tương ứng ở eval, tránh head học vị trí câu trả lời theo construction. Giữ before-tail80, option64, after-head80 token để không mất vùng gần gap hoặc nuốt trọn budget bởi before. Group split theo exact before+after, không shuffle option thành các ví dụ train/val độc lập.

AdamW8e-4, CE, batch64, tối đa24epochs/240s, patience5; một seed. Ba nhóm lỗi cần xem khi có output: chọn câu cùng topic nhưng không nối logic; pronoun/entity mismatch; nối được before nhưng mâu thuẫn after. Chưa có score cho các cấu hình chuẩn bị này.
