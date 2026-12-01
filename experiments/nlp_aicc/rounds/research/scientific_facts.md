# Scientific Facts: xác minh claim dựa trên evidence đã cho

Đọc5 primary papers/PDF ngày01/12/2026. Source đã chuẩn bị, chưa train dữ liệu. Nhãn SUPPORT/CONTRADICT/NOT_ENOUGH_INFO; CSV mirror datapointID,answer cần đối chiếu file thật trước nộp như bài Autocorrect.

| Paper | Idea áp dụng | Giới hạn |
|---|---|---|
| [SciFact, EMNLP2020](https://aclanthology.org/2020.emnlp-main.609/) | Phân biệt evidence retrieval, rationale selection và label verification | Bài AICC đã cấp evidence; không cần tự thêm bước tìm tài liệu ngoài |
| [FEVER, NAACL2018](https://aclanthology.org/N18-1074/) | Không đủ thông tin khác với phản bác; đánh giá confusion theo cả3 lớp | Không lấy Wikipedia/FEVER làm external training corpus |
| [Decomposable Attention, EMNLP2016](https://aclanthology.org/D16-1244/) | Attend–compare–aggregate giữa token claim/evidence | Scratch embeddings; không gọi pooled pair baseline là reproduction của kiến trúc này |
| [ESIM, ACL2017](https://aclanthology.org/P17-1152/) | Local alignment, difference/product features và inference composition | R02 hiện chỉ shared BiGRU + pooled interaction, chưa có full ESIM attention/composition |
| [Transformer, 2017](https://arxiv.org/abs/1706.03762) | Attention cho token hai đoạn tương tác trực tiếp | Encoder nhỏ random init; kết quả translation của paper không chứng minh tăng điểm cho task này |

Recipe đầu: R01 train-fold charTFIDF pair logistic; R02 BPE4096 + shared BiGRU96 + [u,v,abs(u-v),u*v]; R03 segmented Transformer2layers/dim96, claim64tokens/evidence224tokens, weightedCE, AdamW.0008, budget240s. Group theo claim để cùng claim không sang validation; macroF1 cùng confusion matrix. Từ vựng chỉ fit train fold.

Các failure mode cần đo trước khi chọn4 lượt tiếp theo: mất evidence do truncation, negation/quantity mismatch, high-overlap contradiction, NEI bị đoán support, paraphrase thiếu lexical overlap. Mỗi nhóm cần số lượng và score riêng. Nếu truncation chiếm nhiều, chọn sentence bằng overlap chỉ từ input rồi mới encode; nếu token mismatch chiếm nhiều, thêm decomposable/ESIM-style cross alignment; nếu imbalance chính, điều chỉnh loss/threshold bằng validation. Không lấy private leaderboard làm validation.
