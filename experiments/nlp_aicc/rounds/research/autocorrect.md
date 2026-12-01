# Autocorrect · kiểm tra cấu trúc trước model

[Statement chính thức](https://github.com/AI-Community-Contest/solutions/blob/main/round-1/statements/autocorrect.md), [reference](https://github.com/AI-Community-Contest/solutions/blob/main/round-1/autocorrect.ipynb). Mỗi cặp noisy/clean cùng số ký tự; sửa một label trên mỗi vị trí, không cần seq2seq. Reference dùng chunk256/stride128, BiGRU và inference CPU. Validation trong reference có cắt768 ký tự; lượt mới chấm full-length để tránh mất phần cuối văn bản. Model random init, vocab train-fold only; không tính thống kê để fit từ test. Đề gốc dùng CSV không header; mirror Kaggle thực tế dùng **id,corrected có header**, id=0..2642 theo baseline trong data explorer. Thứ tự test giữ nguyên.

| Paper đã đọc | Idea giữ lại | Giới hạn chuyển sang bài này |
|---|---|---|
| [NeuSpell](https://aclanthology.org/2020.emnlp-demos.21/) | Context và noise channel cụ thể quan trọng | Không tải pretrained/tool weights hoặc noise corpus ngoài |
| [Character-Aware Neural Language Models](https://arxiv.org/abs/1508.06615) | Character convolution biểu diễn lỗi chữ | Paper dự đoán từ; CharCNN theo vị trí ở đây là adaptation |
| [Context-aware Stand-alone Neural Spelling Correction](https://aclanthology.org/2020.findings-emnlp.37/) | Correction như sequence labeling, so lỗi overcorrection | Chỉ chuyển idea, không dùng pretrained LM của paper |
| [Soft-Masked BERT](https://aclanthology.org/2020.acl-main.82/) | Phân biệt copy và thay ký tự; detection/correction | Không dùng BERT; copy-logit bias đơn giản chưa phải soft-masking |
| [TCN sequence evaluation](https://arxiv.org/abs/1803.01271) | Dilated convolutions tăng receptive field với chi phí thấp | Mạng tại đây hai chiều cho correction, không gọi là causal TCN reproduction |

Ba cấu hình khóa trước train: R01 character confusion; R02 noisy trigram counts + shrinkage8 về unigram; R03 scratch48-dim CharCNN, dilation1/2/4/1, copy bias2, chunk256/stride224, budget180s. R01–R03 đã train và chấm; xem bảng score trong ../autocorrect/SCORES.csv.

Split theo clean-text group để duplicate không sang validation. Metric CER dùng Levenshtein thật, không đổi thành Hamming. Chấm cả input chưa sửa để thấy có overcorrection hay không. Inference test CPU phải <250s. Kiểm tra ba nhóm lỗi: vị trí vốn đúng bị sửa sai; lỗi chưa được sửa; phần đuôi tài liệu dài. Dùng ký tự thay BPE vì đơn vị output bắt buộc khớp từng ký tự. Training CNN trên T4, inference CPU theo flow reference; thống kê R01/R02 chạy CPU.


## Failure analysis sau R03 và batch tiếp theo

R03 sửa được60.476 ký tự vốn sai nhưng làm sai thêm9.803 ký tự vốn đúng trên1.005.294 ký tự validation. Đây là thống kê căn chỉnh ký tự; CER chọn model vẫn dùng edit distance. Nhóm khó gồm các cặp i/o, r/t và lỗi cách từ, tên riêng, chữ hoa. Các ví dụ lỗi theo source/truth/prediction nằm trong run_v1.log; không dùng test labels.

CER validation còn giảm ở epoch16 nên thử tăng budget thay vì kết luận đã hội tụ. R04 mở receptive field bằng dilation1/2/4/8/4/1, dim64, LayerNorm/dropout, budget240s. R05 BiGRU64 mỗi chiều để thêm context hai chiều. R06 CNN+BiGRU để kết hợp ngữ cảnh cục bộ và chuỗi. R07 ensemble xác suất đồng trọng số R04/R05/R06, chỉ thay ký tự nếu xác suất thắng copy vượt margin; margin0/.1/.2/.3 chọn bằng CER validation, báo rõ calibration trên cùng holdout. Các inference phải chạy CPU<250s, mỗi vị trí được phủ đúng một lần, margin48/window256/stride160. Đây là adaptation từ5 paper đã đọc ở trên, chưa gán mức tăng tưởng tượng.
