# Autocorrect · kiểm tra cấu trúc trước model

[Statement chính thức](https://github.com/AI-Community-Contest/solutions/blob/main/round-1/statements/autocorrect.md), [reference](https://github.com/AI-Community-Contest/solutions/blob/main/round-1/autocorrect.ipynb). Mỗi cặp noisy/clean cùng số ký tự; sửa một label trên mỗi vị trí, không cần seq2seq. Reference dùng chunk256/stride128, BiGRU và inference CPU. Validation trong reference có cắt768 ký tự; lượt mới chấm full-length để tránh mất phần cuối văn bản. Model random init, vocab train-fold only; không tính thống kê để fit từ test. CSV không header, thứ tự test giữ nguyên.

| Paper đã đọc | Idea giữ lại | Giới hạn chuyển sang bài này |
|---|---|---|
| [NeuSpell](https://aclanthology.org/2020.emnlp-demos.21/) | Context và noise channel cụ thể quan trọng | Không tải pretrained/tool weights hoặc noise corpus ngoài |
| [Character-Aware Neural Language Models](https://arxiv.org/abs/1508.06615) | Character convolution biểu diễn lỗi chữ | Paper dự đoán từ; CharCNN theo vị trí ở đây là adaptation |
| [Context-aware Stand-alone Neural Spelling Correction](https://aclanthology.org/2020.findings-emnlp.37/) | Correction như sequence labeling, so lỗi overcorrection | Chỉ chuyển idea, không dùng pretrained LM của paper |
| [Soft-Masked BERT](https://aclanthology.org/2020.acl-main.82/) | Phân biệt copy và thay ký tự; detection/correction | Không dùng BERT; copy-logit bias đơn giản chưa phải soft-masking |
| [TCN sequence evaluation](https://arxiv.org/abs/1803.01271) | Dilated convolutions tăng receptive field với chi phí thấp | Mạng tại đây hai chiều cho correction, không gọi là causal TCN reproduction |

Ba cấu hình khóa trước train: R01 character confusion; R02 noisy trigram counts + shrinkage8 về unigram; R03 scratch48-dim CharCNN, dilation1/2/4/1, copy bias2, chunk256/stride224, budget180s. Các cấu hình là ứng viên, chưa có score.

Split theo clean-text group để duplicate không sang validation. Metric CER dùng Levenshtein thật, không đổi thành Hamming. Chấm cả input chưa sửa để thấy có overcorrection hay không. Inference test CPU phải <250s. Kiểm tra ba nhóm lỗi: vị trí vốn đúng bị sửa sai; lỗi chưa được sửa; phần đuôi tài liệu dài. Dùng ký tự thay BPE vì đơn vị output bắt buộc khớp từng ký tự. Training CNN trên T4, inference CPU theo flow reference; thống kê R01/R02 chạy CPU.
