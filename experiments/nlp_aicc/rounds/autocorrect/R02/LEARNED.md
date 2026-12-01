# Autocorrect R02

Train-only noisy trigram context with smoothed backoff. Train8985 rows, validation1586 rows group-disjoint theo clean text; test2643 rows. Random-init/train-only vocabulary; CPU inference theo điều kiện bài.

CER validation **0.09066601**, public **0.0915**, private 0.0912 (chỉ lưu); CPU inference38.98s. Output autocorrect/R02/submission_kaggle.csv; Kaggle script376581869.

Noisy trigram + smoothed unigram backoff cải thiện rõ so với unigram. Vẫn thiếu context dài và không giải được ambiguity chỉ bằng ba ký tự.

[Report](report.json), [phân tích lỗi](validation_error_analysis.json), [kết quả tổng](../RESULTS.md). Source `974090a78c9020f69ded6e61883e0a72b24c01b9`; notebook execute dùng chung ở thư mục cha, không giả lập notebook riêng cho mỗi run. Private scores không dùng để tune/chọn.
