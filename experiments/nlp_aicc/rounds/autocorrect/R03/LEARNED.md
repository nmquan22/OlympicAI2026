# Autocorrect R03

Scratch dilated character CNN; full-length overlapping CPU inference. Train8985 rows, validation1586 rows group-disjoint theo clean text; test2643 rows. Random-init/train-only vocabulary; CPU inference theo điều kiện bài.

CER validation **0.06781598**, public **0.0683**, private 0.0681 (chỉ lưu); CPU inference8.84s. Output autocorrect/R03/submission_kaggle.csv; Kaggle script376581869.

Scratch CharCNN tốt hơn counts; còn học ở epoch16. Sửa60.476 lỗi nhưng gây9.803 lỗi mới: overcorrection là failure mode cần theo dõi, không chỉ xem loss.

[Report](report.json), [phân tích lỗi](validation_error_analysis.json), [kết quả tổng](../RESULTS.md). Source `974090a78c9020f69ded6e61883e0a72b24c01b9`; notebook execute dùng chung ở thư mục cha, không giả lập notebook riêng cho mỗi run. Private scores không dùng để tune/chọn.
