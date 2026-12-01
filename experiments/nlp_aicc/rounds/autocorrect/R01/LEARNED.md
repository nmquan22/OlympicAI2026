# Autocorrect R01

Train-only character confusion channel. Train8985 rows, validation1586 rows group-disjoint theo clean text; test2643 rows. Random-init/train-only vocabulary; CPU inference theo điều kiện bài.

CER validation **0.10701347**, public **0.1080**, private 0.1076 (chỉ lưu); CPU inference5.71s. Output autocorrect/R01/submission_kaggle.csv; Kaggle script376581869.

Character confusion không nhìn context, chỉ cải thiện rất ít so với input chưa sửa. Fit train-only là baseline kiểm tra noise channel; chưa đủ cho lỗi phụ thuộc từ/ngữ cảnh.

[Report](report.json), [phân tích lỗi](validation_error_analysis.json), [kết quả tổng](../RESULTS.md). Source `974090a78c9020f69ded6e61883e0a72b24c01b9`; notebook execute dùng chung ở thư mục cha, không giả lập notebook riêng cho mỗi run. Private scores không dùng để tune/chọn.
