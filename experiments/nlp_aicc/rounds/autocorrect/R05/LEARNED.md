# Autocorrect R05

bigru. Train8985 rows, validation1586 rows group-disjoint theo clean text; test2643 rows. Random-init/train-only vocabulary; CPU inference theo điều kiện bài.

CER validation **0.06808556**, public **0.0681**, private 0.0684 (chỉ lưu); CPU inference12.08s. Output autocorrect/R05/submission.csv; Kaggle script376584638.

BiGRU riêng không vượt CNN dài trong cùng budget240s. Tính tuần tự hai chiều chưa đủ để thắng khả năng trích local patterns của convolution; không chọn model chỉ vì tên kiến trúc.

[Report](report.json), [phân tích lỗi](validation_error_analysis.json), [kết quả tổng](../RESULTS.md). Source `a33bab91ab1d631f606b5ca60d114eb740a73032`; notebook execute dùng chung ở thư mục cha, không giả lập notebook riêng cho mỗi run. Private scores không dùng để tune/chọn.
