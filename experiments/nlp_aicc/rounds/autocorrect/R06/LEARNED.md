# Autocorrect R06

cnn_bigru. Train8985 rows, validation1586 rows group-disjoint theo clean text; test2643 rows. Random-init/train-only vocabulary; CPU inference theo điều kiện bài.

CER validation **0.05408169**, public **0.0539**, private 0.0540 (chỉ lưu); CPU inference20.08s. Output autocorrect/R06/submission.csv; Kaggle script376584638.

CNN + BiGRU giảm CER so với từng nhánh. Đây là bằng chứng cho hybrid trong recipe đã chạy, vẫn cần seed/split khác để kết luận ổn định.

[Report](report.json), [phân tích lỗi](validation_error_analysis.json), [kết quả tổng](../RESULTS.md). Source `a33bab91ab1d631f606b5ca60d114eb740a73032`; notebook execute dùng chung ở thư mục cha, không giả lập notebook riêng cho mỗi run. Private scores không dùng để tune/chọn.
