# Autocorrect R07

ensemble. Train8985 rows, validation1586 rows group-disjoint theo clean text; test2643 rows. Random-init/train-only vocabulary; CPU inference theo điều kiện bài.

CER validation **0.05307502**, public **0.0533**, private 0.0531 (chỉ lưu); CPU inference43.03s. Output autocorrect/R07/submission.csv; Kaggle script376584638.

Ensemble sửa ít lỗi gốc hơn R06 nhưng gây ít lỗi mới hơn nhiều:3.838 so6.951. Tăng copy margin0→.1/.2/.3 đều làm validation kém; chọn0. BiGRU yếu khi chạy riêng vẫn có thể đóng góp vào ensemble, nhưng chưa có leave-one-model-out ablation để quy toàn bộ gain cho nó.

[Report](report.json), [phân tích lỗi](validation_error_analysis.json), [kết quả tổng](../RESULTS.md). Source `a33bab91ab1d631f606b5ca60d114eb740a73032`; notebook execute dùng chung ở thư mục cha, không giả lập notebook riêng cho mỗi run. Private scores không dùng để tune/chọn.
