# Autocorrect R04

long_cnn. Train8985 rows, validation1586 rows group-disjoint theo clean text; test2643 rows. Random-init/train-only vocabulary; CPU inference theo điều kiện bài.

CER validation **0.05645911**, public **0.0567**, private 0.0565 (chỉ lưu); CPU inference12.20s. Output autocorrect/R04/submission.csv; Kaggle script376584638.

Context/capacity/budget lớn hơn giúp giảm CER; CNN nhanh, CPU inference12.20s. Vì thay nhiều yếu tố cùng lúc, chưa thể gán mức tăng riêng cho receptive field hay LayerNorm.

[Report](report.json), [phân tích lỗi](validation_error_analysis.json), [kết quả tổng](../RESULTS.md). Source `a33bab91ab1d631f606b5ca60d114eb740a73032`; notebook execute dùng chung ở thư mục cha, không giả lập notebook riêng cho mỗi run. Private scores không dùng để tune/chọn.
