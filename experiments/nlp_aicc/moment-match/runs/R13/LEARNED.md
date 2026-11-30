# R13 · Label smoothing

BPE train-only + fastText do đề cấp → IDF late interaction → CNN → bốn logits. Chỉ thêm label smoothing 0.1 vào CE so R04; architecture, split và seed giữ nguyên. Validation **0.694995 (736/1059)** so R04 **0.691218 (732/1059)**: +4 mẫu. Best epoch 3; epoch 10 còn 0.649669. Code 62.41s, peak 211.65MiB; submission 1970 dòng hợp lệ.

Smoothing giảm mean confidence margin còn 0.4095 nhưng chưa chặn overfit. Ba nhóm lỗi quan sát trong worst examples: action/object đồng nghĩa; candidate dùng cùng vật thể nhưng thứ tự khác; mô tả giản lược/thiếu sự kiện. Đây là phân loại định tính từ tám worst cases, không phải tỷ lệ toàn validation.

Kết luận: tín hiệu nhỏ ở một seed, không đủ chứng minh cải thiện vững. Leaderboard chưa nộp; không dùng private để chọn cấu hình.

Bằng chứng: notebook tải trực tiếp từ Saved Version đã successful, giữ đủ output cả batch. run.log chỉ trích đoạn của cấu hình này; report.json lấy nguyên NLP_RUN_RESULT. Các phép so sánh với R04/R08/R09/R12 dùng đối chứng lịch sử cùng split, chưa rerun nhiều seed.
