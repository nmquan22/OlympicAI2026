# R15 · Soft-DTW và smoothing chưa bổ sung nhau

Giữ R12 Soft-DTW residual alignment, thêm label smoothing 0.1. Validation **0.691218 (732/1059)** so R12 **0.694051 (735/1059)**: giảm 3 mẫu. So R13 smoothing không DTW **0.694995**, kém 4 mẫu. Best epoch 3; code 91.60s, peak 211.87MiB. Submission 1970 dòng hợp lệ.

Mean margin 0.4105; 327 mẫu sai. Tám worst cases vẫn có candidate cùng vật thể nhưng mô tả hành động khác, từ đồng nghĩa và ngữ cảnh lặp/thiếu sự kiện. Đường căn chỉnh mềm chưa đủ để phân biệt semantics. Không tính phần trăm nhóm lỗi từ mẫu đã chọn theo confidence.

Kết luận: trong ba lượt mới giữ R13 làm ứng viên rẻ hơn; chưa có bằng chứng smoothing + DTW tốt hơn. Chênh vài mẫu cần kiểm tra nhiều seed hoặc paired errors, chưa kết luận significance.

Bằng chứng: notebook tải trực tiếp từ Saved Version đã successful, giữ đủ output cả batch. run.log chỉ trích đoạn của cấu hình này; report.json lấy nguyên NLP_RUN_RESULT. Các phép so sánh với R04/R08/R09/R12 dùng đối chứng lịch sử cùng split, chưa rerun nhiều seed.
