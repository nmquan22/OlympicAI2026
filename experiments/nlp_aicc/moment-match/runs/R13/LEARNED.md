# R13 · Label smoothing trên late interaction

Validation accuracy **0.694995**, tốt hơn R04 **0.691218** đúng **4/1059 mẫu**. T4 62.41s, peak 211.65MiB; submission 1970 dòng hợp lệ. Chỉ thêm smoothing 0.1, giữ architecture/split/seed. Best epoch 3; epoch 10 còn 0.649669, nên overfit chưa hết.

Ba nhóm cần phân tích tiếp: đồng nghĩa noun/action không khớp; nhiều candidate cùng vật thể khác thứ tự; dự đoán sai tự tin cao. Nhóm lỗi này quan sát ở output/reference trước, chưa có thống kê phân nhóm đầy đủ cho R13. Kết luận: có tín hiệu nhỏ, chưa đủ gọi cải thiện vững. Không dùng private để chọn cấu hình; leaderboard chưa nộp.

Bằng chứng: số được đọc từ output Kaggle thật; bản lưu này là tóm tắt các trường đo, không giả lập notebook đã execute. Xem version trong evidence.json để đọc toàn bộ log.
