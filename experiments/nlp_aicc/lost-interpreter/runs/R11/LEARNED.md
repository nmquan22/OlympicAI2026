# R11 · Giữ trạng thái cuối của BiGRU

BPE → packed BiGRU → concat(mean,max,final-forward,final-backward) → MLP. Giữ SmoothL1 và fixed holdout 3000 mẫu của R08. Validation MAE **15.120790**, so R08 **15.308851**, giảm **1.23%**. T4 94.82s, peak 121.42MiB; submission 5000 dòng, ID và giá trị hữu hạn đã pass.

Ba nhóm cần tách: chuỗi dài; output biên độ lớn; sai dấu kết quả. Trong worst cases R11, nhãn 994 bị đoán 115.65; nhãn -716 bị đoán +179.24. Đây là bằng chứng model vẫn chưa học arithmetic/composition ổn, không thể chỉ gọi lỗi là thiếu context. Kết luận: final state giúp nhẹ ở một seed; cần paired error/seed bổ sung trước khi khẳng định. Leaderboard chưa nộp.

Bằng chứng: số được đọc từ output Kaggle thật; bản lưu này là tóm tắt các trường đo, không giả lập notebook đã execute. Xem version trong evidence.json để đọc toàn bộ log.
