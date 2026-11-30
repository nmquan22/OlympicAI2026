# R11 · Final state bổ sung mean/max pooling

BPE → packed two-layer BiGRU → concat(mean,max,final-forward,final-backward) → MLP scalar. SmoothL1 và fixed 3000-sample holdout giữ như R08. MAE **15.120790**, so R08 **15.308851**, giảm **1.23%**. Best epoch 18/27; code 94.82s, peak 121.42MiB. Submission 5000 dòng, ID khớp và giá trị hữu hạn.

Theo số lệnh: ≤4 **6.6799 (757)**; 5–8 **16.4519 (1475)**; 9–16 **20.8842 (768)**. Tổng MAE tốt hơn R08 dù nhóm ngắn kém hơn mức 5.91 của R08; không được suy rộng rằng mọi độ dài đều tăng.

Ba nhóm lỗi: dài/composition; độ lớn kết quả; sai dấu. Worst cases gồm nhãn 994 đoán 115.65 và nhãn -716 đoán +179.24. Model chưa thực thi arithmetic ổn định. Kết luận: thêm final state giúp nhẹ ở một seed; còn lỗi số học lớn, không gọi đây là interpreter chính xác.

Bằng chứng: notebook tải trực tiếp từ Saved Version đã successful, giữ đủ output cả batch. run.log chỉ trích đoạn của cấu hình này; report.json lấy nguyên NLP_RUN_RESULT. Các phép so sánh với R04/R08/R09/R12 dùng đối chứng lịch sử cùng split, chưa rerun nhiều seed.
