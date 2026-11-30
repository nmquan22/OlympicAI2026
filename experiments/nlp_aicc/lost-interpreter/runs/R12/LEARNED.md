# R12 · Instruction BiGRU với operand values

Giữ parser/BPE/operand channel và SmoothL1 của R09; đổi instruction GRU thành hai chiều, ghép final state hai chiều với masked mean/max. Không thêm pretrained weights. MAE **14.631564**, so R09 **15.813640**, giảm **7.47%**; so best cũ R08 **15.308851**, giảm **4.42%**. Best epoch 58/60; code 103.21s, peak 74.46MiB. Submission 5000 dòng hợp lệ; parser pass và không cắt mất instruction.

Theo số lệnh: ≤4 **4.5086 (757)**; 5–8 **16.2386 (1475)**; 9–16 **21.5232 (768)**. So R11, R12 tốt hơn ở nhóm ngắn và trung bình nhưng kém ở nhóm dài (R11 20.8842). Ba nhóm phải kiểm tra tiếp: programs dài; output lớn; sai dấu. Có thể hai representation bổ sung nhau nhưng chưa thử ensemble, không ghi điểm ensemble giả.

Kết luận: ứng viên validation tốt nhất mới. Best còn gần cuối training nên thử thêm seed trước, rồi mới so budget dài hơn có kiểm soát. Một seed/holdout chưa chứng minh cải thiện tổng quát; chưa có điểm Kaggle mới.

Bằng chứng: notebook tải trực tiếp từ Saved Version đã successful, giữ đủ output cả batch. run.log chỉ trích đoạn của cấu hình này; report.json lấy nguyên NLP_RUN_RESULT. Các phép so sánh với R04/R08/R09/R12 dùng đối chứng lịch sử cùng split, chưa rerun nhiều seed.
