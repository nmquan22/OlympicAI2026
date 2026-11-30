# R14 · R-Drop không thắng ở cấu hình này

Giữ R04; hai forward với dropout khác nhau, trung bình CE rồi cộng symmetric KL alpha=1. Validation **0.688385 (729/1059)** so R04 **0.691218 (732/1059)**: giảm 3 mẫu. Best epoch 3; code 77.84s, peak 320.45MiB. Submission 1970 dòng đúng schema.

Mean margin 0.5020, 330 mẫu sai. Với architecture này dropout chủ yếu ở head, vì thế KL có thể đang regularize classifier mà chưa giải quyết mismatch giữa action/object hoặc thứ tự sự kiện. Đây là suy luận từ cấu trúc model và lỗi, chưa phải ablation đã chứng minh. Ba nhóm lỗi cần giữ: synonym lexical, thứ tự sự kiện, candidate cùng chủ đề nhưng sai action.

Kết luận: không giữ R-Drop alpha=1 làm mặc định; tốn thêm runtime/memory mà không tăng validation. Một seed chưa đủ bác bỏ phương pháp nói chung. Không tune alpha theo private test.

Bằng chứng: notebook tải trực tiếp từ Saved Version đã successful, giữ đủ output cả batch. run.log chỉ trích đoạn của cấu hình này; report.json lấy nguyên NLP_RUN_RESULT. Các phép so sánh với R04/R08/R09/R12 dùng đối chứng lịch sử cùng split, chưa rerun nhiều seed.
