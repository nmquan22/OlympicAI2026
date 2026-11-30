# Tiếp tục luyện NLP · 01/12/2026

Điểm xuất phát được kiểm tra ở main `0e8e6ea`: 58 cấu hình hoàn tất, 58 submission có điểm. Phiên Kaggle `shareaccc3a` còn đăng nhập; Active Events trống trước khi chạy. Không chạy lại 58 cấu hình cũ. Các thử nghiệm sau dùng lại data/split/seed và giới hạn T4 của từng bài; chỉ thêm cấu hình mới. Không dùng private score để chọn idea.

## Bằng chứng và giả thuyết

Lost Interpreter R08: fixed holdout MAE 15.30885; nhóm ≤4 lệnh 5.91, 5–8 lệnh 16.64, 9–16 lệnh 22.01. Pooling trung bình/max có thể làm mất trạng thái cuối, nhưng chưa chứng minh đây là nguyên nhân duy nhất. R09 typed operands đạt 15.81364; curriculum R10 giảm chất lượng còn 16.31780.

Moment Match R12: validation 0.69405 ở epoch 3, đến epoch 10 còn 0.64306 trong khi train loss giảm từ 0.7369 xuống 0.3720. Nhiều dự đoán sai có confidence >0.96. Kiểm tra regularization trước khi tăng độ phức tạp kiến trúc.

| Bài / Run | Thay đổi đã khóa trước khi train | Đối chứng |
|---|---|---|
| Lost R11 | BPE BiGRU: ghép trạng thái cuối hai chiều vào masked mean/max | R08; chỉ đổi representation/head width |
| Lost R12 | Instruction BiGRU: hai chiều, giữ operand chính xác và ghép cả hai trạng thái cuối | R09; đây là kiểm tra hướng đọc, không gọi là interpreter thực thi thật |
| Moment R13 | Label smoothing 0.1 | R04 |
| Moment R14 | Hai stochastic forwards, CE trung bình + symmetric KL, alpha 1 | R04 |
| Moment R15 | Label smoothing 0.1 + Soft-DTW | R12; so R13 để xét tính bổ sung |

Giới hạn: một seed, đối chứng lịch sử cùng code path; không kết luận significance. Early stop giữ nguyên. R-Drop tốn hai forward, chi phí phải ghi riêng. Mỗi batch xuất submission theo run, logits và log; chưa có điểm thì để null. Không coi queued là trained. Tối đa hai Saved Version đang chạy, không dừng job của người dùng.

## Năm nguồn đọc cho lựa chọn lần này

1. [Learning to Execute](https://arxiv.org/abs/1410.4615): RNN học ánh xạ chương trình → kết quả; cho động lực giữ trạng thái theo thứ tự. Không chứng minh thêm final state chắc chắn tăng điểm.
2. [Neural Arithmetic Units](https://arxiv.org/abs/2001.05016): arithmetic bias và vấn đề ngoại suy. Chưa dùng NAU/NMU ở hai lượt này vì chưa xác nhận semantics từng opcode; numeric channel hiện tại không được gọi là NAU.
3. [R-Drop](https://arxiv.org/abs/2106.14448): regularize hai output distributions bằng KL hai chiều. R14 dùng đúng dạng loss trên bốn lựa chọn, không tải pretrained model.
4. [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629): smoothing và calibration, có trade-off cho distillation. R13/R15 kiểm tra smoothing; không dùng teacher.
5. [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271): TCN là phương án kiểm tra memory nếu final-state GRU vẫn lỗi theo độ dài. Chưa triển khai/chưa đo, giữ như bước sau.

Kiểm tra bắt buộc trước training: final-state shape, padding invariance với độ dài khác nhau, backward gradients hữu hạn và loss R-Drop/smoothing. Không nạp checkpoint/tokenizer mới. Moment chỉ dùng fastText do bài cấp.
