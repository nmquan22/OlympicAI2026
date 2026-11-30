# NLP continuation · Kết quả 01/12/2026

Đã hoàn tất **5/5 cấu hình mới trên Tesla T4**, hai Saved Version đều successful. Tổng workflow: **63 cấu hình đã train, 58 submissions có điểm**. Năm output mới chưa nộp Kaggle; public/private score đều null. Notebook đã execute, stdout, config, validation, thời gian và bài học đã lưu đầy đủ. Kiểm tra padding invariance, shape, finite gradients, R-Drop/smoothing đều pass trước khi train.

| Bài / Run | Thay đổi | Validation | Đối chứng lịch sử | Code | Peak GPU |
|---|---|---:|---:|---:|---:|
| Lost R11 | Ghép final state hai chiều vào BPE BiGRU | MAE **15.12079** | R08 15.30885 | 94.82s | 121.42MiB |
| Lost R12 | Typed instruction GRU → BiGRU, giữ operand values | MAE **14.63156** | R09 15.81364 | 103.21s | 74.46MiB |
| Moment R13 | R04 + label smoothing 0.1 | Acc **0.69500** | R04 0.69122 | 62.41s | 211.65MiB |
| Moment R14 | R04 + R-Drop alpha 1 | Acc **0.68839** | R04 0.69122 | 77.84s | 320.45MiB |
| Moment R15 | R12 Soft-DTW + smoothing 0.1 | Acc **0.69122** | R12 0.69405 | 91.60s | 211.87MiB |

Code tổng 429.88s (~7.16 phút). Runtime hai notebook gồm startup/output: Lost 224.7s, Moment 262.1s; đây là hai phiên chạy chồng thời gian, không cộng thành elapsed wall time. T4×2 được cấp, code hiện dùng cuda:0, chưa triển khai DDP.

## Học được gì

**Lost R12 là ứng viên validation mới**: giảm MAE 4.42% so best cũ R08, 7.47% so đối chứng typed R09. Số lệnh ≤4: MAE4.5086; 5–8:16.2386; 9–16:21.5232. R11 lại tốt hơn R12 ở nhóm dài (20.8842). Hai cách biểu diễn có vẻ bổ sung nhưng chưa thử ensemble; không ghi điểm ensemble. Worst errors vẫn có sai dấu và sai biên độ lớn, nên đây chưa phải bằng chứng thực thi chương trình chính xác.

**Moment R13 chỉ hơn R04 bốn mẫu**, 736/1059 so732/1059, và hơn best validation cũ R12 đúng một mẫu. Best vẫn epoch3, sau đó giảm. R-Drop thua ba mẫu so R04, tăng memory lên320MiB; Soft-DTW+smoothing thua ba mẫu so R12. Chưa có bằng chứng nên giữ hai recipe phức tạp làm mặc định. Mean margin R13/R14/R15 lần lượt .4095/.5020/.4105; margin thấp hơn không tự chứng minh calibration tốt hơn khi chưa tính ECE/NLL.

Ba nhóm lỗi định tính Moment: action/object đồng nghĩa; candidate cùng chủ đề nhưng khác thứ tự; mô tả lặp hoặc lược sự kiện. Chỉ quan sát worst examples theo confidence, không suy ra tỷ lệ toàn dataset.

## Bằng chứng

- Source khóa trước train: [`4031a672`](https://github.com/nmquan22/OlympicAI2026/commit/4031a672a5d272fa4679e39268a1ced2faa58cb9).
- [Lost V9](https://www.kaggle.com/code/shareaccc3a/aicc-nlp-lost-interpreter-learning-experiments?scriptVersionId=376369828), [notebook đã execute](lost-interpreter/executed.ipynb), [stdout](lost-interpreter/run.log).
- [Moment V12](https://www.kaggle.com/code/shareaccc3a/aicc-nlp-moment-match-learning-experiments?scriptVersionId=376369603), [notebook đã execute](moment-match/executed.ipynb), [stdout](moment-match/run.log).
- [Kế hoạch và năm nguồn research](PLAN.md), [năm file submission đã khóa](SUBMISSION_PLAN.json), [tiến độ toàn workflow](../STATUS.md).

Đã kiểm tra submission theo schema/số dòng/ID/label của từng code path: Lost5000 dòng, Moment1970 dòng. Bộ phê duyệt tự động từ chối thao tác Submit Lost R11 vì yêu cầu hiện tại nêu training/logging, chưa nêu rõ competition submission và thao tác có thể tiêu hao quota. Không thử nộp lại hay chuyển đường nộp. Năm file sẵn sàng tại Saved Versions trên; chưa có score mới.

Một seed, validation dùng chọn checkpoint, đối chứng lịch sử cùng split. Chênh lệch nhỏ chưa được kiểm tra bằng paired bootstrap hoặc multi-seed. Bước tiếp có căn cứ: tái lập R12 trên seed khác; phân tích sai số theo output magnitude/dấu; so ngân sách dài hơn vì best epoch58/60. Với Moment, ưu tiên paired error/seed trước khi mở rộng kiến trúc. Các bước này là đề xuất, chưa chạy.
