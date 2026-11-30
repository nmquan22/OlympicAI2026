# Các round NLP còn lại

Phạm vi tiếp tục theo mạch luyện NLP: tất cả bài NLP và bài kết hợp CV–NLP còn lại trong danh mục AICC chính thức Round0–12. Không tính lại sáu bài đã có63 cấu hình và63 submissions được chấm. Chưa mở rộng sang mọi bài CV/ML/audio của39 task.

| Round | Bài | Nơi chạy | Trạng thái ban đầu | Hướng đọc/triển khai |
|---|---|---|---|---|
| 1 | Autocorrect | Kaggle `autocorrect-aicc-round-1-2` | Code R01–R03 sẵn; cần chấp nhận terms để attach data | Confusion channel → noisy trigram backoff → scratch CharCNN; full-length CPU inference <250s |
| 2 | Essay Gap | Kaggle `essay-gap-aicc-round-2` | Code R01–R03 sẵn, chưa train | Shared candidate scorer → BiGRU → segmented scratch Transformer; group split theo before/after |
| 7 | Polarity | Kaggle `polarity-aicc-round-7` | Đã đọc reference, chưa train | Tách synonym/antonym; đánh giá pair/word overlap; chưa tự ý tải BERT-large chỉ vì reference dùng |
| 7 | Scientific Facts | Kaggle `scientific-facts-aicc-round-7` | Đã đọc reference, chưa train | Claim–evidence NLI; group split theo claim; macroF1; exact output datapointID,answer |
| 8 | Archivist's Cards | Nitro AI Judge | Đã đọc reference; chưa có Kaggle mirror được xác minh | Region–text late interaction, multiscale, symmetric coverage; giữ điều kiện pretrained riêng |
| 9 | Shuffled | Kaggle `shuffled-aicc-round-9` | Đã đọc reference, chưa chạy | Phục hồi positional embeddings của CLIP bị tráo bằng graph/spectral/assignment; model bị tráo là input bắt buộc |
| 12 | Put the Sounds Back Together | Kaggle `put-the-sounds-back-together-aicc-round-12` | Đã đọc full statement và baseline; chờ dữ liệu/terms | [Phân tích cấu trúc và hướng phát triển](research/round12_review.md) |
| 12 | Alakazam | Kaggle `alakazam-aicc-round-12` | Đã đọc full statement và baseline; chờ dữ liệu/terms | [Phân tích cấu trúc và hướng phát triển](research/round12_review.md) |

Nguồn danh mục: [AICC past contests](https://aicc-official.org/contests); code tham khảo [official MIT solutions](https://github.com/AI-Community-Contest/solutions). Các slug được lấy từ metadata công khai của trang chính thức, không suy đoán từ tên bài.

Tối đa hai saved versions cùng lúc. Khi một batch đang train, đọc task tiếp theo và chuẩn bị code. Không tạo job trùng để lấp quota, không dừng job của người dùng. Nếu thiếu terms/data/access thì ghi đúng blocker; code chuẩn bị không được tính là experiment hoàn tất. Các lượt mới có prefix `AICC_NEW_RESULT`, ledger riêng, vì Autocorrect có điều kiện inference CPU và định dạng CSV không header; không ép mọi task vào schema T4 cũ.

Năm submission chờ từ lượt trước đã được người dùng cho phép nộp và được Kaggle chấm Complete. [Kết quả](../continuation_2026_12_01/RESULTS.md). New-round terms: Autocorrect hiện ở hộp I Understand and Accept; đã gửi xác nhận gộp cho bảy cuộc thi Kaggle mới, chưa bấm khi chưa có câu trả lời tại bước tham gia.

Kiểm tra trước train đã hoàn tất: **9 canary pass** trên Kaggle CPU, runtime41.1s. [Bằng chứng](checks/evidence.json), [notebook execute](checks/executed.ipynb). Đây là kiểm tra kiến trúc, không tính là training trên bài mới.
