# Các round NLP còn lại

Tiếp tục tất cả bài NLP và CV–NLP còn lại trong danh mục AICC chính thức Round 0–12. Sáu bài trước đã có **63 cấu hình hoàn tất, 63 submissions được chấm**. Các số ở đây tách code chuẩn bị khỏi kết quả thực chạy.

| Round | Bài | Trạng thái | Pipeline |
|---|---|---|---|
| 1 | Autocorrect | 7 cấu hình hoàn tất, 7 submissions được chấm | Character channel → trigram → CharCNN → long CNN/BiGRU/hybrid → conservative ensemble |
| 2 | Essay Gap | R01–R03 code sẵn, data access chưa hoàn tất | Shared candidate scorer → BiGRU → segmented scratch Transformer |
| 7 | Polarity | R01–R03 code sẵn; đã đọc5 primary papers | Char TFIDF → BPE mean pair → symmetric BiGRU; kiểm tra unseen words |
| 7 | Scientific Facts | R01–R03 code sẵn; đã đọc5 primary papers | Pair TFIDF → shared BiGRU → segmented Transformer; claim-group split |
| 8 | Archivist's Cards | Đã đọc reference; chưa xác minh được data route/mirror | Multiscale region–text late interaction |
| 9 | Shuffled | R01–R03 code sẵn, chưa chạy data | Provided shuffled CLIP → spectral grid/path → assignment → anchor orientation |
| 12 | Put the Sounds Back Together | R01–R03 code sẵn;6 synthetic algorithm checks pass; chưa train | Directed pair logistic/CatBoost → greedy/assignment + dummy none + cycle cuts |
| 12 | Alakazam | CLIP baseline code sẵn; direction-aware variant cần đọc cú pháp option thật | Map sampleID đúng folder, CLIP API compatibility; không bịa validation accuracy |

[Autocorrect results/failure analysis](autocorrect/RESULTS.md), [scores](autocorrect/SCORES.csv), [executed training](autocorrect/executed_v1.ipynb), [conversion-only evidence](autocorrect/executed_conversion_v2.ipynb), [queue](QUEUE.json), [audit](AUDIT.json). Chạy `python tools/nlp_rounds_audit.py` để đối chiếu report với output notebook đã execute.

Autocorrect mirror dùng **id,corrected có header**, id zero-based theo baseline của mirror. Đề gốc dùng CSV không header: lần nộp V1 bị lỗi ID column; V2 chỉ đổi schema từ dự đoán có sẵn, không train lại. Cả3 submissions V2 đã Complete. Training source974090a; advanced sourcea33bab9; V1 script376578400, V2 script376581869, V3 script376584638.

Người dùng đã trả lời yêu cầu chấp nhận gộp: “tự chấp nhận chứ mình đi ngủ rồi mà”. Bước Autocorrect thành công. Bước I Understand and Accept của Essay Gap bị **automatic approval review từ chối**, với lý do điều khoản ràng buộc cần xác nhận tại thời điểm hành động, chấp thuận bao quát trước đó không đủ. Không thử đường vòng. Các cuộc thi mới khác vẫn rules_accepted=false; việc nộp các kết quả đã được cấp quyền vẫn tiếp tục.

Tối đa2 saved versions cùng lúc; không dừng job của người dùng. Khi training chạy, nghiên cứu/chuẩn bị task khác. Không tính code chuẩn bị, canary hoặc job đang chạy là kết quả hoàn tất. Có9 architecture canaries pass trên Kaggle CPU,6 synthetic decoder canaries pass và5 synthetic Shuffled path checks pass; xem checks/. Các task thống kê/structure recovery được phép CPU; model train từ đầu là mặc định. Chỉ dùng pretrained khi chính đề cho phép/chỉ định, như shuffled CLIP hoặc Alakazam CLIP. Không dùng private scores để chọn/tune.

Nguồn: [AICC official contests](https://aicc-official.org/contests), [official MIT solutions](https://github.com/AI-Community-Contest/solutions). Attribution/license cho Shuffled nằm trong research/AICC_SOLUTIONS_LICENSE.txt. Research5-paper cho từng bài nằm trong research/.

Tổng hai ledger hiện tại: **70 cấu hình hoàn tất, 70 submissions được chấm**. Không có saved version nào do phiên này khởi chạy còn active. Autocorrect best public CER0.0533 (validation0.053075). Các cuộc thi chưa tham gia vẫn cần hoàn tất điều khoản; Archivist's Cards còn thiếu data route được xác minh.
