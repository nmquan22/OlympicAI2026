# Autocorrect · 01/12/2026

**7 cấu hình hoàn tất, 7 submissions được chấm Complete (after deadline).** Model/bộ giải tốt nhất theo validation là R07 ensemble: CER validation0.053075, public0.0533; CPU inference43.03s, dưới250s. Không dùng private scores để chọn/tune.

| Run | Cấu hình | Val CER ↓ | Public CER ↓ | Private CER (chỉ lưu) | CPU inference |
|---|---|---:|---:|---:|---:|
| R01 | Character confusion channel |0.107013|0.1080|0.1076|5.71s|
| R02 | Noisy trigram + smoothed backoff |0.090666|0.0915|0.0912|38.98s|
| R03 | Scratch CharCNN48, dilation1/2/4/1 |0.067816|0.0683|0.0681|8.84s|
| R04 | CNN64, dilation1/2/4/8/4/1, LayerNorm/dropout, budget240s |0.056459|0.0567|0.0565|12.20s|
| R05 | Scratch BiGRU64 mỗi chiều, budget240s |0.068086|0.0681|0.0684|12.08s|
| R06 | CNN + BiGRU, budget240s |0.054082|0.0539|0.0540|20.08s|
| R07 | Equal probability ensemble R04/R05/R06 |**0.053075**|**0.0533**|0.0531|43.03s|

Val baseline không sửa CER0.107566. R01/R02 là statistical fit trên CPU; R03–R06 là4 model train từ đầu trên T4; R07 là ensemble/calibration, không gọi là model train thứ5. Train-fold-only vocabulary, không pretrained, không fit test. Holdout1586 rows, train8985 rows; group theo exact clean text để duplicate không sang validation. Inference full length, không cắt mất đuôi tài liệu.

## Bài học thực nghiệm

R03 vẫn cải thiện đến epoch16; nâng context/capacity và budget giúp R04. Đây là nhiều thay đổi cùng lúc, chưa phải ablation chứng minh riêng dilation hay LayerNorm tạo toàn bộ mức tăng. BiGRU riêng R05 kém hơn R04 và gần R03; model chuỗi không tự động thắng convolution trong budget này. Hybrid R06 lại cải thiện so với từng nhánh, phù hợp việc kết hợp tín hiệu local và context.

Trên1.005.294 ký tự validation, R03 sửa60.476 lỗi nhưng gây9.803 lỗi mới; R06 sửa72.244 lỗi và gây6.951 lỗi mới; ensemble R07 sửa70.024 lỗi nhưng chỉ gây3.838 lỗi mới. Ensemble sửa ít lỗi cũ hơn R06 nhưng giảm mạnh sửa sai ký tự vốn đúng, tổng CER tốt hơn. Các số này là aligned-character counts; CER chọn model vẫn dùng Levenshtein, không đổi thành Hamming.

R07 thử copy probability margin0/.1/.2/.3 **chỉ trên validation**: CER0.053075/0.055052/0.057530/0.060553. Margin cao làm hại recall; chọn0. Không gán thành công cho conservative threshold khi chính thí nghiệm cho thấy nó kém. Copy-logit bias2 đã có trong các model. Calibration/checkpoint selection dùng cùng holdout, chưa có second untouched validation split; leaderboard chỉ báo cáo sau khi recipe đóng băng.

## Tái lập và bằng chứng

Training V1: script376578400, source974090a78c9020f69ded6e61883e0a72b24c01b9, [executed](executed_v1.ipynb). Lần nộp R03 đầu bị “ID column id not found in submission”: đề gốc dùng no-header nhưng Kaggle mirror dùng **id,corrected có header**, id zero-based. V2 script376581869 chỉ chuyển schema từ predictions đã có, không train lại, [executed conversion](executed_conversion_v2.ipynb). Cả3 bản V2 được chấm.

Advanced V3 script376584638, sourcea33bab91ab1d631f606b5ca60d114eb740a73032, [executed](executed_v3.ipynb), [log](run_v3.log). R04–R06 đều qua shape/padding checks trước train; R07 load đúng state/vocab của3 model đó. [Scores](SCORES.csv), [reports](reports.json), [submission evidence](submission_evidence.json). Không commit dataset/checkpoint; artifacts có trên Kaggle notebook output.

[Notebook Kaggle](https://www.kaggle.com/code/shareaccc3a/aicc-nlp-autocorrect-scratch-channel-and-charcnn?scriptVersionId=376584638), [Submissions](https://www.kaggle.com/competitions/autocorrect-aicc-round-1-2/submissions).
