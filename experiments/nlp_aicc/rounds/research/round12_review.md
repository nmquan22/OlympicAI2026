# Round 12 · đề đã đọc, chưa chạy dữ liệu

Đọc trực tiếp Overview/Evaluation và baseline chính thức trên Kaggle ngày01/12/2026. Đây là phân tích đề, không phải kết quả thực nghiệm mới.

## Put the Sounds Back Together

[Đề](https://www.kaggle.com/competitions/put-the-sounds-back-together-aicc-round-12/), [baseline](https://www.kaggle.com/code/antoningorokva/baseline-put-the-sounds-back-aicc-round-12).

Input train.json3320pages, validation.json870pages, test.json2762pages; mỗi page có panel boxes, fragments với id/text/box và next trong tập có nhãn. Text tiếng Nhật. Predict next-fragment hoặc none; mỗi đích tối đa một cạnh vào, không được tạo vòng. CSV id,next; metric linkF1 = 2correct/(predicted+true), không đếm các none thành true-positive. Đề cho Qwen2.5-0.5B và CLIP ViT-B/16 nhưng ghi rõ reference không dùng chúng. Baseline nguồn .3838, reference nguồn .8864, chưa phải score tự chạy.

Baseline huấn luyện CatBoost **has_next** từ bbox/text của riêng fragment rồi nối nearest free candidate với greedy/cycle check. Điểm yếu: classifier chưa nhìn candidate; biết có next nhưng chưa biết đích nào hợp. Cải tiến có căn cứ: học trực tiếp directed-pair score từ relative boxes/overlap/panel membership/text-fragment features, rồi decode thành path cover.

Ba ứng viên cần chạy sau khi có data: (1) pair-logistic + greedy acyclic; (2) pair-CatBoost với cùng decoder; (3) giữ pair-CatBoost, thay bằng assignment có dummy none và cắt cycle rồi tối ưu lại. Threshold chỉ chọn trên validation870pages; giữ test inference-only. Bài học tách chất lượng edge scores và decoder, không gộp mọi tác động vào pretrained model.

Chưa đóng feature schema chi tiết hoặc tham số sampling trước khi kiểm tra các JSON thật. Không gán tăng điểm tưởng tượng cho decoder mới.

## Alakazam

[Đề](https://www.kaggle.com/competitions/alakazam-aicc-round-12), [baseline](https://www.kaggle.com/code/zenbcnothappening/baseline-alakazam-aicc-round-12).

1000folders, mỗi folder có ảnh A trước và B sau phép biến đổi; options.csv có sampleID,option1–4 (tên cột thực tế có khoảng trắng: option 1,…,option 4). Chọn1–4, CSV sampleID,answer. Chỉ CLIP ViT-B/16 được phép, không external data/hand-label; runtime10min. Không thấy training labels trong mô tả: không được bịa một validation accuracy. Baseline nguồn .3216; reference khoảng.89, hai số đều là nguồn.

Baseline chuẩn hóa hai image features rồi **cộng A+B**, chấm cosine với nguyên câu mô tả transformation. Tổng A+B bất biến khi đổi A/B, nên mất hướng biến đổi. Hướng phát triển: tách tự động source/destination từ option rồi chấm A-source + B-destination, trừ crossed match; thêm text-difference/image-difference score và prompt ensemble cố định. Phải đọc syntax option thật, kiểm tra parse coverage rồi mới triển khai; chưa đoán labels từ ảnh.

CLIP ở đây là ngoại lệ **do bài quy định model**, không có nghĩa được tải tùy ý một VLM khác. Khóa toàn bộ recipe trước khi nộp; do không có validation gold, không đổi tên consistency proxy thành accuracy và không tune theo private score. Chưa chạy/neural train ở bài này; bản chất có thể là zero-shot inference/optimization, cần ghi đúng loại experiment.
