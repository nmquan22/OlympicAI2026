# Polarity: quan hệ giữa hai từ

Đã đọc5 primary papers (landing page và PDF), ngày01/12/2026. Đây là research và recipe ứng viên; chưa chạy dữ liệu do chưa hoàn tất bước điều khoản.

| Paper | Phần có ích | Phần không chuyển nguyên xi |
|---|---|---|
| [AntSynNET, EACL2017](https://aclanthology.org/E17-1008/) | Pattern giữa cặp từ chứa tín hiệu phân biệt quan hệ | Paper cần corpus và syntactic paths; input chỉ cặp từ không tự có các context này |
| [ICE-NET, EACL2024](https://aclanthology.org/2024.findings-eacl.99/) | Symmetry và cấu trúc quan hệ giữa nhiều cặp | Paper dùng pretrained embeddings và graph; bản scratch chỉ khai thác train graph, không nối validation labels vào graph |
| [MoE-ASD, ACL2021](https://aclanthology.org/2021.acl-short.71/) | Nhiều phép chiếu chuyên theo loại đối lập có thể tốt hơn một phép đo similarity | Paper dùng pretrained word vectors; không suy ra MoE sẽ tự học nghĩa từ ít cặp scratch |
| [Discourse markers, NAACL2019](https://aclanthology.org/N19-1390/) | Contrast markers bổ sung thông tin ngoài distributional similarity | Có context/corpus và cross-lingual embeddings; bài hiện tại chưa cung cấp nên không tải dữ liệu ngoài |
| [Lexical contrast, ACL2016](https://aclanthology.org/P16-2074/) | Mục tiêu học quan hệ có ích hơn chỉ cosine similarity | Skip-gram và lexical resources của paper không có sẵn trong điều kiện scratch |

Điểm khó dự kiến: synonyms và antonyms cùng gần nhau trong không gian ngữ nghĩa; dạng chữ chỉ giúp một phần, nhất là phủ định bằng tiền tố. Split ngẫu nhiên từng dòng có thể giữ cùng unordered pair ở cả train/validation, nên group theo cặp không thứ tự. Báo thêm số validation pairs có từ chưa thấy; pair-disjoint chưa phải word-disjoint.

Ba cấu hình code sẵn: R01 charTFIDF2–5 + logistic với features sum/abs/product; R02 train-fold BPE mean embedding + symmetric MLP; R03 train-fold BPE + shared BiGRU + symmetric MLP. Symmetry được kiểm tra trước train. Không dùng pretrained BERT-large từ reference chỉ vì model đó tồn tại.

Sau khi có failure mode mới chọn R04–R07: (a) graph features từ train labels, tính đúng theo từng fold; (b) word-disjoint stress split tách kiểm tra khả năng tổng quát; (c) nhiều relation projections/gating nhỏ nếu single projection yếu; (d) ensemble chỉ khi có độ khác biệt lỗi. Không áp dụng quy tắc antonym-of-antonym như chân lý tuyệt đối vì tính đa nghĩa và quan hệ đối lập không bắc cầu đơn giản.
