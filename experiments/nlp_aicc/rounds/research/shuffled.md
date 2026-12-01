# Shuffled: khôi phục cấu trúc positional embeddings

Task cấp CLIP đã tráo positional vectors, cùng một số anchors. Chỉ dùng model bị tráo được cấp, không tải original CLIP để đối chiếu. Official MIT reference của cowile: [source](https://github.com/AI-Community-Contest/solutions/blob/main/round-9/shuffled.ipynb).

Vision có196 patch positions trên lưới14×14, loại CLS. Text có77 positions theo chuỗi. Reference lấy q/k projections của visionencoderlayer7, mutual-kNN graph, normalized-Laplacian spectral coordinates; xen kẽ row/column templates và Hungarian để giữ một patch cho mỗi ô. Sau đó sắp hàng/cột thành đường bằng nearest-neighbour +2-opt, dùng anchors chọn một trong8 đối xứng. Text dùng shortest-path heuristic và anchors chọn chiều.

Code chuẩn bị R01 raw position features, R02 q/k layer7+k9, R03 q/k layer7+k13. Đây là3 cấu hình tối ưu cấu trúc, **không phải3 neural training runs**. Giữ anchors một phần để xem orientation holdout; fit final orientation bằng toàn bộ anchors sau khi recipe cố định. Anchor-holdout chỉ là proxy, không gọi là unseen-test accuracy. Kiểm tra output mỗi loại là permutation đầy đủ và không lặp row_id; sửa isolated graph vertices nếu degree0. Chưa chạy dữ liệu vì bước điều khoản chưa hoàn tất.
