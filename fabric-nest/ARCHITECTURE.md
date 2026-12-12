# Kiến trúc mở rộng Vòng Chung kết — `fabric-nest`

Tài liệu này tóm tắt cấu trúc thư viện `fabric-nest` và chỉ rõ các điểm nối (extension points) để bổ sung nhanh ràng buộc mới khi đề thi **Vòng Chung kết IT Hackathon 2026** được công bố mà không cần viết lại lõi hình học hay bộ điều phối đa luồng.

## 1. Sơ đồ phân tầng

```text
src/
├── lib.rs                 # Thư viện gốc (tách biệt hoàn toàn khỏi CLI)
├── main.rs                # Giao diện CLI (<in> <out> | --dir, --time-limit, --threads, --verify-only, --seed)
├── model.rs               # Hợp đồng dữ liệu + Constraints (điểm mở rộng chính cho Chung kết)
├── io.rs                  # Đọc/ghi JSON (BufWriter, tọa độ cố định 10 chữ số thập phân)
├── geom/
│   ├── mod.rs             # Vec2, Aabb, RigidTransform, làm tròn 10 chữ số, lọc đỉnh thẳng hàng nội bộ
│   ├── distance.rs        # Khoảng cách Euclid f64 chính xác (đa giác, hình tròn, biên vải)
│   ├── decompose.rs       # Tam giác hóa Ear Clipping + độ sâu xuyên thấu SAT giữa 2 tam giác
│   ├── offset.rs          # Bao lồi, cận dưới Minkowski an toàn n_max_strict, đa giác bao ngoài <= 24 đỉnh
│   └── poles.rs           # Đường tròn nội tiếp cực đại (Medial-Axis Poles) dạng SoA thân thiện SIMD
├── spatial.rs             # UniformGrid cập nhật tăng dần O(1) + lưới mật độ tĩnh 50x50 mm cho Global Jump
├── verifier.rs            # Exact Vector Verifier độc lập (khớp Procrustes trung bình đỉnh, 0 lỗi)
└── solver/
    ├── mod.rs             # Chuẩn bị hình học, kiểm tra va chạm 4 cấp Fail-Fast, điều phối Tầng 1 -> Tầng 2
    ├── pair.rs            # Bộ góc xoay ứng viên (theo cạnh bao lồi + đường chéo) & cặp tự ăn khớp 180°
    ├── tiling.rs          # Tầng 1A: Periodic Interlocking Strip Tiling (khối k = 1..4 bộ)
    ├── constructive.rs    # Tầng 1B: Global Multi-Set Constructive (bitset [u64; 4] + exact vector slide)
    ├── loss.rs            # Hàm phạt trơn không phẳng gradient (Poles + SAT tam giác) + trọng số GLS thưa
    └── sparrow.rs         # Tầng 2: Global Jump + Multi-Scale Coord Descent + Strip-Shrink + Portfolio không khóa
```

## 2. Bảng điểm nối nhanh cho các kịch bản Vòng Chung kết

| Ràng buộc mới có thể xuất hiện ở Chung kết | Nơi đã chừa sẵn móc nối | Cách cập nhật trong 10–20 phút |
|---|---|---|
| **Vùng lỗi / khuyết tật trên tấm vải** (lỗ thủng, vết bẩn dạng đa giác hoặc hình chữ nhật) | `Constraints::defect_zones: Vec<Vec<Vec2>>` trong `src/model.rs` | Đã nối sẵn kiểm tra trong `verifier.rs`, `solver::instance_inside_sheet` (Tầng 1) và `loss::sheet_boundary_loss` (Tầng 2). Chỉ cần đọc mảng vùng lỗi từ JSON vào `problem.constraints.defect_zones` trong `src/io.rs`. |
| **Giới hạn góc xoay / canh sợi dọc vải (grainline)** (ví dụ chỉ cho xoay `0°`, `180°` hoặc `±5°`) | `RotationPolicy` trong `src/model.rs` | Đặt `RotationPolicy::AllowedAnglesRad(vec![0.0, PI])` cho toàn bộ hoặc thêm trường `rotation` riêng trên `PieceSpec`. `PreparedProblem::new` và `sparrow::coordinate_descent_piece` tự động khóa xoay liên tục khi `RotationPolicy` là danh sách góc rời rạc. |
| **Cho phép lật mặt mảnh rập (mirror/flip)** | `Constraints::allow_flip: bool` trong `src/model.rs` | Nhân đôi biến thể gương `(-x, y)` (đảo thứ tự đỉnh để giữ ngược chiều kim đồng hồ) thành mẫu phụ trong `PreparedPiece`, và mở kiểm tra phép phản xạ trong `verifier::fit_rigid_polygon` khi `allow_flip == true`. |
| **Thay đổi khe dao cắt `g` theo từng file hoặc từng loại mảnh** | `Constraints::gap: f64` trong `src/model.rs` | Đọc `g` từ JSON trong `io.rs`; truyền `problem.constraints.gap + 0.0005` thay cho hằng `STAGE2_SAFE_GAP`. `offset::strict_upper_bound_n` và `verifier::verify_solution` đã đọc trực tiếp `problem.constraints.gap`. |
| **Nhiều loại bộ sản phẩm khác nhau (S, M, L) hoặc trọng số lợi nhuận khác nhau trên cùng tấm vải** | `Placement { set_id, piece_id, .. }` và `Problem::pieces` | Thêm `bundle_type` hoặc danh sách `sets` vào `Problem`; đổi hàm mục tiêu từ đếm `n` đồng nhất sang tối đa hóa tổng giá trị bộ trong `constructive.rs` và `sparrow.rs`. |
| **Tối thiểu hóa chiều dài vải sử dụng `L_used` cho số bộ `n` cố định** (bài toán Strip Packing chuẩn) | `LayoutState::active_length` và nhánh `Strip-Shrink` trong `src/solver/sparrow.rs` | Đã có sẵn cơ chế thu hẹp liên tục `active_length` khi `total_raw_loss == 0.0`! Chỉ cần bỏ điều kiện dừng ở `L = 6000` và tiếp tục nén `active_length` nhỏ nhất có thể đến khi hết `time_limit`. |

## 3. Quy tắc an toàn bắt buộc khi sửa đổi ở Vòng Chung kết

1. **Không bao giờ bỏ cổng `verify_solution` ở cuối `solve_problem`:** Mọi nghiệm từ Tầng 1 hoặc Tầng 2 đều phải được làm tròn 10 chữ số thập phân (`Placement::from_transform_rounded`) từ mảng đỉnh gốc (giữ nguyên cả đỉnh thẳng hàng) và vượt qua `verify_solution` trước khi ghi đè `best_sol`.
2. **Biên dịch trực tiếp trên máy thi chủ đạo i7-13650HX:** Do `.cargo/config.toml` bật `-C target-cpu=native`, luôn chạy `cargo build --release --offline` trực tiếp trên máy i7 trước khi chạy tập test chấm điểm.
3. **Chạy hoàn toàn ngoại tuyến:** Không thêm bất kỳ dependency mạng nào vào `Cargo.toml` và không dựa vào tên file test để phân nhánh thuật toán.
