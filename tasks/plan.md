# Kế hoạch triển khai: Rust Fabric Cutting Layout Solver (`fabric-nest`)

Tài liệu gốc: [02 - Đề thi IT Hackathon 2026.docx](file:///e:/Hackathon/02%20-%20%C4%90%E1%BB%81%20thi%20IT%20Hackathon%202026.docx), [README.md](file:///e:/Hackathon/README.md)

## Tổng quan

Xây dựng bộ giải bài toán lập sơ đồ cắt vải 2D (`L = 6000 mm`, `W = 1500 mm`, khe dao cắt `g = 1 mm`, xoay tự do liên tục không lật, hỗ trợ đa giác lõm 3–256 đỉnh và hình tròn) bằng **Rust**. Mục tiêu ưu tiên số 1 là tối đa hóa số bộ hoàn chỉnh $n$ (giảm tối đa tổng diện tích vải thừa $WA$), ưu tiên số 2 là giảm thời gian chạy (luôn an toàn dưới 120 giây/test), đảm bảo 100% hợp lệ qua Exact Vector Verifier độc lập và sẵn sàng kế thừa phát triển thêm ở Vòng Chung kết.

Danh sách đầu việc chi tiết kèm tiêu chí nghiệm thu nằm tại [tasks/todo.md](file:///e:/Hackathon/tasks/todo.md).

## Quyết định kiến trúc

1. **Ngôn ngữ và biên dịch:** Dùng Rust (`--release`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `-C target-cpu=native`). File thực thi chạy hoàn toàn offline trên một máy đơn khi thi (không gọi mạng, không nhận diện test).
2. **Phần cứng chạy thi:** Chốt dùng **Máy i7 (i7-13650HX, 20 luồng 6P+8E, AVX2, DDR5 4800)** làm máy thi chủ đạo. Cả 4 máy (60 luồng) dùng để chạy benchmark phân tán và tinh chỉnh siêu tham số trên 1000 file `train/` trong giai đoạn phát triển.
3. **Cận trên toán học chặt tuyệt đối & cắt nhanh $n = 0$:** Trước khi tìm kiếm, kiểm tra khả thi từng mảnh đơn lẻ (MBR / đường kính / hình tròn $2R \le \min(L, W)$) để trả ngay `{"placements": []}` trong $< 1\text{ ms}$ nếu không mảnh nào vừa vải. Với đa giác lõm (chiếm 71,9% dữ liệu `train/`, cạnh ngắn tới `0.056 mm`), không dùng công thức Steiner vì biên mở rộng tại góc lõm tự giao nhau gây ước lượng quá diện tích; thay vào đó dùng cận dưới diện tích Minkowski an toàn tuyệt đối với $r = (1 - \varepsilon)/2 = 0.4999995\text{ mm}$:
   $$A_p^{(+r)} = A(P) + r \sum_{e \in \partial P \cap \partial\text{Conv}(P)} |e| + \pi r^2 \quad (\text{hình tròn: } \pi(R + r)^2)$$
   $$n_{\max}^{\text{strict}} = \left\lfloor \frac{(L + 1)(W + 1)}{\sum_{p \in \text{set}} A_p^{(+r)}} \right\rfloor$$
   Đảm bảo dừng sớm tức thì khi đạt $n_{\max}^{\text{strict}}$ mà tuyệt đối không cắt nhầm nghiệm hợp lệ.
4. **Lõi va chạm 4 cấp (Fail-Fast Surrogate kiểu `jagua-rs`):** `UniformGrid` cập nhật tăng dần $O(k)$ theo lân cận + lưới mật độ phân cấp tĩnh 2–3 tầng (thay Quadtree động để tránh chi phí tái cân bằng khi lấy mẫu vùng trống Global Jump) -> Hệ đường tròn nội tiếp cực đại (Medial-Axis Poles, tối ưu SIMD SoA) -> Đa giác bao ngoài rút gọn $\le 24$ đỉnh (kích hoạt cho đa giác $> 28$ đỉnh; trung vị `train/` là 36 đỉnh, tối đa 96 đỉnh) -> Hình học vector chính xác `f64` (khe an toàn $g_{\text{safe}} = 1.0005\text{ mm}$, kèm độ xuyên thấu SAT/đỉnh lọt trong khi `dist == 0` để tránh vùng gradient bằng phẳng ở mũi/góc nhọn ngoài Poles).
5. Solver lai 2 tầng đa luồng không khóa (16–20 worker tối ưu cho CPU hybrid 6P+8E):
   - Tầng 1 (0,5–4 giây): Khám phá cặp lồng ghép (`pair.rs`), chạy song song qua `rayon::join` giữa Stage 1A Periodic Interlocking Strip Tiling (khối $k \in \{1..6\}$ bộ) và Stage 1C Lattice Band Nesting (`lattice.rs`, gom cùng loại mảnh thành dải mạng tinh thể kép xoay `180°` với mặt nạ vị trí và nhét mảnh nhỏ/mảnh `quantity = 1` vào kệ đỉnh), sau đó chạy Stage 1B Global Multi-Set Constructive Packing (bitset `[u64; 4]` + trượt chốt vector chính xác). Mọi ứng viên được xếp hạng theo `(n, -used_max_x)`.
   - Tầng 2 (tối đa mốc mềm 105 giây): Strip-Shrink Compaction + Overlap Minimization kiểu Sparrow (Guided Local Search trọng số động $w_{ij}$ + Global Jump theo lưới mật độ + Continuous Multi-Scale Coordinate Descent 2 pha và Simplex trên $(x, y, \theta)$ với cập nhật `total_loss` tăng dần $O(k)$). Các worker chạy bất đồng bộ không khóa (`AtomicBool` và `AtomicU64`), phân bổ giữa `SmartInSheet`, `StripShrink`, `LatticeSeed` (khởi tạo dải mạng tinh thể mở rộng `0.0` chồng lấn trên `[0, 1.20 * L]` để Sparrow nén về `6000 mm`), `PeriodicBlock`, `FromScratch` và `Compress`.
6. **Chống thua tie-break tốc độ mà không hy sinh $n$:** Dừng tức thì chỉ khi chạm cận trên toán học $n_{\max}^{\text{strict}}$. Dừng sớm thích ứng (Adaptive Stagnation Stopping) theo `global_min_loss` đặt theo nguyên tắc **bảo thủ — tuyệt đối không đánh đổi $+1$ bộ lấy tốc độ**: chỉ cắt sớm khi `global_min_loss` lớn vượt ngưỡng tỷ lệ diện tích bộ và đứng yên qua nhiều lượt Ruin-and-Recreate toàn portfolio; chốt ngưỡng bằng đo đạc thực nghiệm trên 1.000 file `train/` ở Task 13.
7. **Khả năng mở rộng Vòng Chung kết:** Tách riêng `Constraints` (khe cắt, vùng khuyết tật vải, góc xoay cho phép, quyền lật), `Shape`, `verifier` và `solver` thành thư viện `lib.rs` để bổ sung ràng buộc mới ở Vòng Chung kết mà không phải viết lại lõi.

## Cấu trúc thư mục dự kiến

```text
e:\Hackathon\
├── train\                         # 1000 test rập quần gốc (chỉ đọc)
├── stress_tests\                  # ~50 test ẩn tổng hợp (hình tròn, 256 đỉnh, lõm sâu, n=0/1/60+)
├── tasks\
│   ├── plan.md                    # Tài liệu kiến trúc và kế hoạch tổng thể
│   └── todo.md                    # Checklist 24 task và 8 checkpoint (V1 -> V5)
├── tools\                         # Công cụ Python (chỉ dùng lúc phát triển)
│   ├── gen_stress_tests.py        # Sinh bộ stress_tests/
│   ├── render_svg.py              # Vẽ SVG trực quan hóa (tự đảo trục y)
│   └── benchmark.py               # Chạy hàng loạt, chia shard 4 máy, tổng hợp WA & thời gian
└── fabric-nest\                   # Dự án Rust chính
    ├── Cargo.toml
    ├── .cargo\config.toml
    ├── ARCHITECTURE.md            # Hướng dẫn điểm mở rộng cho Vòng Chung kết
    └── src\
        ├── lib.rs                 # Export module phục vụ test và mở rộng Chung kết
        ├── main.rs                # CLI offline (<in> <out> | --dir <in_dir> <out_dir>, --time-limit 105, --threads, --verify-only, --seed)
        ├── model.rs               # Problem, PieceSpec, Shape, Placement, Solution, Constraints
        ├── io.rs                  # Đọc/ghi JSON chuẩn bằng BufWriter (10 chữ số thập phân, giữ đúng thứ tự đỉnh)
        ├── geom\
        │   ├── mod.rs             # Vec2, Aabb, RigidTransform, Shoelace area
        │   ├── distance.rs        # Khoảng cách f64 chính xác (đa giác, hình tròn, cả 2 chiều lồng nhau)
        │   ├── decompose.rs       # Tam giác hóa Ear Clipping (3–256 đỉnh lõm & thẳng hàng)
        │   ├── offset.rs          # Cận dưới Minkowski +0.4999995mm (qua Conv) và đa giác bao ngoài rút gọn
        │   └── poles.rs           # Đường tròn nội tiếp cực đại (Polylabel) thân thiện SIMD
        ├── spatial.rs             # UniformGrid (cập nhật tăng dần O(k)) & lưới mật độ phân cấp tĩnh
        ├── verifier.rs            # Exact Vector Verifier độc lập (Procrustes trung bình đỉnh, 0 lỗi tuyệt đối)
        └── solver\
            ├── mod.rs             # Kiểm tra khả thi n=0, điều phối lock-free AtomicBool/AtomicU64, Early Stopping bảo thủ
            ├── pair.rs            # Khám phá cặp mảnh ăn khớp (Interlocking Pairs)
            ├── tiling.rs          # Tầng 1A: Periodic Interlocking Strip Tiling (khối k=1..6 bộ)
            ├── constructive.rs    # Tầng 1B: Global Multi-Set Constructive (bitset + exact slide)
            ├── lattice.rs         # Tầng 1C: Lattice Band Nesting (mạng tinh thể kép 180° theo loại mảnh)
            ├── loss.rs            # Hàm độ chồng lấn trơn (Poles + SAT/đỉnh ngoài Poles) + GLS w_ij tăng dần O(k)
            └── sparrow.rs         # Tầng 2: Strip-Shrink + LatticeSeed + Periodic Block + Compress + Portfolio không khóa
```

## Đồ thị phụ thuộc

```mermaid
flowchart TD
    T1["Task 1: Rust toolchain & khung Cargo"] --> T2["Task 2: model.rs & io.rs"]
    T2 --> T3["Task 3: geom/mod.rs & distance.rs"]
    T3 --> T4["Task 4: Exact Vector Verifier"]
    T2 --> T5["Task 5: stress_tests & tools Python"]
    T4 --> T5
    T3 --> T6["Task 6: decompose.rs & offset.rs"]
    T6 --> T7["Task 7: poles.rs & spatial.rs"]
    T7 --> T8["Task 8: pair.rs & tiling.rs"]
    T7 --> T9["Task 9: constructive.rs (Global Multi-set)"]
    T8 --> T9
    T7 --> T10["Task 10: loss.rs (Smooth Loss & GLS)"]
    T10 --> T11["Task 11: sparrow.rs (Jump & Coord Descent)"]
    T9 --> T12["Task 12: Strip-Shrink & 16-20T Portfolio"]
    T11 --> T12
    T5 --> T13["Task 13: Benchmark 4 máy & Tuning"]
    T12 --> T13
    T13 --> T14["Task 14: Đối chiếu web checker & Hardening"]
    T12 --> T15["Task 15: Chunked Edge-AABB & Lazy SAT"]
    T15 --> T16["Task 16: Tầng 1 Fine Bitset & Flush-Y"]
    T15 --> T17["Task 17: Fix Global Jump AABB & Sparse Sampling"]
    T16 --> T18["Task 18: Left-Gravity & Smart Set Insertion"]
    T17 --> T18
    T18 --> T19["Task 19: 2-Phase Coord Descent & Anti-Stall"]
    T19 --> T20["Task 20: Benchmark đối chứng A/B 17 file"]
    T20 --> T21["Task 21: Lõi LatticeCell kép 180° & chứng minh Cramer"]
    T21 --> T22["Task 22: Đổ dải mặt nạ vị trí & nhét mảnh kệ đỉnh"]
    T22 --> T23["Task 23: Nối Stage 1C song song & Stage 2 LatticeSeed"]
    T23 --> T24["Task 24: Nghiệm thu V5 (80,10% ab_in, 1645 stress)"]
    T24 --> T25["Task 25: V6 Kaggle 1000-test & Visual Audit"]
    T25 --> T26["Task 26: V7 Lattice + Dual-Lane + Cloud CI 20-Shard"]
    T26 --> T27["Task 27: V7 1000-test Benchmark (80,10%) & Waste Audit"]
    T27 --> T28["Task 28: V8 Co-Tiling, Low-n Block & Tail-Box"]
    T28 --> T14
```

## Tóm tắt các giai đoạn

- **Giai đoạn 1 (Task 1–5) — Nền móng & Bộ kiểm chuẩn:** Cài Rust, dựng JSON I/O, hình học khoảng cách chính xác, Exact Vector Verifier độc lập, 50+ `stress_tests/` và công cụ vẽ SVG/benchmark.
- **Giai đoạn 2 (Task 6–7) — Tăng tốc hình học:** Tam giác hóa đa giác lõm, cận trên Minkowski an toàn cho đa giác lõm $n_{\max}^{\text{strict}}$, đa giác bao ngoài rút gọn, Medial-Axis Poles, `UniformGrid` cập nhật tăng dần $O(k)$ và lưới mật độ phân cấp tĩnh.
- **Giai đoạn 3 (Task 8–9) — Tầng 1 Khởi tạo song song:** Cắt nhanh $n=0$, cặp lồng ghép, Periodic Interlocking Strip Tiling (khối $k \in \{1..4\}$ bộ), Global Multi-Set Constructive (bitset + dịch chốt vector chính xác). Kết thúc giai đoạn này đã có solver hoàn chỉnh, hợp lệ 100%.
- **Giai đoạn 4 (Task 10–12) — Tầng 2 Tối ưu cực đại $n$ (Sparrow-style):** Hàm độ chồng lấn trơn không vùng phẳng (Poles + SAT/đỉnh ngoài Poles) với cập nhật tăng dần $O(k)$ + trọng số GLS, Global Jump + Continuous Coordinate Descent trên $(x, y, \theta)$, Strip-Shrink Compaction + Periodic Block Sparrow cho test $> 400$ mảnh, Portfolio bất đồng bộ không khóa 16–20 luồng và dừng sớm bảo thủ.
- **Giai đoạn 5 (Task 13–14) — Benchmark 4 máy & Nghiệm thu:** Chạy toàn bộ 1000 file `train/` + 50 `stress_tests/` trên 4 máy, tinh chỉnh `--threads` tối ưu cho máy thi chủ đạo i7-13650HX, đối chiếu trực tiếp với checker trên trang demo và kiểm tra chạy ở chế độ tắt mạng hoàn toàn.
- **Giai đoạn 6 (Task 15–20) — Nâng cấp V2 tăng mật độ xếp (từ mốc ~61% lên 72%–80%+):** Khắc phục 5 nút cổ chai phát hiện từ thực nghiệm 17 file `out_shard1` trên Ryzen 5 (`total_n = 207/329`, `avg_util = 60.99%`):
  1. Chia chuỗi biên đa giác 50–96 đỉnh thành 8 khúc `[Aabb; 8]` và bỏ biến đổi `world_tris` trước khi thực sự giao nhau (`d == 0`), tăng tốc đo khoảng cách chính xác và đánh giá bước đi 5–15 lần.
  2. Quét mịn toàn bộ 250 hàng bitset ở Tầng 1 kết hợp tọa độ `y` tiếp xúc sát mép dọc (`Flush-Y`) và đặt cặp tự ăn khớp `180°` (khắc phục hiện tượng `set_000056` chỉ đạt `s1 = 2` và `set_000036` chỉ đạt `51.91%`).
  3. Sửa lỗi kẹp biên `.min(20.0)` trong `try_global_jump` theo đúng AABB đã xoay để mảnh lớn nhảy vào vùng đuôi vải trống 400–800 mm với `boundary_loss == 0`, đồng thời lấy mẫu ngẫu nhiên đều trên toàn bộ các ô thưa.
  4. Bổ sung pha dồn trái hợp lệ (`Left-Gravity Compaction`) cho bố cục `n - 1` và chèn bộ mới theo vị trí ít chồng lấn nhất (`Least-Loss Smart Insertion`) thay vì thả ngẫu nhiên.
  5. Chuyển `coordinate_descent_piece` sang tìm kiếm 2 pha Thô–Tinh (chỉ xoay/trượt mịn `0.04 mm, 0.018°` khi `loss` nhỏ) và khóa dừng sớm khi `utilization < 0.78`, thay bằng tái khởi động cấu hình mới cho worker bị kẹt.
- Giai đoạn 7 (Task 21–24), nâng cấp đột phá V5 Lattice Band Nesting (đưa hiệu suất trung bình `ab_in/` từ `71,03%` lên `80,10%`):
  1. Đổi đơn vị sắp xếp từ từng bộ rời rạc sang gom toàn bộ bản sao của cùng một loại mảnh vào dải mạng tinh thể kép xoay `180°` (tuân thủ chặt quy tắc không lật của đề thi), sau đó gán `set_id` hợp lệ theo số lượng `quantity`.
  2. Xây dựng bộ tìm ô cơ sở `LatticeCell` gồm cả cụm gạch biên phẳng lẫn cụm lồng thung lũng `[p0 - ux0, p0, p0 + ux0]`, chứng minh không va chạm bằng cửa sổ Cramer (`gap >= 1,001 mm`).
  3. Đổ dải theo mặt nạ vị trí tự lấp khe trên kệ đỉnh của dải trước, tách trượt dồn trái giữa phần kệ đỉnh và thân dải chính, nhét mảnh nhỏ và mảnh `quantity = 1` bằng con trỏ `x` đơn điệu.
  4. Chạy Stage 1C song song với Stage 1A qua `rayon::join` (nội suy dây cung tìm `n`), bổ sung `WorkerKind::LatticeSeed` cho Tầng 2 và nghiệm thu đạt `165` bộ (`80,10%`) trên `ab_in/` và `1.645` bộ (`52/52` hợp lệ) trên `stress_tests/`.
- Giai đoạn 8 (Task 25–27), V6/V7 và hạ tầng Cloud CI 20 shard (đưa toàn tập 1.000 test `train/` từ `77,19%` lên `80,10%`, `+711` bộ):
  1. Chạy benchmark toàn tập 1.000 test bản V6 trên Kaggle (105 giây/test, đạt `17.927` bộ, `77,19%`) và soi trực quan nguyên nhân mất mật độ.
  2. Triển khai V7: tách `Stage 1C` không tranh chấp trước `Stage 1A`, ưu tiên ô không trượt ngang, khóa góc bậc hàng, giữ ô trực giao 90° trong top-8, tách 2 làn ngang theo mật độ diện tích đặc 2D, trượt khít theo hàng, xoay 90° đuôi băng với 20 biến thể và chạy `Compress` chia thời gian trên runner 4–5 vCPU.
  3. Thiết lập GitHub Actions CI + ma trận 20 shard song song ([ci_and_benchmark.yml](file:///e:/Hackathon/.github/workflows/ci_and_benchmark.yml)) chạy trọn 1.000 test ở mốc 105 giây trong ~1 giờ 11 phút (0% CPU máy cá nhân): đạt `1.000/1.000` hợp lệ, `18.638` bộ (`+711` bộ so với V6), trung bình `80,10%`, đỉnh `89,47%`, giảm `262,53 m²` vải thừa.
  4. Phân rã 19,90% vải thừa còn lại của V7 trên toàn bộ 1.000 test và 22 ảnh layout để chốt 5 đầu việc trọng tâm cho V8.
- Giai đoạn 9 (Task 28, kế hoạch V8 hướng mốc 83% đến 85,5% trung bình trên 1.000 test):
  1. Chèn mảnh nhỏ đồng bộ vào eo lõm hình bầu dục ngay bên trong ô mạng cơ sở (co-tiling đa loại, đánh thẳng vào phần 11,52% khe khí giữa hàng).
  2. Chế độ đóng siêu khối hỗn hợp cho nhóm `n <= 9, >= 12` loại (`97` test đang ở `75,54%`, chiếm trọn 8 test dưới 70%).
  3. Bộ xếp 1 bộ hỗn hợp vào khung chữ nhật đuôi phải trống cho 44 test dư `>= 1,0x` bộ (`217` test dư `>= 0,7x` bộ).
  4. Ràng buộc khớp độ dốc giữa hai băng kề nhau kết hợp hành lang nóc liên tục xuyên nhiều băng cho mảnh dải hẹp.
  5. Giữ song song một nhánh ứng viên thuần trực giao (`0°/90°`, không nghiêng) để loại bỏ hoàn toàn 19 ca thụt lùi so với V6.

## Rủi ro và phương án phòng ngừa

| Rủi ro | Mức độ | Phương án xử lý |
|---|---|---|
| Lệch tiêu chuẩn kiểm tra giữa `verifier.rs` nội bộ và checker trên web demo (đề thi có chi tiết khác giữa đoạn 15 và 79/93 về bộ vi phạm) | Cao | Giữ chuẩn nghiêm ngặt 0 lỗi tuyệt đối trong `verifier.rs` (Procrustes theo trung bình đỉnh gốc) và đối chiếu sớm từ Checkpoint 1 bằng ít nhất 5–10 test (hình tròn, đa giác lõm, sát khe $1\text{ mm}$) lên `https://it-hackathon-2026.vercel.app/`. |
| Sai số dấu phẩy động làm khe thực tế tụt xuống $0.999998\text{ mm}$ | Cao | Đặt khe an toàn khi tìm kiếm là $1.0005\text{ mm}$ (Tầng 1 dùng $1.001\text{ mm}$), xuất tọa độ 10 chữ số thập phân và chạy `verifier.rs` trên tọa độ đã làm tròn trước khi lưu `best_valid`. |
| Cận trên Minkowski ước lượng quá trên đa giác lõm cắt nhầm $+1$ bộ, hoặc đa giác 256 đỉnh thẳng hàng làm lỗi Ear Clipping | Cao | Tính $A_p^{(+r)}$ bằng cận dưới an toàn tuyệt đối qua các cạnh nằm trên $\text{Conv}(P)$ với $r = 0.4999995\text{ mm}$. Lọc đỉnh thẳng hàng trên bản sao nội bộ dùng cho tam giác hóa (giữ đỉnh gốc cho JSON/Procrustes), kiểm tra khớp diện tích Shoelace và fallback về ray-casting chính xác. |
| Tầng 2 chạy chậm hoặc phẳng gradient khi $n$ rất lớn (500–1.500+ mảnh, mũi nhọn chồng ngoài Poles) | Trung bình | Cập nhật tăng dần $O(k)$ cho `UniformGrid` và `total_loss` không cấp phát heap, bổ sung độ sâu xuyên thấu SAT/đỉnh ngoài Poles khi `dist == 0`, thêm nhánh Periodic Block Sparrow cho test $> 400$ mảnh và chạy worker không khóa tối ưu cho CPU hybrid 6P+8E. |
| Khác biệt ABI/linker khi cài Rust giữa 4 máy Windows | Trung bình | Đã kiểm tra: máy không có VS C++ Build Tools (`link.exe`), có sẵn MSYS2 (`gcc 15.2.0` tại `C:\msys64\ucrt64\bin`). Thống nhất dùng `stable-x86_64-pc-windows-gnu` trên cả 4 máy và test biên dịch ngay ở Task 1. |
| Hạ xung CPU do nhiệt trên laptop khi chạy liên tục nhiều test | Trung bình | Cắm sạc, bật Performance mode, kê tản nhiệt, hỗ trợ cờ `--threads` để hạ xuống `N - 2` luồng nếu nhiệt độ quá cao, và khóa mốc dừng mềm ở 105 giây. |

## Các quyết định kỹ thuật đã chốt

1. **Toolchain Rust trên Windows:** Đã kiểm tra nhanh: chưa có Visual Studio C++ Build Tools (`link.exe`), có sẵn MSYS2 (`C:\msys64\ucrt64\bin\gcc.exe` 15.2.0, `ld` 2.45). Chốt dùng **GNU** (`stable-x86_64-pc-windows-gnu`) thống nhất trên cả 4 máy của đội.
2. **Giao diện CLI:** Hỗ trợ đồng thời chạy 1 file (`fabric-nest <input.json> <output.json>`) và chạy cả thư mục (`fabric-nest --dir <in_dir> <out_dir>` — xử lý tuần tự từng file để mỗi test nhận trọn `--threads` và hạn mức `--time-limit 105`), kèm cờ `--time-limit 105`, `--threads <N>`, `--verify-only`, `--seed <u64>`.
3. **Chế độ chạy thi:** Binary Rust độc lập chạy hoàn toàn offline trên máy chủ đạo **i7-13650HX** (20 luồng, biên dịch với `-C target-cpu=native` trực tiếp trên máy i7 trước khi thi).

