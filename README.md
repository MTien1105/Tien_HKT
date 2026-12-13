# fabric-nest — Bộ giải tối ưu sơ đồ cắt vải 2D (IT Hackathon 2026)

Bộ giải bài toán lập sơ đồ cắt vải 2D (marker making / 2D irregular strip packing) viết bằng **Rust**, chạy hoàn toàn ngoại tuyến, đảm bảo hợp lệ 100% theo hình học vector chính xác `f64` và được thiết kế mô-đun để kế thừa mở rộng trực tiếp ở Vòng Chung kết.

## Tóm tắt bài toán

Cho tấm vải chữ nhật $L = 6000\text{ mm}$, $W = 1500\text{ mm}$ và một bộ rập gồm tối đa 30 loại mảnh (tổng tối đa 40 mảnh/bộ). Mỗi mảnh là một đa giác đơn (3–256 đỉnh, có thể lõm, ngược chiều kim đồng hồ) hoặc một hình tròn bán kính nguyên $R \ge 1\text{ mm}$.

- Mục tiêu số 1: tối đa hóa số bộ hoàn chỉnh $n$, tương đương tối thiểu hóa diện tích vải thừa $WA = L \times W - n \times A_{\text{bộ}}$.
- Mục tiêu số 2 (xét khi chênh lệch tổng $WA < 0{,}01\text{ mm}^2$): giảm thời gian chạy, giới hạn cứng dưới 120 giây/bộ.
- Ràng buộc cứng: xoay tự do liên tục $[0, 2\pi)$ không được lật mặt, nằm trọn trong $[0, L] \times [0, W]$ (được chạm mép), khoảng cách Euclid giữa mọi cặp mảnh $\ge g = 1\text{ mm}$ (sai số kiểm tra $\varepsilon = 10^{-6}\text{ mm}$), vận hành 100% ngoại tuyến.

## Cấu trúc thư mục

```text
Hackathon/
├── .github/workflows/
│   └── ci_and_benchmark.yml       # Cloud CI miễn phí + chạy ma trận 20 shard song song 1.000 test trên GitHub Actions
├── Dockerfile                     # Multi-stage Docker build (Rust release + Python 3 tools)
├── docker-compose.yml             # Chạy ngay solver hoặc benchmark offline (network_mode: none)
├── train/                         # 1.000 bộ dữ liệu rập quần huấn luyện (set_000000..set_000999.json)
├── stress_tests/                  # 52 bộ kiểm thử cực biên tổng hợp (tròn, 256 đỉnh, lõm sâu, n=0/1/100+)
├── tools/
│   ├── gen_stress_tests.py        # Sinh và tự kiểm tra hình học 52 bộ stress_tests/
│   ├── render_svg.py              # Xuất sơ đồ cắt ra ảnh SVG (tự đảo trục y, gốc (0,0) ở dưới-trái)
│   ├── benchmark.py               # Đo hàng loạt, hỗ trợ chia shard (--shard k/N) và xuất CSV
│   └── kaggle_sharded_run.sh      # Script dự phòng chạy chia phần trên Kaggle CPU
├── tasks/
│   ├── plan.md                    # Kiến trúc kỹ thuật tổng thể và lộ trình V1 -> V8
│   └── todo.md                    # Danh sách task và kết quả nghiệm thu V1 -> V7
└── fabric-nest/                   # Mã nguồn Rust chính
    ├── Cargo.toml
    ├── .cargo/config.toml         # Bật -C target-cpu=native
    ├── ARCHITECTURE.md            # Bảng điểm nối mở rộng nhanh cho Vòng Chung kết
    └── src/
        ├── lib.rs
        ├── main.rs                # CLI chạy 1 file, chạy thư mục (--dir) và kiểm chứng (--verify-only)
        ├── model.rs               # Problem, PieceSpec, Shape, Placement, Solution, Constraints
        ├── io.rs                  # Đọc/ghi JSON bằng BufWriter (tọa độ cố định 10 chữ số thập phân)
        ├── verifier.rs            # Exact Vector Verifier độc lập (khớp Procrustes trung bình đỉnh gốc)
        ├── spatial.rs             # UniformGrid cập nhật tăng dần O(1) + lưới mật độ 50x50 mm
        ├── geom/
        │   ├── mod.rs             # Vec2, Aabb, RigidTransform, lọc đỉnh thẳng hàng nội bộ
        │   ├── distance.rs        # Khoảng cách f64 chính xác + chuỗi cạnh chia 8 khúc [Aabb; 8]
        │   ├── decompose.rs       # Tam giác hóa Ear Clipping + độ sâu xuyên thấu SAT
        │   ├── offset.rs          # Cận dưới Minkowski qua bao lồi Conv(P) & bao ngoài <= 24 đỉnh
        │   └── poles.rs           # Đường tròn nội tiếp cực đại (Medial-Axis Poles) dạng SoA
        └── solver/
            ├── mod.rs             # Cắt nhanh n=0, lõi va chạm 4 cấp Fail-Fast, điều phối 2 tầng
            ├── pair.rs            # Góc xoay theo cạnh bao lồi/đường chéo & cặp tự ăn khớp 180°
            ├── tiling.rs          # Tầng 1A: Periodic Interlocking Strip Tiling (khối k = 6..1 bộ)
            ├── constructive.rs    # Tầng 1B: Global Multi-Set Constructive (bitset [u64; 4] + trượt 3 trục)
            ├── lattice.rs         # Tầng 1C: Lattice Band Nesting (dải mạng tinh thể kép 180° theo loại mảnh)
            ├── loss.rs            # Hàm phạt trơn không phẳng gradient + trọng số GLS thưa
            └── sparrow.rs         # Tầng 2: Left-Gravity, Smart Insertion, LatticeSeed, 2-Phase Coord Descent, Portfolio
```

---

## Cách 1: Chạy ngay bằng Docker (clone về là chạy được trên mọi máy)

Cách này không yêu cầu cài Rust, MSYS2 hay Python trên máy chủ. Container chạy ở chế độ `network_mode: "none"` (ngắt mạng hoàn toàn đúng luật thi).

### 1.1 Dùng Docker Compose (gọn nhất)

```bash
# Build image tối ưu theo tập lệnh CPU của máy hiện tại
docker compose build

# Giải 1 file đầu vào -> ghi kết quả vào thư mục ./out/
docker compose run --rm solver train/set_000000.json out/set_000000.json --time-limit 30

# Kiểm chứng độc lập file kết quả
docker compose run --rm solver --verify-only train/set_000000.json out/set_000000.json

# Giải toàn bộ 1 thư mục
docker compose run --rm solver --dir stress_tests out/stress --time-limit 10

# Chạy benchmark phân tán chia 4 máy (máy 1 chạy 1/4, các máy khác đổi thành 2/4, 3/4, 4/4)
docker compose run --rm benchmark --input-dir train --out-dir out --shard 1/4 --time-limit 30 --csv out/shard1.csv
```

### 1.2 Dùng lệnh `docker` thuần (nếu máy chưa bật plugin Compose)

```powershell
# Build image
docker build -t fabric-nest .

# Giải 1 file trên Windows PowerShell
mkdir -Force out
docker run --rm --network none -v "${PWD}/out:/workspace/out" fabric-nest train/set_000000.json out/set_000000.json --time-limit 30

# Chạy benchmark shard 1/4 bằng Python có sẵn trong container
docker run --rm --network none -v "${PWD}/out:/workspace/out" --entrypoint python3 fabric-nest tools/benchmark.py --input-dir train --out-dir out --shard 1/4 --time-limit 30 --csv out/shard1.csv
```

> Lưu ý khi đem Docker image sang máy khác: mặc định `Dockerfile` biên dịch với `-C target-cpu=native` để đạt tốc độ cao nhất trên máy đang build. Nếu muốn build 1 image duy nhất đem sang nhiều máy x86_64 khác nhau, build bằng:
> `docker build --build-arg RUSTFLAGS="-C target-cpu=x86-64-v3" -t fabric-nest .`

---

## Cách 2: Cài đặt và chạy Native trên Windows (khuyến nghị khi thi chính thức)

Đội thống nhất sử dụng toolchain **`stable-x86_64-pc-windows-gnu`** trên cả 4 máy Windows và biên dịch bản thi chính thức trực tiếp trên máy chủ đạo **Intel Core i7-13650HX (20 luồng)**.

### 2.1 Cài đặt môi trường lần đầu

```powershell
winget install Rustlang.Rustup
$env:PATH += ";$env:USERPROFILE\.cargo\bin"
rustup default stable-x86_64-pc-windows-gnu
rustc --version
cargo --version
```

*(Tệp `fabric-nest.exe` sau khi build chỉ liên kết tới DLL hệ thống của Windows như `KERNEL32.dll`, `ntdll.dll`, `api-ms-win-crt-*`, không cần cài thêm runtime bên ngoài).*

### 2.2 Kiểm thử và biên dịch bản Release

```powershell
cd fabric-nest

# Chạy toàn bộ 41 unit test ở chế độ tối ưu release
cargo test --release --offline

# Biên dịch file thực thi tại fabric-nest\target\release\fabric-nest.exe
cargo build --release --offline
```

> Quan trọng: Do `fabric-nest/.cargo/config.toml` bật `-C target-cpu=native`, **máy nào tự chạy `cargo build --release` trên máy đó** (không copy file `.exe` build trên máy AMD Ryzen sang máy Intel i7 để tránh lệch tập lệnh CPU).

### 2.3 Các lệnh CLI thường dùng

```powershell
# Xem hướng dẫn tham số
.\fabric-nest\target\release\fabric-nest.exe --help

# 1. Chạy giải 1 file đơn lẻ (mặc định --time-limit 105 giây, dùng toàn bộ luồng CPU)
.\fabric-nest\target\release\fabric-nest.exe train\set_000000.json out\set_000000.json --time-limit 105 --threads 20 --seed 42

# 2. Chạy giải tuần tự toàn bộ 1 thư mục (mỗi file nhận trọn số luồng và time-limit riêng)
.\fabric-nest\target\release\fabric-nest.exe --dir train out_all --time-limit 105 --threads 20

# 3. Chế độ chỉ kiểm tra tính hợp lệ và tính WA (--verify-only) cho 1 file hoặc cả thư mục
.\fabric-nest\target\release\fabric-nest.exe --verify-only train\set_000000.json out\set_000000.json
.\fabric-nest\target\release\fabric-nest.exe --verify-only --dir train out_all

# 4. Chạy danh sách các set chỉ định trên PowerShell (ví dụ set 0, 12, 48, 52)
mkdir -Force out_custom
@(0, 12, 48, 52) | ForEach-Object {
    $name = ("set_{0:D6}.json" -f $_)
    .\fabric-nest\target\release\fabric-nest.exe "train\$name" "out_custom\$name" --time-limit 30 --seed 42
    .\fabric-nest\target\release\fabric-nest.exe --verify-only "train\$name" "out_custom\$name"
}
```

### 2.4 Công cụ Python hỗ trợ phát triển (SVG & Benchmark 4 máy)

Chỉ dùng thư viện chuẩn của Python 3.10+, không cần `pip install`:

```powershell
# Sinh lại 52 bộ kiểm thử cực biên trong stress_tests/
python tools\gen_stress_tests.py

# Xuất sơ đồ cắt ra file ảnh SVG (mở bằng trình duyệt bất kỳ để soi bố cục và khe cắt)
python tools\render_svg.py train\set_000000.json out\set_000000.json out\set_000000.svg

# Chạy benchmark phân tán trên 4 máy của đội (mỗi máy nhận đúng 250/1000 file):
# - Máy 1: --shard 1/4
# - Máy 2: --shard 2/4
# - Máy 3 (i7 chủ đạo): --shard 3/4
# - Máy 4: --shard 4/4
python tools\benchmark.py --input-dir train --out-dir out_shard1 --shard 1/4 --time-limit 30 --csv shard1.csv
```

---

## Kiến trúc thuật toán và kết quả thực nghiệm V1 -> V7

### Các thành phần cốt lõi
1. **Cận trên toán học an toàn cho đa giác lõm ($n_{\max}^{\text{strict}}$):** 71,9% mảnh rập trong `train/` là đa giác lõm với cạnh cong ngắn tới `0.056 mm`. Thay vì dùng công thức Steiner toàn chu vi (dễ tính thừa diện tích ở khe lõm gây cắt mất nghiệm hợp lệ), `offset.rs` tính cận dưới diện tích mở rộng Minkowski bán kính $r = (1 - \varepsilon)/2 = 0{,}4999995\text{ mm}$ qua các cạnh thuộc bao lồi $\text{Conv}(P)$, đảm bảo dừng ngay khi chạm tối ưu lý thuyết mà không bao giờ cắt nhầm nghiệm.
2. **Lõi phát hiện va chạm 4 cấp + chuỗi biên chia 8 khúc:**
   - Cấp 1: `UniformGrid` cập nhật tăng dần $O(1)$ không cấp phát heap.
   - Cấp 2: Hệ đường tròn nội tiếp cực đại (`Medial-Axis Poles`) lưu dạng mảng phẳng SoA.
   - Cấp 3: Đa giác bao ngoài rút gọn $\le 24$ đỉnh (biên an toàn $\ge 0{,}5005\text{ mm}$) cho mảnh $> 28$ đỉnh.
   - Cấp 4: Đo khoảng cách Euclid `f64` chính xác có cắt tỉa theo 8 khúc cạnh liên tiếp (`[Aabb; 8]`), loại bỏ ~95% cặp đoạn thẳng thừa trên rập 50–96 đỉnh.
3. **Solver lai 2 tầng đa luồng không khóa:**
   - **Tầng 1 (0,5–4 giây):** chạy song song `Periodic Interlocking Strip Tiling` (Tầng 1A, khối $k = 6..1$ bộ) cùng `Lattice Band Nesting` (Tầng 1C, gom cùng loại mảnh vào dải mạng tinh thể kép xoay `180°` kèm mặt nạ vị trí và nhét mảnh kệ đỉnh), kết hợp `Global Multi-Set Constructive` (Tầng 1B, quét lưới bitset `[u64; 4]` độ mịn `6 mm`, bắt tiếp xúc `Flush-Y` và trượt trọng lực 3 trục).
   - **Tầng 2 (tới mốc dừng mềm 105 giây):** hàm phạt trơn kết hợp độ sâu Poles và SAT tam giác tại chỗ khi `d == 0` + trọng số động GLS thưa. Trước mỗi mức $n$, bố cục $n-1$ được trượt dồn trái vi xoay (`Left-Gravity Compaction`), các worker bất đồng bộ chạy song song qua `SmartInSheet`, `StripShrink`, `LatticeSeed` (khởi tạo dải mạng tinh thể mở rộng `0.0` chồng lấn để ép về `6000 mm`), `PeriodicBlock`, `Compress` và `2-Phase Coordinate Descent` + Simplex xuống độ mịn `0.04 mm, 0.018°`.

### Kết quả đo đối chứng trên máy Ryzen 5 (12 luồng)

- **Trên toàn bộ 52 bộ `stress_tests/` (`--time-limit 2.5`):**
  - Hợp lệ: **52/52 (100%)**.
  - Bản V1 đạt `total_n = 1.270` (`total_WA = 187,75 triệu mm²`) -> **Bản V2 đạt `total_n = 1.380` (+110 bộ)**, giảm tổng vải thừa xuống `154,47 triệu mm²` (**tiết kiệm 33,28 triệu mm²**, giảm ~18% vải thừa).
- **Trên 17 file đối chứng đầu tiên của Shard 1 (`set_000000..set_000064` bước 4, `--time-limit 30`):**
  - Hợp lệ: **17/17 (100%)**.
  - Tăng số bộ trên **15/17 file** (0 file giảm): tổng số bộ tăng từ **`207` lên `226` bộ (+19 bộ)**, hiệu suất vải trung bình tăng từ **`60,99%` lên `67,15%`** (nhiều file vượt `70%–72,86%`), giảm **`9,55 triệu mm²`** vải thừa chỉ trên 17 file.

### Bản V3 trên nhánh `develop` (đo trên Ryzen 5, cùng máy, cùng lúc với bản V2)

Hai thay đổi:
- Hàm phạt và kiểm tra va chạm chỉ tính khoảng cách chính xác tới ngưỡng `1.0005 mm` (`polygon_polygon_dist_chunked_upto`). Kết quả vẫn chính xác khi `d < 1.0005`, nhưng bỏ qua được các cặp đoạn thẳng ở xa. Stage 2 đạt 250k–620k lần đánh giá/giây.
- Worker nén (`WorkerKind::Compress`): nếu một mức `n+1` chưa giải xong sau 1 giây, 1–2 luồng chuyển sang rút ngắn bố cục `n` theo kiểu Sparrow. Các worker khác khi khởi động lại sẽ lấy bố cục ngắn nhất đã qua kiểm tra.

### Bản V4: Hoàn thiện toàn bộ lộ trình tối ưu và chốt an toàn thi đấu

Các nâng cấp chính:
- Tầng 1 ([tiling.rs](fabric-nest/src/solver/tiling.rs), [constructive.rs](fabric-nest/src/solver/constructive.rs), [pair.rs](fabric-nest/src/solver/pair.rs), [offset.rs](fabric-nest/src/geom/offset.rs)): sửa lỗi hụt 1 ULP dấu phẩy động ở biên xuất phát `x0 = 0`, sửa bước nhảy né vật cản sang `max`, tìm kiếm cục bộ tối ưu bước lặp `pitch` với ngân sách chia đều theo từng khối `k`, ghép mảnh nhỏ vào hốc lõm `Conv(A) \ A`, xếp hạng ứng viên theo `(n, -used_max_x)` và tinh chỉnh golden-section cho góc đường chéo hẹp `< 0.25°`.
- Tầng 2 ([loss.rs](fabric-nest/src/solver/loss.rs), [sparrow.rs](fabric-nest/src/solver/sparrow.rs)): bổ sung cắt nhánh sớm `eval_piece_at_bounded` / `eval_piece_raw_bounded`, SAT tam giác chính xác đối xứng theo vùng giao AABB (bỏ `step_by`), gỡ toàn bộ placeholder chưa đặt khỏi `SpatialIndex` trước khi chèn bộ mới hoặc `ruin_and_recreate_hotspot`, thêm lượt dồn trái vi xoay, trượt tiếp tuyến theo cạnh bao lồi, lật `180°` khi hoán đổi mảnh, dừng sớm thích ứng có bảo vệ worker `StripShrink`, và kiểm tra `deadline` cứng dưới 120 giây bên trong mọi vòng lặp nặng.

### Bản V5: Đột phá xếp dải mạng tinh thể theo loại mảnh (`Lattice Band Nesting`)

Thay vì ép các mảnh khác hình dạng trong cùng một bộ nằm cạnh nhau, V5 tận dụng đúng quy định của đề (`set_id` là nhãn bộ, không bắt buộc gần nhau về vị trí) để gom toàn bộ bản sao của cùng loại mảnh thành dải mạng tinh thể kép xoay `180°` (phép xoay cứng, không lật), rồi gán `set_id` đủ bộ ở bước xuất kết quả:
- [lattice.rs](fabric-nest/src/solver/lattice.rs): tìm top-6 ô cơ sở `LatticeCell` cho từng loại mảnh chính (kết hợp cụm gạch biên phẳng và cụm lồng thung lũng `[p0 - ux0, p0, p0 + ux0]`, chứng minh khoảng cách `>= 1,001 mm` bằng cửa sổ Cramer), đổ mảnh theo mặt nạ vị trí tự lấp kệ đỉnh của dải trước, tách trượt dồn trái giữa phần kệ đỉnh và thân dải chính, bổ sung biến thể thả mảnh lớn `quantity = 1` vào kệ đỉnh và nhét mảnh phụ theo con trỏ `x` đơn điệu.
- [mod.rs](fabric-nest/src/solver/mod.rs) và [sparrow.rs](fabric-nest/src/solver/sparrow.rs): chạy Stage 1C song song với Stage 1A qua `rayon::join` (tìm `n` bằng nội suy dây cung) và bổ sung `WorkerKind::LatticeSeed` khởi tạo bố cục dải mở rộng `0.0` chồng lấn trên `[0, 1.20 * L]` cho cơ chế `StripShrink` của Tầng 2.

| Bộ đo | V2 | V3 | V4 | V5 (Lattice Band) |
| :--- | :--- | :--- | :--- | :--- |
| 52 `stress_tests/`, `--time-limit 2.5` | 52/52 hợp lệ, `total_n = 1.376` (`1.380`) | 52/52 hợp lệ, `total_n = 1.388` | 52/52 hợp lệ, `total_n = 1.453` (`total_WA = 148,34M mm²`) | 52/52 hợp lệ, `total_n = 1.645` (`total_WA = 115,31M mm²`) |
| 8 file `ab_in/` (`train/`), `--time-limit 30` | 8/8 hợp lệ, `total_n = 135..136` | 8/8 hợp lệ, `total_n = 141` | 8/8 hợp lệ, `total_n = 145` (`avg_util = 71,03%`) | 8/8 hợp lệ, `total_n = 165` (`avg_util = 80,10%`, `total_WA = 14,33M mm²`) |

Chi tiết 8 file `ab_in/` ở bản V5 (`--time-limit 30`, `--seed 42`): `set_000000` đạt `32` (`89,22%`), `set_000004` đạt `14` (`80,79%`), `set_000012` đạt `23` (`79,01%`), `set_000020` đạt `34` (`80,01%`), `set_000028` đạt `18` (`78,57%`), `set_000036` đạt `23` (`79,60%`), `set_000048` đạt `7` (`68,57%`), `set_000052` đạt `14` (`85,00%`). Tăng 20 bộ và giảm `31,3%` tổng diện tích vải thừa so với V4 (0 file giảm).

### Bản V6 và V7: Vượt mốc 80% trên toàn tập 1.000 test (`train/`) và chạy 100% Cloud CI

Từ phân tích trực quan trên 1.000 test bản V6 (chạy Kaggle 105 giây/test, đạt `17.927` bộ và `77,19%`), bản V7 triển khai loạt nâng cấp trực tiếp trên toàn bộ đường ống xếp dải mạng tinh thể:
- Tách riêng pha tính ô cơ sở `Stage 1C` không tranh chấp luồng trước `Stage 1A` trong [mod.rs](fabric-nest/src/solver/mod.rs), kéo tỷ lệ rơi về dải lặp chu kỳ yếu (`periodic_set_strip`) từ `153` test xuống còn `6` test.
- Nâng cấp [lattice.rs](fabric-nest/src/solver/lattice.rs): ưu tiên lưới không trượt ngang (zero-shear-first), tính mật độ thực có trừ phần thò biên và biên hữu hạn, khóa góc bậc hàng (`row_cliff`), giữ bắt buộc ô trực giao 90° trong top-8, mở rộng nhận diện cung tròn cong, tách 2 làn ngang (`dual_lane`) bằng mật độ diện tích đặc 2D thực tế, trượt khít đường nối theo từng hàng, đảo đáy/nóc biên và xoay 90° ở đuôi băng với 20 biến thể (giữ nguyên biến thể `0..11` tương thích đơn điệu V6).
- Nâng cấp [constructive.rs](fabric-nest/src/solver/constructive.rs) và [sparrow.rs](fabric-nest/src/solver/sparrow.rs): ưu tiên xếp lồng cung tròn nối tiếp, sửa nhanh các ứng viên `lattice_seeds` sát biên (`L + 36 mm`), phân chia thời gian nén `Compress` trên máy 4–5 vCPU và thử biến hình hàng tinh thể kết hợp đuôi băng.
- Chuyển toàn bộ kiểm thử và benchmark 1.000 test lên GitHub Actions miễn phí ([ci_and_benchmark.yml](.github/workflows/ci_and_benchmark.yml)): chạy song song 20 shard (50 test/shard, hoàn tất 1.000 test ở mốc 105 giây trong khoảng 1 giờ 11 phút, không tốn CPU máy cá nhân), tự động verify 100% và đóng gói JSON + SVG thành artifact tải về.

| Bộ đo (105 giây/test, `seed = 42`) | Bản V6 (Kaggle) | Bản V7 (GitHub Actions 20 shard) | Chênh lệch |
| :--- | ---: | ---: | ---: |
| 52 `stress_tests/` (`--time-limit 2.5`) | 52/52 hợp lệ (`1.645` bộ) | 52/52 hợp lệ (`1.648` bộ) | +3 bộ |
| 1.000 file `train/` hợp lệ (`--verify-only`) | 1.000 / 1.000 (100%) | 1.000 / 1.000 (100%) | 0 |
| Tổng số bộ (`total_n`) trên 1.000 test | 17.927 bộ | 18.638 bộ | +711 bộ |
| Hiệu suất dùng vải trung bình / trung vị / P90 | 77,19% / 77,45% / 81,52% | 80,10% / 80,15% / 84,62% | +2,91% / +2,70% / +3,10% |
| Hiệu suất cao nhất | 88,52% | 89,47% (`set_000707`, 36 bộ) | +0,95% |
| Tổng diện tích vải thừa (`total_WA`) | 2.053,10 m² | 1.790,57 m² | -262,53 m² (-12,8%) |
| Số test đạt `>= 80%` / `>= 85%` | 223 / 14 | 517 / 80 | +294 / +66 |
| Thắng / Hòa / Thua số bộ so với V6 | gốc | 549 / 432 / 19 | ròng +530 test |

Bật `FABRIC_NEST_TRACE=1` để in ra stderr số bộ và `used_max_x` của Stage 1C / Stage 1, thời gian giải từng mức `n`, số lần đánh giá/giây và chiều dài bố cục trước/sau khi nén.

---

## Hướng phát triển tiếp theo (Lộ trình V8 và Vòng Chung kết)

### 1. Lộ trình V8 từ phân tích 19,90% vải thừa còn lại của V7
Giải phẫu hình học và ảnh layout trên 1.000 test V7 cho thấy 19,90% vải thừa gồm 1,28% khe dao cắt 1 mm bắt buộc (không thể giảm), 11,52% khe khí giữa các hàng chi tiết eo thắt, 3,23% hốc liên thông lớn (`>= 35.000 mm²`), 2,02% đuôi phải trống và 1,85% hao hụt mép biên (riêng dải nóc `y = 1400..1500` tụt còn 67,2% so với 83,4% ở giữa). Năm hạng mục ưu tiên cho V8 (mục tiêu đẩy trung bình lên 83% đến 85,5%):
- Chèn mảnh nhỏ đồng bộ vào hốc bầu dục giữa hai hàng mảnh eo thắt ngay trong ô mạng cơ sở (co-tiling đa loại).
- Chế độ đóng siêu khối hỗn hợp cho nhóm ít bộ, nhiều loại (`97` test `n <= 9, >= 12` loại đang có trung bình 75,54% và chiếm trọn toàn bộ 8 test dưới 70%).
- Xếp gói 1 bộ hỗn hợp (mọi loại xoay tự do) vào khung chữ nhật đuôi phải trống cho 44 test đang dư `>= 1,0x` diện tích 1 bộ (217 test dư `>= 0,7x`).
- Ràng buộc khớp độ dốc giữa hai băng kề nhau để xóa các khe chữ V rộng 300 đến 400 mm và trừ sẵn hành lang nóc liên tục để rải các mảnh dải hẹp.
- Giữ song song một nhánh ứng viên thuần trực giao (`0°/90°`, không nghiêng) để loại bỏ triệt để 19 test V7 thua V6.
- Đo thực tế ở mốc `--time-limit 105` trên máy Intel Core i7-13650HX (20 luồng) và đối chiếu chéo kết quả lên cổng checker trực tuyến `https://it-hackathon-2026.vercel.app/`.

### 2. Sẵn sàng mở rộng nhanh cho Vòng Chung kết
Mã nguồn đã tách sẵn hợp đồng `Constraints` trong [model.rs](file:///e:/Hackathon/fabric-nest/src/model.rs) và hướng dẫn chi tiết từng bước sửa trong 10–20 phút tại [ARCHITECTURE.md](file:///e:/Hackathon/fabric-nest/ARCHITECTURE.md) cho các kịch bản phổ biến ở Vòng Chung kết:
- **Vùng khuyết tật / lỗi trên tấm vải:** chỉ cần đọc tọa độ vùng lỗi từ JSON nạp vào `Constraints::defect_zones` (đã nối sẵn kiểm tra ở cả Tầng 1, hàm phạt Tầng 2 và `verifier.rs`).
- **Canh sợi dọc vải (grainline) hoặc giới hạn tập góc xoay cho phép:** chuyển `RotationPolicy::Continuous` sang `RotationPolicy::AllowedAnglesRad(...)`.
- **Cho phép lật mặt mảnh rập (mirror/flip):** bật `Constraints::allow_flip` để sinh thêm mẫu đối xứng gương và mở rộng hàm khớp `fit_rigid_polygon`.
- **Đa cỡ sản phẩm (S/M/L) có trọng số hoặc tối thiểu hóa chiều dài vải cắt `L_used`:** tận dụng trực tiếp cơ chế thu hẹp `LayoutState::active_length` đã có sẵn trong nhánh `Strip-Shrink` của `sparrow.rs`.
