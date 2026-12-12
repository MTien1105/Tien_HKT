# Quy tắc đóng góp (Contributing)

Tài liệu này quy định cách làm việc chung trên repo `TBL251/Hackathon` cho cả đội (4 thành viên).

## 1. Quy tắc nhánh (Branching)

- `main`: nhánh ổn định để nộp bài và chạy thi. **Không `git push` trực tiếp lên `main`**, không dùng `--force`, không xóa nhánh. Mọi cập nhật vào `main` đều đi qua Pull Request từ `develop` do trưởng nhóm duyệt.
- `develop`: nhánh mặc định (`default branch`) để cả đội cải tiến thuật toán, công cụ và tài liệu.
- Khi làm thay đổi lớn hoặc thử nghiệm thuật toán mới có nguy cơ làm hỏng bản đang chạy, tạo nhánh con từ `develop` theo dạng `feat/<ten-tinh-nang>`, `perf/<mo-ta>`, hoặc `fix/<ten-loi>`, test xong rồi tạo PR gộp về `develop`.

## 2. Quy trình kéo và đẩy code

Lần đầu clone repo (mặc định sẽ vào sẵn `develop`):
```powershell
git clone https://github.com/TBL251/Hackathon.git
cd Hackathon
```

Nếu đã clone từ trước, chuyển sang `develop`:
```powershell
git fetch origin
git checkout -b develop origin/develop
```

Trước khi bắt đầu sửa code, luôn đồng bộ bản mới nhất của `develop`:
```powershell
git checkout develop
git pull origin develop
```

Đẩy thay đổi lên `develop`:
```powershell
git add <cac-file-da-sua>
git commit -m "perf(solver): mo ta ngan gon thay doi"
git push origin develop
```

## 3. Quy ước đặt tên commit

Dùng tiền tố ngắn gọn để dễ rà soát lịch sử:
- `feat:` thêm tính năng mới (ví dụ: `feat(cli): them co --resume`)
- `perf:` tối ưu thuật toán, tốc độ hoặc chất lượng xếp hình
- `fix:` sửa lỗi logic, lỗi hình học hoặc lỗi verifier
- `docs:` cập nhật README, kiến trúc, hồ sơ hoặc hướng dẫn
- `chore:` cập nhật Docker, script, cấu hình build

## 4. Kiểm tra bắt buộc trước khi push

Mọi thay đổi chạm vào mã nguồn Rust trong `fabric-nest/` phải vượt qua đầy đủ các bước sau trên máy cá nhân trước khi push:

1. Build và chạy toàn bộ unit test (0 lỗi, 0 warning):
   ```powershell
   cd fabric-nest
   cargo test --release --offline
   cargo build --release --offline
   ```
2. Chạy kiểm thử nhanh trên bộ `stress_tests/` (52 file):
   - Tỉ lệ hợp lệ qua Exact Vector Verifier phải đạt **100%** (52/52 file `OK`).
   - Không có file nào vượt giới hạn thời gian thi (`< 120s/test`).
   - Tổng số bộ xếp được (`total_n`) không giảm và tổng diện tích lãng phí (`total_WA`) không tăng so với bản `main` hiện tại.
3. Không thêm crate mạng hoặc phụ thuộc ngoài không cần thiết (solver phải chạy hoàn toàn offline trong phòng thi).

## 5. Quy tắc file không commit

- Không commit thư mục build trung gian của Cargo (`fabric-nest/target/debug/`, `.rlib`, `.fingerprint`), file log tạm hoặc output chạy thử chưa được thống nhất.
- Không commit mật khẩu, API key, token cá nhân.
- Chỉ cập nhật lại file binary `fabric-nest/target/release/fabric-nest.exe` khi bản build đó đã pass test và dùng đúng toolchain thống nhất của đội (`stable-x86_64-pc-windows-gnu`).

## 6. Quy trình Pull Request (`develop` -> `main`)

Khi `develop` đã cải thiện rõ rệt so với `main`, tạo Pull Request trên GitHub từ `develop` sang `main` kèm đầy đủ thông tin:
- Tóm tắt ngắn gọn thay đổi đã làm.
- Bảng so sánh kết quả benchmark trước và sau trên `stress_tests/` hoặc tập `train/` (số file hợp lệ, `total_n`, `total_WA`, `avg_util`, thời gian chạy lớn nhất).
- Ghi rõ máy chạy benchmark (ví dụ: i7-13650HX hoặc Ryzen 5) và `--time-limit`.
- Chờ trưởng nhóm kiểm tra và bấm **Merge**.
