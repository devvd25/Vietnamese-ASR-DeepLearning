# Vietnamese ASR Live Captions v2.0

Chrome Extension Manifest V3 tạo phụ đề tiếng Việt gần realtime cho YouTube và mọi tab trình duyệt có âm thanh bằng đúng hai model local của đồ án **Đề tài 19 — Môn Học Sâu**:

- **`Wav2Vec2-Vietnamese`**: mặc định (CTC + KenLM 4-gram, tốc độ suy luận nhanh).
- **`Whisper fine-tuned`**: mô hình Seq2Seq đã fine-tune trên dữ liệu tiếng Việt để đối chiếu.

## 1. Điểm mới ở phiên bản v2.0

- **Thu âm & hạ mẫu 16 kHz ngay trong `AudioWorklet`**: giảm 66% băng thông WebSocket so với bản 48 kHz cũ, hỗ trợ cửa sổ độ trễ thấp **2–6 giây**.
- **Khử lặp từ nối hoàn chỉnh (`1..N` từ)**: loại bỏ triệt để hiện tượng lặp từ đơn ở ranh giới hai cửa sổ âm thanh.
- **Hỗ trợ YouTube (`www`, `m`, `music`) và mọi tab web (`http/https`)**: tự động gắn lớp phủ phụ đề Shadow DOM và tự đóng phiên khi đóng tab.
- **Lịch sử phụ đề trực tiếp & Xuất tệp `.SRT`**: xem lại toàn bộ các câu đã nhận dạng kèm mốc thời gian `[MM:SS]`, sao chép nhanh hoặc tải ngay tệp phụ đề chuẩn `.SRT`.
- **Tùy chỉnh cỡ chữ (`Nhỏ / Vừa / Lớn`) & Phím tắt `Alt+Shift+C`**: bật/tắt phụ đề tức thì không cần mở popup.

## 2. Chạy server local

Từ thư mục gốc dự án:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\launch_realtime_server.py --config config.phowhisper_vietspeech_10h.yaml --port 8765
```

Kiểm tra server tại `http://127.0.0.1:8765/health`.

## 3. Cài extension dạng unpacked

1. Mở `chrome://extensions` hoặc `edge://extensions`.
2. Bật **Developer mode**.
3. Chọn **Load unpacked**.
4. Chọn đúng thư mục `extension` (hoặc `dist/vietnamese-asr-live-captions-v2.0.0`) của dự án.

## 4. Kiểm thử & Đóng gói

```powershell
python scripts\package_extension.py
python -m pytest tests\test_realtime_caption.py tests\test_realtime_server.py tests\test_realtime_cli.py tests\test_youtube_extension_package.py -q
node --test tests\js\service_worker.test.mjs
python tests\browser_extension_smoke.py
```
