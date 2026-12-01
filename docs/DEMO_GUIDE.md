# Hướng dẫn demo Gradio — Đề tài 19 (Môn Học Sâu)

**Tên đề tài:** Nhận dạng tiếng nói tiếng Việt tự động chuyển thành văn bản (ASR)  
**Tên tiếng Anh:** *Automatic Speech Recognition for Vietnamese Language*  
**Hai mô hình so sánh:** `Wav2Vec2-Vietnamese` và `Whisper fine-tuned`

## Chạy Demo Web

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/launch_demo.py --port 7860
```

Truy cập `http://127.0.0.1:7860`.

## Luồng sử dụng

1. **Dữ liệu đầu vào:** Tải tệp âm thanh/video (`WAV, FLAC, OGG, MP3, M4A, AAC, WEBM, OPUS, MP4`) hoặc ghi âm trực tiếp qua Microphone.
2. **Kiểm tra thông tin tệp:** Giao diện tự động hiển thị tên tệp, thời lượng và tần số lấy mẫu.
3. **Chọn mô hình:** Chọn **`Wav2Vec2-Vietnamese`** hoặc **`Whisper fine-tuned`**.
4. **Transcript tham chiếu (tùy chọn):** Nhập câu chuẩn nếu muốn tính tự động chỉ số **WER** và **CER**.
5. **Thực thi:**
   - Nhấn **Nhận dạng tiếng nói** để chạy mô hình đang chọn và xem 4 thẻ chỉ số kỹ thuật (*Thời gian suy luận + RTF*, *Độ tin cậy ước tính*, *WER*, *CER*).
   - Nhấn **So sánh cả 2 mô hình** để chạy đối chiếu song song cả `Wav2Vec2-Vietnamese` và `Whisper fine-tuned` trên cùng tệp âm thanh trong một bảng trực quan.

## Guardrails kỹ thuật

- **Giải mã đa định dạng 100%:** Tự động đọc qua `SoundFile` và fallback sang `FFmpeg` cho các định dạng container di động/trình duyệt (`.m4a`, `.webm`, `.mp4`, `.aac`, `.opus`).
- **Phân đoạn thông minh theo khoảng nghỉ câu:** Không giới hạn tổng thời lượng; audio dài được chia thành các đoạn tối đa 28 giây tại vùng năng lượng âm thanh (RMS) thấp nhất để tránh cắt đứt âm tiết đang phát âm.
- **Từ điển Unigrams + Mã miền:** `Wav2Vec2-Vietnamese` kết hợp KenLM 4-gram và từ điển unigrams + âm tiết đánh vần giúp tách từ chuẩn xác và không bị dính chữ.
