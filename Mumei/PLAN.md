# Kế hoạch Mumei

Lập ngày 2026-12-07. Đánh dấu `[x]` khi xong một việc.

## Hiện trạng

- Model: `Qwen/Qwen3-4B` + LoRA, chạy bằng `transformers` (4-bit).
- Máy: RTX 3050 Ti Laptop 4 GB VRAM, 16 GB RAM (một thanh DDR4-2400), ổ C còn khoảng 43 GB.
- Python chạy model: `C:\Mumei\.venv`.
- Adapter đang dùng: dòng `FINAL_ADAPTER_DIR` trong `config.py`.
- Memory: `mem/` (semantic, episodic, working). Procedural nằm trong LoRA.
- Dữ liệu train: `datagen/out/mumei_mem_v1.jsonl`.
- Người dùng nói tiếng Anh.

## Quy tắc chung

- Không đưa câu nào trong `eval/memory_eval.jsonl` vào dữ liệu train.
- Định dạng memory chỉ quyết định ở `mem/prompt.py`. Đổi định dạng thì phải tạo lại data và train lại.
- Không xóa file, chuyển vào `C:\Mumei\deleted\`.
- Hỏi trước khi tải model hoặc cài gói lớn. Cài gói thì khóa phiên bản torch CUDA.
- Giọng và persona theo `C:\Mumei\prompts\prompt.txt`.

## 0. Việc còn dở

- [ ] Chạy `eval/run_eval.py --adapter` cho `adapters\mem_v1\epochs\checkpoint-211`, `-422`, `-633` và adapter `Main`.
      Xong khi: chọn được adapter tốt nhất và ghi vào `config.py`.

## 1. Speech-to-text (làm được ngay)

- [ ] Cài `faster-whisper`, model `small.en`, chạy trên CPU.
- [ ] `app.py`: thêm API nhận file ghi âm, trả về chữ.
- [ ] `static/index.html`: nút micro; chữ hiện vào ô nhập để sửa rồi mới gửi.
- Xong khi: nói một câu trong trình duyệt trên máy này, chữ hiện đúng, Mumei trả lời bằng chữ.
- Lưu ý: mở từ điện thoại qua `http` thì trình duyệt chặn micro.

## 2. Đo model mới

- [ ] Tải llama.cpp và bản GGUF 4-bit của `Qwen/Qwen3.5-9B` (hỏi trước khi tải).
- [ ] Đo token/giây và RAM dùng khi đẩy khoảng 3 GB lên GPU.
- Xong khi: quyết định được dùng 9B, `Qwen/Qwen3-8B`, hay giữ 4B.

## 3. Train LoRA cho model mới

- [ ] Thử train ngắn để biết `train.py` và notebook Colab chạy được với model mới.
- [ ] Kiểm tra LoRA tự train chạy được trên llama.cpp (chưa được xác nhận).
- [ ] Train đủ. Bắt đầu với 1-2 epoch vì lần trước 3 epoch bị overfit.
- Xong khi: điểm eval không thấp hơn adapter tốt nhất của 4B.

## 4. Chuyển runtime sang llama.cpp

- [ ] Sửa `chat.py`, `app.py`, `mem/extract.py` (extraction chạy với LoRA tắt).
- Xong khi: chat, memory và eval chạy như trước.

## 5. Computer vision

- [ ] Nhận ảnh trong app, Mumei trả lời bằng chữ.
- [ ] Memory lưu mô tả bằng chữ, không lưu ảnh.
- Xong khi: gửi một ảnh và nhận câu trả lời đúng nội dung, đúng giọng.
