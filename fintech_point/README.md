# Vietnam Bank Fintech Scoring (`fintech_point`)

Mô hình chấm điểm mức độ sẵn sàng & trưởng thành Fintech (**thang 100 điểm**) từ **Annual Report tiếng Anh** của các ngân hàng thương mại Việt Nam (MB Bank, Techcombank, ACB, Vietcombank, TPBank, VPBank...).

## Kiến trúc Hybrid gọn nhẹ
1. **Đọc PDF nhanh (`src/pdf_reader.py`)**: Dùng `PyMuPDF` trích xuất text toàn bộ cuốn báo cáo trong 1–2 giây, tự nhận diện trang scan và chỉ tách bảng markdown trên các trang đã chọn.
2. **Lọc trang thông minh (`src/page_filter.py`)**: Dùng `BM25` + từ khóa trọng số + mật độ số liệu để lọc từ ~200 trang xuống **~10–16 trang liên quan nhất**, giúp giảm mạnh token và tránh nhiễu mục lục.
3. **Trích xuất có cấu trúc (`src/extractor.py`)**:
   - **Chế độ `gemini` (khuyên dùng):** Gọi Gemini API (`gemini-3.8-flash`) với Pydantic JSON Schema kèm số trang & trích dẫn gốc, đồng thời cache kết quả vào `data/cache/`.
   - **Chế độ `heuristic` (offline):** Chạy cục bộ không cần API key để test nhanh.
4. **Scoring Engine minh bạch (`src/scorer.py`)**: Chấm điểm hoàn toàn bằng Python theo `config.yaml` (dễ dàng đổi trọng số & ngưỡng mà không cần sửa code).

## Cài đặt & Chạy thử

1. Kích hoạt môi trường ảo và cài thư viện:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Tạo file `.env` từ mẫu và dán Gemini API Key (lấy miễn phí tại Google AI Studio):
   ```powershell
   Copy-Item .env.example .env
   ```
3. Chạy giao diện Streamlit:
   ```powershell
   streamlit run app.py
   ```
4. Hoặc chạy hàng loạt qua CLI (bỏ các file PDF vào `data/raw_pdfs/`):
   ```powershell
   python main.py
   ```
5. Chạy unit tests:
   ```powershell
   pytest
   ```
