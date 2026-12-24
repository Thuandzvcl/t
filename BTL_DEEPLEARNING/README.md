# Code Assistant (DeepSeek-Coder + RAG, Hugging Face)

Lập chỉ mục code (SQLite + BGE-M3), sinh gợi ý code và review Git diff bằng
DeepSeek-Coder. Model được tải từ Hugging Face ở lần chạy đầu.
Đây là bản thử nghiệm: luôn kiểm tra kết quả và chạy test.

## Chạy

Chạy trên Kaggle với GPU T4 x2 (import `kaggle_run.ipynb`). Máy khoảng 6 GB RAM không đủ
cho bản này.

    pip install -r requirements.txt
    python code_assistant.py index .
    python code_assistant.py generate "Explain how the RAG index is built."
    python code_assistant.py review --diff-file demo.diff
    python code_assistant.py review --repo /duong/dan/repo --base main

Model lớn hơn (tùy chọn đặt trước lệnh con):

    python code_assistant.py --model deepseek-ai/deepseek-coder-6.7b-instruct --4bit review --diff-file demo.diff

Tùy chọn: `--model`, `--embed-model`, `--db`, `--4bit`; biến môi trường
`CODE_MODEL`, `EMBED_MODEL`, `CODE_ASSISTANT_DB`.

- Index cũ tạo bằng Ollama phải được index lại.
- Mỗi repo dùng một database riêng (`--db`), index mới sẽ ghi đè dữ liệu cũ.
- Test: `python -m unittest test_code_assistant`
