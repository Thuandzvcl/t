# Code Assistant (DeepSeek-Coder + RAG, Hugging Face)

Lập chỉ mục code (SQLite + BGE-M3), sinh gợi ý code và review Git diff bằng
DeepSeek-Coder. Model được tải từ Hugging Face ở lần chạy đầu.
Đây là bản thử nghiệm: luôn kiểm tra kết quả và chạy test.

## Chạy

Chạy trên Kaggle với GPU T4 x2 (import `kaggle_run.ipynb`). Máy khoảng 6 GB RAM không đủ
cho bản này.

    pip install -r requirements.txt
    python code_assistant.py --require-gpu index .
    python code_assistant.py --require-gpu generate "Giải thích cách tạo chỉ mục RAG."
    python code_assistant.py --require-gpu review --diff-file demo.diff
    python code_assistant.py review --repo /duong/dan/repo --base main

## Hỏi đáp có căn cứ

`knowledge/qa.jsonl` chứa các cặp hỏi-đáp đã kiểm chứng để RAG truy xuất cùng
mã nguồn và tài liệu. Mỗi dòng là một JSON object có `question` và `answer`;
`source` là tùy chọn nhưng nên ghi file hoặc tài liệu làm căn cứ. Khi bổ sung
hoặc sửa dữ liệu, chạy lại lệnh `index` để cập nhật chỉ mục.

Đây là RAG, không phải fine-tune trọng số model. Độ chính xác phụ thuộc vào câu
trả lời và nguồn được kiểm chứng; hãy thêm các câu hỏi kiểm thử riêng trước khi
dùng cho quyết định quan trọng.

`--require-gpu` giúp Kaggle dừng với lỗi rõ ràng thay vì chạy âm thầm trên CPU.
Model 1.3B được đặt trên một GPU; GPU thứ hai có thể nhàn là bình thường với model
nhỏ và sinh từng token tuần tự. Khi chạy, CLI in thiết bị model và tốc độ token.
Torch không bị ghim phiên bản để tránh thay thế bản CUDA Kaggle đã cài sẵn.

Model lớn hơn (tùy chọn đặt trước lệnh con):

    python code_assistant.py --model deepseek-ai/deepseek-coder-6.7b-instruct --4bit review --diff-file demo.diff

Tùy chọn: `--model`, `--embed-model`, `--db`, `--4bit`; biến môi trường
`CODE_MODEL`, `EMBED_MODEL`, `CODE_ASSISTANT_DB`.

- Index cũ tạo bằng Ollama phải được index lại.
- Mỗi repo dùng một database riêng (`--db`), index mới sẽ ghi đè dữ liệu cũ.
- Test: `python -m unittest test_code_assistant`
