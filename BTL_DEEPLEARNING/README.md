# Local Code Assistant (DeepSeek-Coder + RAG)

Ứng dụng dòng lệnh chạy local để lập chỉ mục code, lấy ngữ cảnh liên quan bằng
RAG, nhờ LLM gợi ý thay đổi và review Git diff. Code và index mặc định ở trên
máy của bạn; ứng dụng gọi Ollama tại `http://localhost:11434`, không dùng API key.

> **Giới hạn:** đây là MVP thử nghiệm, không phải công cụ review bảo đảm đúng.
> DeepSeek-Coder 1.3B phù hợp hơn với máy khoảng 5.7 GB RAM nhưng câu trả lời có
> thể sai hoặc bỏ sót lỗi. Luôn kiểm tra code, chạy test/linter và duyệt thủ công.

## 1. Thành phần và luồng hoạt động

- **Ollama** chạy LLM và model embedding trên máy.
- **DeepSeek-Coder 1.3B** sinh gợi ý code và nhận xét diff.
- **BGE-M3** tạo vector embedding; cùng model này phải được dùng khi index và query.
- **SQLite** lưu các đoạn code, vector và tên file trong
  `.code_assistant\index.sqlite3`. MVP không cần Docker hay Qdrant.
- **RAG:** câu hỏi/diff được biến thành embedding, tìm 5 đoạn gần nhất trong
  index, rồi gửi các đoạn cùng yêu cầu cho LLM.

Lệnh `generate` chỉ in gợi ý ra terminal, **không tự thay đổi file**.
`review` chỉ đưa nhận xét bằng văn bản, không đăng comment lên GitHub.

## 2. Cài đặt ban đầu (Windows / PowerShell)

Ollama và hai model đã được cài trên máy cấu hình dự án này. Để thiết lập máy
khác:

1. Cài [Ollama for Windows](https://ollama.com/download), rồi mở ứng dụng.
2. Tải model:

   ```powershell
   ollama pull deepseek-coder:1.3b
   ollama pull bge-m3
   ```

3. Cài Python 3.10 trở lên và Git for Windows.
4. Trong PowerShell, chuyển đến thư mục chứa ứng dụng:

   ```powershell
   cd C:\BTL_DEEPLEARNING
   ```

5. Tạo môi trường Python tùy chọn:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   Ứng dụng chỉ dùng thư viện chuẩn Python, không cần `pip install`.
   Nếu PowerShell chặn kích hoạt môi trường, có thể bỏ qua kích hoạt và gọi
   Python trực tiếp:

   ```powershell
   .\.venv\Scripts\python.exe .\code_assistant.py --help
   ```

6. Kiểm tra Ollama và model:

   ```powershell
   ollama --version
   ollama list
   ```

   Danh sách cần có `deepseek-coder:1.3b` và `bge-m3:latest`. Nếu `ollama` chưa
   được nhận diện, mở PowerShell mới hoặc khởi động lại VS Code. Nếu server chưa
   chạy, mở ứng dụng Ollama rồi thử lại.

## 3. Chọn repository và tạo RAG index

Thay đường dẫn bên dưới bằng thư mục code bạn muốn hỏi/review:

```powershell
python .\code_assistant.py index "C:\Projects\my-app"
```

Kết quả thành công có dạng `Indexed N code chunks ...`. Có thể index lại sau
khi đổi code để cập nhật RAG:

```powershell
python .\code_assistant.py index "C:\Projects\my-app"
```

Index mặc định được tạo ở thư mục làm việc hiện tại:
`.\.code_assistant\index.sqlite3`. Mỗi lần index, các chunk cũ trong database
đó bị thay thế. **Dùng một database riêng cho mỗi repository**; nếu index repo
khác vào cùng database, index repo trước sẽ bị ghi đè.

File được nhận diện theo phần mở rộng thông dụng như `.py`, `.js`, `.ts`, `.java`,
`.go`, `.rs`, `.md`, `.json`, `.yaml`, `.sql`, v.v. Bỏ qua `.git`, `node_modules`,
virtualenv, build artifacts, file trên 1 MB, file nhị phân/không đọc được và các
đuôi/tên file secret như `.env`, `.pem`, `.key`. Danh sách chính xác nằm trong
`SUPPORTED_SUFFIXES`, `SKIP_DIRS` và `SKIP_SUFFIXES` trong `code_assistant.py`.

## 4. Sinh code hoặc hỏi về repository

Sau khi index, mô tả một việc cụ thể:

```powershell
python .\code_assistant.py generate "Tìm nơi kiểm tra dữ liệu đầu vào khi tạo tài khoản. Đề xuất cách từ chối email không hợp lệ và nêu test cần thêm."
```

Ví dụ khác:

```powershell
python .\code_assistant.py generate "Giải thích luồng đăng nhập dựa trên code trong repository; nêu file và symbol liên quan."
python .\code_assistant.py generate "Đề xuất unified diff để xử lý trường hợp danh sách rỗng trong hàm calculate_total."
```

Kết quả được in ra console. Model chỉ thấy tối đa 5 chunk được tìm phù hợp,
không tự đọc toàn bộ repo, nên kết quả có thể thiếu ngữ cảnh. Nếu không tìm đúng
code, index lại và đưa tên file, symbol, API hoặc hành vi cụ thể vào yêu cầu.
Xem xét gợi ý, tự sửa code, xem `git diff`, rồi chạy test/linter.

## 5. Review thay đổi

### Thay đổi trong working tree so với `HEAD`

Chạy từ bất kỳ thư mục nào nhưng chỉ định repo rõ ràng:

```powershell
python .\code_assistant.py review --repo "C:\Projects\my-app"
```

Không có `--repo` thì công cụ dùng thư mục PowerShell hiện tại. Lệnh này xem
các thay đổi tracked đã staged và chưa staged so với `HEAD`. File untracked
không có trong `git diff`; thêm file vào Git index trước nếu muốn đưa nó vào
review:

```powershell
git -C "C:\Projects\my-app" add src\new_file.py
python .\code_assistant.py review --repo "C:\Projects\my-app"
```

`git add` chỉ stage file; nó không commit.

### So sánh một base đã commit với `HEAD`

```powershell
python .\code_assistant.py review --repo "C:\Projects\my-app" --base main
```

`--base main` tương đương so sánh `main...HEAD`: nó review commit trên nhánh hiện
tại so với base, không bao gồm thay đổi chưa commit trong working tree. Nếu muốn
review working-tree diff, dùng lệnh không có `--base`.

### Review patch từ file

```powershell
git -C "C:\Projects\my-app" diff HEAD | Set-Content -Encoding utf8 "C:\Temp\change.diff"
python .\code_assistant.py review --diff-file "C:\Temp\change.diff"
```

`review` cần RAG index có sẵn. Diff có giới hạn 60.000 ký tự; nếu lớn hơn, chia
review theo commit hoặc tạo patch nhỏ hơn. Diff gửi cho LLM gồm toàn bộ patch;
truy vấn RAG được tạo từ tối đa 8.000 ký tự đầu của diff.

## 6. Các tuỳ chọn

Xem trợ giúp:

```powershell
python .\code_assistant.py --help
python .\code_assistant.py index --help
python .\code_assistant.py review --help
```

Tuỳ chọn model, host và database phải đặt **trước** subcommand:

```powershell
python .\code_assistant.py --model deepseek-coder:1.3b --embed-model bge-m3 --db "C:\Indexes\my-app.sqlite3" index "C:\Projects\my-app"
python .\code_assistant.py --db "C:\Indexes\my-app.sqlite3" generate "Giải thích hàm xử lý request."
python .\code_assistant.py --db "C:\Indexes\my-app.sqlite3" review --repo "C:\Projects\my-app"
```

Có thể đặt cấu hình cho phiên PowerShell hiện tại bằng biến môi trường:

```powershell
$env:CODE_MODEL = "deepseek-coder:1.3b"
$env:EMBED_MODEL = "bge-m3"
$env:OLLAMA_HOST = "http://localhost:11434"
$env:CODE_ASSISTANT_DB = "C:\Indexes\my-app.sqlite3"
```

Biến môi trường được đọc khi bắt đầu mỗi lệnh. Nếu đổi embedding model, cần
index lại database bằng chính model mới trước khi chạy `generate`/`review`.
Đừng dùng chung database cho nhiều repo vì mỗi lần index sẽ thay toàn bộ chunk.

## 7. Sửa lỗi thường gặp

- **`ollama` không được nhận diện:** mở terminal mới sau khi cài; kiểm tra Ollama
  đã cài, PATH đã cập nhật và Ollama app đang mở.
- **Không kết nối được `localhost:11434`:** khởi động Ollama. Nếu host khác,
  đặt `$env:OLLAMA_HOST` hoặc dùng `--host` trước subcommand.
- **Model không tồn tại:** chạy `ollama list`; nếu thiếu model thì
  `ollama pull deepseek-coder:1.3b` và `ollama pull bge-m3`.
- **`RAG index not found`:** chạy `index` trước; kiểm tra thư mục hiện tại và
  giá trị `--db`/`CODE_ASSISTANT_DB` có giống nhau giữa các lệnh không.
- **Báo index dùng embedding model khác:** dùng đúng model đã index hoặc index
  lại bằng embedding model hiện tại.
- **`No supported, readable source files found`:** kiểm tra đúng repo path và
  bảo đảm repository có các đuôi file được hỗ trợ.
- **`Diff is empty`:** repo không có thay đổi tracked so với mốc đang so sánh;
  nhớ file untracked không tự được đưa vào diff.
- **Review/gợi ý không chính xác:** đây là hạn chế của model nhỏ và retrieval.
  Nêu cụ thể file/symbol, index lại, review diff nhỏ hơn, rồi xác minh thủ công.
- **Chạy chậm/thiếu RAM:** máy cấu hình này có khoảng 5.7 GB RAM; đóng ứng dụng
  nặng khác. Model 1.3B được chọn để nhẹ hơn nhưng chất lượng thấp hơn model lớn.

## 8. Quyền riêng tư và an toàn

Model inference và embedding mặc định đi tới Ollama local, nhưng hãy tự xác minh
host nếu đã đổi cấu hình. Index không chứa nội dung secret được lọc theo tên/đuôi,
nhưng đây không phải bộ lọc hoàn hảo: kiểm tra repository trước khi index. Không
đưa credentials vào prompt. Coi đầu ra model là gợi ý không đáng tin cậy; không
thực thi lệnh hoặc áp dụng patch mà chưa xem xét.

Trước khi merge vẫn cần review của người có trách nhiệm, test, formatter và static
analysis của dự án.
