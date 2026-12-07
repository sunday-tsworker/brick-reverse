# Cài đặt môi trường Brick Reverse AI (macOS và Windows)

Tài liệu cho máy mới. Cấu trúc dự án: [`PROJECT_STRUCTURE.md`](./PROJECT_STRUCTURE.md). Vòng dev/test: [`DEV_WORKFLOW.md`](./DEV_WORKFLOW.md).

**Mức xác minh:**
- macOS: các lệnh đánh dấu ✅ đã chạy trên máy gốc (MacBook Apple Silicon arm64, macOS 15.7.9) ngày 2026-12-04. Các lệnh không đánh dấu chưa chạy lại từ đầu trên máy sạch.
- Windows: **chưa xác minh trên máy Windows thật.** Phần này viết từ code và tài liệu của các package.

## 1. Yêu cầu phần cứng và hệ điều hành

| Hạng mục | Tối thiểu | Khuyến nghị |
|---|---|---|
| macOS | Apple Silicon (M1 trở lên), macOS 14+ | Máy gốc: arm64, macOS 15.7.9 |
| Windows | Windows 10/11 64-bit | GPU NVIDIA có CUDA (≥ 6 GB VRAM), hoặc chạy CPU (chậm hơn nhiều) |
| RAM | 16 GB | 32 GB. Máy gốc có 16 GB và từng bị swap ~10,5 GB khi chạy song song nhiều việc; khi đó một bước segmentation lên 80-146 s thay vì ~10 s. |
| Đĩa trống | ~8 GB | ≥ 15 GB (Windows CUDA: venv lớn hơn) |

Dung lượng đo trên máy gốc (`du -sh`):

| Thành phần | Kích thước |
|---|---|
| `.venv` (torch bản macOS) | 1,4 GB (Windows CUDA thường 4-6 GB) |
| `frontend/node_modules` | 500 MB |
| `frontend/public/ldraw` (thư viện LDraw, zip tải về 137 MB) | 617 MB |
| `~/.cache/huggingface` (TripoSR 1,6 GB, CLIPSeg 575 MB, SlimSAM 107 MB, DINOv2-small 84 MB) | 2,3 GB |
| `~/.rembg/models` (chỉ cần `u2netp` 4,4 MB; máy gốc còn giữ bria-rmbg 977 MB, u2net 168 MB, silueta 42 MB) | 1,2 GB |
| `~/.cache/brick-reverse-ai` (index DINOv2, cache Rebrickable, Brickognize, stage cache) | 55 MB |

## 2. Phần mềm cần có

| Phần mềm | Phiên bản dùng trên máy gốc | Ghi chú |
|---|---|---|
| Python | **3.13.3** (Homebrew `python@3.13`, xem `.venv/pyvenv.cfg`) ✅ | rembg và torch yêu cầu ≥ 3.11. Dùng 3.13 để khớp. |
| Node.js | **v22.23.5**, npm 10.9.9 ✅ | Next.js 16.4.6 yêu cầu `node >= 20.9.0`. `package.json` không khai báo `engines`. Trên máy gốc Node nằm ở `$HOME/.local/node/bin` (cài tay, không qua Homebrew). |
| git | 2.39.5 | Tuỳ chọn |
| Windows | Python 3.13 64-bit từ python.org (có `py` launcher), Node.js 22 LTS từ nodejs.org | Microsoft C++ Build Tools: chỉ cài khi pip báo `Microsoft Visual C++ 14.0 or greater is required` (các phụ thuộc chính đều có wheel cho Windows) |

Phiên bản package Python đang chạy trên máy gốc (đã qua `pip check` ✅, "No broken requirements found"): torch 2.15.0, transformers 5.25.1, huggingface_hub 2.5.0, onnxruntime 1.32.0, rembg 2.0.88, numpy 2.5.5, scipy 1.18.1, scikit-image 0.26.0, trimesh 5.2.2, fastapi 0.165.0, uvicorn 0.55.0, pytest 9.2.0, pytest-xdist 3.8.0, pytest-testmon 2.4.1. `requirements.txt` chỉ ghi cận dưới (`>=`), nên máy mới có thể nhận bản mới hơn.

## 3. Chép mã nguồn sang máy mới

Dự án hiện không phải git repo. Chép cả thư mục, **trừ** `.venv/`, `frontend/node_modules/`, `frontend/.next/`, `__pycache__/` (các thư mục này phụ thuộc OS, phải tạo lại).

Nên chép kèm:
- `tests/fixtures/` (gồm file `.glb`). Nếu chuyển qua git: `.gitignore` đã có ngoại lệ `!tests/fixtures/**/*.glb` nên GLB trong `tests/fixtures/` được commit; GLB ở nơi khác vẫn bị bỏ qua.
- Tuỳ chọn: `~/.cache/brick-reverse-ai/` từ máy cũ sang cùng vị trí ở máy mới (Windows: `%USERPROFILE%\.cache\brick-reverse-ai\`). Như vậy không cần dựng lại index DINOv2 (134-171 s) và không cần gọi lại Rebrickable (101 request).
- Không chép `.env` qua kênh không an toàn (chứa API key). Tạo lại từ mẫu ở bước 7.

## 4. Cài Python và thư viện

### macOS (zsh/bash)

```bash
cd /đường/dẫn/brick-reverse-ai

# Python 3.13 (nếu chưa có)
brew install python@3.13

# Tạo venv
/opt/homebrew/opt/python@3.13/bin/python3.13 -m venv .venv
.venv/bin/python --version            # ✅ Python 3.13.3 trên máy gốc
.venv/bin/python -m pip install --upgrade pip

# torch bản mặc định cho macOS arm64 đã có MPS
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip check                   # ✅

# Kiểm tra MPS và provider onnxruntime
.venv/bin/python -c "import torch, onnxruntime as o; print(torch.__version__, 'mps', torch.backends.mps.is_available(), 'cuda', torch.cuda.is_available(), o.get_available_providers())"
# ✅ máy gốc: 2.15.0 mps True cuda False ['CoreMLExecutionProvider', 'AzureExecutionProvider', 'CPUExecutionProvider']
```

### Windows (PowerShell)

```powershell
cd C:\path\to\brick-reverse-ai

# Cho phép chạy script kích hoạt venv (một lần cho user hiện tại)
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# Tạo venv bằng py launcher (dùng "py", không dùng "python" vì "python" có thể mở Microsoft Store)
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
```

Cài PyTorch **trước** `requirements.txt`, chọn đúng một trong hai:

```powershell
# (a) GPU NVIDIA: lấy lệnh chính xác ở https://pytorch.org/get-started/locally/
#     chọn Windows + Pip + CUDA khớp driver (xem "CUDA Version" trong nvidia-smi).
#     Ví dụ (thay cu128 bằng tag pytorch.org đưa ra):
nvidia-smi
pip install torch --index-url https://download.pytorch.org/whl/cu128

# (b) Chỉ CPU
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Sau đó:

```powershell
pip install -r requirements.txt        # torch đã có nên pip giữ bản CUDA/CPU vừa cài
pip install -r requirements-dev.txt
pip check
python -c "import torch, onnxruntime as o; print(torch.__version__, 'cuda', torch.cuda.is_available(), o.get_available_providers())"
```

Nếu `torch.cuda.is_available()` là `False` trên máy có GPU, bạn đã cài nhầm bản CPU: `pip uninstall -y torch` rồi cài lại bằng lệnh (a).

### Device được chọn thế nào

| Thành phần | Cách chọn trong code | Ép device |
|---|---|---|
| TripoSR (`mesh_generator._select_local_device`) | `mps` → `cuda` → `cpu` | `LOCAL_3D_DEVICE=cpu\|cuda\|mps` chỉ là ghi đè. Giá trị sai hoặc backend không có thì in cảnh báo rồi tự chọn như trên |
| DINOv2, SlimSAM (`visual_matcher._select_device`) | `mps` → `cuda` → `cpu` | Không có biến riêng |
| CLIPSeg (`part_segmenter._select_clipseg_device`) | `mps` → `cuda` → `cpu` | `CLIPSEG_DEVICE=mps\|cuda\|cpu` |
| rembg (onnxruntime) | rembg tự chọn CUDA (nếu cài `onnxruntime-gpu`), ROCm, OpenVINO, còn lại CPU. Không tự dùng CoreML. | Không có biến trong dự án |

### onnxruntime cho rembg

- Giữ `onnxruntime` bản CPU trên cả hai OS. Model mặc định `u2netp` chỉ tốn ~0,2 s/ảnh trên CPU.
- macOS: **không** ép `CoreMLExecutionProvider`. Provider này từng bị treo trên máy gốc; rembg hiện dùng CPU nên không bị ảnh hưởng.
- Windows GPU (không bắt buộc): `pip uninstall -y onnxruntime; pip install onnxruntime-gpu`. Bản GPU cần CUDA/cuDNN khớp phiên bản onnxruntime, nên chỉ đáng làm khi dùng `BRICK_REMBG_MODEL=bria-rmbg`.

### Marching cubes

TripoSR cần `torchmcubes`. Dự án không cài gói này mà dùng shim bằng `skimage.measure.marching_cubes` (`mesh_generator._install_torchmcubes_shim`). Không cần compiler hay CUDA toolkit cho bước này trên cả hai OS.

## 5. Thư viện LDraw

`frontend/public/ldraw/` không nằm trong git (`.gitignore`) và nặng 617 MB. Nếu chép thư mục dự án từ máy cũ thì đã có sẵn. Nếu chưa có, tải bản complete chính thức (zip 137 MB, thư mục gốc trong zip là `ldraw/`) và giải nén vào `frontend/public/`:

macOS:
```bash
curl -L -o /tmp/ldraw_complete.zip https://library.ldraw.org/library/updates/complete.zip   # ✅ URL trả 200, 137 MB
unzip -q -o /tmp/ldraw_complete.zip -d frontend/public/
ls frontend/public/ldraw/LDConfig.ldr
find frontend/public/ldraw/parts -maxdepth 1 -name "*.dat" | wc -l     # ✅ máy gốc: 25235
```

Windows:
```powershell
Invoke-WebRequest -Uri https://library.ldraw.org/library/updates/complete.zip -OutFile $env:TEMP\ldraw_complete.zip
# tar có sẵn trên Windows 10/11 và nhanh hơn Expand-Archive với ~38.000 file
tar -xf $env:TEMP\ldraw_complete.zip -C frontend\public
Test-Path frontend\public\ldraw\LDConfig.ldr
(Get-ChildItem frontend\public\ldraw\parts -Filter *.dat).Count
```

Kết quả đúng: `frontend/public/ldraw/LDConfig.ldr`, `frontend/public/ldraw/parts/*.dat`, `frontend/public/ldraw/p/`. Engine (`engine/ldraw_catalog.py`) và viewer (`/ldraw/`) đều đọc từ đây. Đường dẫn trong thư viện ngắn, nhưng Windows Defender quét ~38.000 file có thể làm giải nén chậm.

## 6. Frontend

macOS:
```bash
export PATH="$HOME/.local/node/bin:$PATH"   # chỉ cần nếu Node cài kiểu máy gốc; dùng Homebrew/nvm thì bỏ dòng này
node --version                              # ✅ v22.23.5
cd frontend
npm ci                                      # dùng package-lock.json; npm install nếu muốn cập nhật lock
./node_modules/.bin/next --version          # ✅ Next.js v16.4.6
./node_modules/.bin/tsc --noEmit -p .       # ✅ không lỗi
```

Windows:
```powershell
node --version
cd frontend
npm ci
npx next --version
```

Backend chỉ cho phép CORS từ `http://localhost:3000`. Mở frontend bằng `localhost`, không dùng `127.0.0.1`. Đổi URL backend bằng `NEXT_PUBLIC_API_URL` (mặc định `http://localhost:8000`).

## 7. Tạo file .env

Mẫu có sẵn ở [`.env.example`](./.env.example) (chỉ placeholder):

```bash
cp .env.example .env            # macOS
```
```powershell
Copy-Item .env.example .env     # Windows
```

Nội dung mẫu:

```dotenv
# Chế độ chạy
MOCK_MODE=false                 # true: khối 3D giả, không cần model
AI_3D_PROVIDER=local            # local | tripo3d | replicate | huggingface | auto

# TripoSR local (bắt buộc có 2 khoá này: test test_env_names_match_local_triposr_settings kiểm tra)
LOCAL_3D_MC_RESOLUTION=256      # giảm (192, 128) khi thiếu RAM
LOCAL_3D_CHUNK_SIZE=8192
# LOCAL_3D_DEVICE=cpu           # tuỳ chọn, chỉ để ép device (mặc định tự chọn mps/cuda/cpu)
BRICK_REMBG_MODEL=u2netp        # u2netp | u2net | silueta | bria-rmbg

# Lần chạy đầu: cho phép tải DINOv2/SlimSAM/CLIPSeg, sau đó đặt false
ALLOW_REMOTE_VISION_MODELS=true
ALLOW_REMOTE_CLIPSEG=true
# CLIPSEG_DEVICE=cpu

# Provider cloud (tuỳ chọn)
# AI_3D_API_KEY=<your-tripo3d-or-replicate-key>
# HF_SPACE=tencent/Hunyuan3D-2mv
# HF_TOKEN=<your-hf-token>

# Nhận diện part
PART_POOL_PRIOR=1
REBRICKABLE_API_KEY=<your-key>  # chỉ cần cho scripts/build_rebrickable_cache.py
BRICK_USE_BRICKOGNIZE=false     # true = gửi crop ảnh lên dịch vụ ngoài

# Dev
BRICK_STAGE_CACHE=0
ENABLE_DEBUG_DUMP=true
```

- Backend nạp `.env` lúc khởi động với `override=False`: biến đặt trong shell thắng giá trị trong `.env`.
- Windows: lưu `.env` dạng UTF-8 và nên chỉ dùng ký tự ASCII trong comment (xem mục 11, rủi ro 2; code đọc `.env` trong test đã dùng UTF-8).
- Danh sách đầy đủ biến môi trường: `PROJECT_STRUCTURE.md` mục 7.

## 8. Lần chạy đầu: tải model và dựng cache

### 8.1 Model Hugging Face và rembg

DINOv2, SlimSAM và CLIPSeg chỉ được nạp từ cache cục bộ (`local_files_only=True`) trừ khi bật `ALLOW_REMOTE_VISION_MODELS` / `ALLOW_REMOTE_CLIPSEG`. Thiếu model và không bật cờ thì preload log cảnh báo và nhận diện part không chạy. TripoSR tự tải qua `hf_hub_download`.

Cách A: tải trước bằng một lệnh (✅ chạy trên máy gốc khi cache đã có, ~3 s, không tải thêm gì).

macOS:
```bash
.venv/bin/python -c "from huggingface_hub import hf_hub_download, snapshot_download; hf_hub_download('stabilityai/TripoSR','config.yaml'); hf_hub_download('stabilityai/TripoSR','model.ckpt'); [snapshot_download(m, allow_patterns=['*.json','*.safetensors','*.txt']) for m in ('facebook/dinov2-small','Zigeng/SlimSAM-uniform-50','CIDAS/clipseg-rd64-refined')]; print('ok')"
.venv/bin/python -c "import rembg; rembg.new_session('u2netp'); print('rembg ok')"   # ✅
```

Windows: cùng lệnh, thay `.venv/bin/python` bằng `python` (venv đã kích hoạt). Trong PowerShell giữ nguyên dấu nháy kép bao ngoài như trên.

Cách B: đặt `ALLOW_REMOTE_VISION_MODELS=true` và `ALLOW_REMOTE_CLIPSEG=true` trong `.env`, khởi động backend một lần và chờ preload xong.

Tổng tải ~2,4 GB (TripoSR 1,6 GB, CLIPSeg 575 MB, SlimSAM 107 MB, DINOv2 84 MB, u2netp 4,4 MB). Thời gian phụ thuộc mạng; với 100 Mbit/s khoảng 3-5 phút. Trên Windows, huggingface_hub cần Developer Mode để tạo symlink; nếu không có, nó chép file (tốn đĩa hơn) và in cảnh báo, có thể tắt bằng `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.

### 8.2 Index DINOv2 của pool part (một lần, ~134-171 s)

Backend tự dựng trong bước preload "DINOv2 LDraw index" lần khởi động đầu tiên (cần thư viện LDraw ở bước 5). Kết quả lưu ở `~/.cache/brick-reverse-ai/ldraw_dinov2_pool_*.npz`; các lần sau nạp trong 1-2 s. Request đầu tiên chờ preload xong.

Nên dựng prior Rebrickable (8.3) **trước** lần khởi động đầu, vì pool phụ thuộc prior (775 part không có prior, ~911 part có prior). Dựng prior sau thì index sẽ dựng lại thêm một lần.

### 8.3 Prior Rebrickable (tuỳ chọn, một lần, ~101 request ở 1 req/s, khoảng 2 phút)

Cần `REBRICKABLE_API_KEY` trong `.env` hoặc env. Script không in key.

```bash
.venv/bin/python scripts/build_rebrickable_cache.py                 # macOS
```
```powershell
python scripts\build_rebrickable_cache.py                            # Windows
```

Tham số mặc định: `--max-sets 100 --max-requests 380 --max-seconds 420`. Kết quả: `~/.cache/brick-reverse-ai/rebrickable/speed_champions_part_prior.json` và `part_id_map.json`. Chạy lại tốn 0 request nhờ cache. Bỏ qua bước này thì đặt `PART_POOL_PRIOR=0` hoặc để mặc định (prior rỗng, không lỗi).

## 9. Chạy dự án

### Smoke test không cần model (MOCK_MODE)

✅ Đã chạy trên máy gốc qua FastAPI TestClient: `/health` trả `{"status":"ok"}`, `/api/convert` trả 200, `X-Mock-Mode: true`, 2,6 s.

macOS:
```bash
MOCK_MODE=true ENABLE_DEBUG_DUMP=false .venv/bin/python - <<'EOF'
import io
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import app
c = TestClient(app)
print(c.get("/health").json())
buf = io.BytesIO(); Image.new("RGB", (256, 256), (250, 200, 0)).save(buf, "PNG")
r = c.post("/api/convert", files=[("images", ("a.png", buf.getvalue(), "image/png"))], data={"resolution": "16"})
print(r.status_code, r.headers.get("X-Mock-Mode"), r.json()["stats"])
EOF
```

Windows (PowerShell): lưu đoạn Python trên (không gồm dòng `<<'EOF'` / `EOF`) thành `smoke.py` ở gốc dự án, rồi:
```powershell
$env:MOCK_MODE="true"; $env:ENABLE_DEBUG_DUMP="false"
python smoke.py
Remove-Item Env:MOCK_MODE, Env:ENABLE_DEBUG_DUMP
```

### Backend

macOS:
```bash
.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000
# chỉ dùng trên máy mình: --host 127.0.0.1
```

Windows:
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --host 127.0.0.1 --port 8000
# Windows NVIDIA: TripoSR tự chọn cuda khi torch thấy GPU; không cần LOCAL_3D_DEVICE
```

Kiểm tra: mở `http://localhost:8000/health`. Lệnh uvicorn này chưa chạy lại trong lần xác minh 2026-12-04 (chỉ chạy qua TestClient).

### Frontend (terminal thứ hai)

```bash
cd frontend && npm run dev        # macOS và Windows; mở http://localhost:3000
```

### Test

| Mục đích | macOS | Windows |
|---|---|---|
| Nhanh | `.venv/bin/pytest -q -m "not slow" -n 3` ✅ 175 passed, 2 skipped, 41 s | `python -m pytest -q -m "not slow" -n 3` |
| Gia tăng | `.venv/bin/pytest -q --testmon` | `python -m pytest -q --testmon` |
| Đầy đủ | `.venv/bin/pytest -q` ✅ 186 passed, 2 skipped, 80 s | `python -m pytest -q` |

2 test skip là bình thường: chúng cần GLB trong `debug_runs/` đã bị xoá. Dùng `-n 3` thay cho `-n auto` khi RAM ≤ 16 GB.

### Eval pipeline thật

Cần model đã tải, `MOCK_MODE=false`, `AI_3D_PROVIDER=local`. Chưa chạy lại trong lần xác minh này.

```bash
.venv/bin/python scripts/eval_run.py                  # cold + warm, so với baseline
.venv/bin/python scripts/eval_run.py --engine-only    # dùng stage cache, ~7 s
.venv/bin/python scripts/eval_run.py --strict         # exit 1 khi chỉ số xấu đi
```
Windows: `python scripts\eval_run.py ...`. Kết quả: `eval_out/latest.json`. Máy khác (nhất là CPU/CUDA) cho mesh khác, nên số liệu có thể lệch baseline; chỉ `--update-baseline` khi đã hiểu vì sao lệch.

## 10. Lưu ý riêng cho Windows

- Kích hoạt venv: `.\.venv\Scripts\Activate.ps1` (cần `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`). Mọi lệnh `.venv/bin/X` trong tài liệu và docstring tương ứng `.venv\Scripts\X.exe`, hoặc gọi `X` sau khi kích hoạt.
- Dùng `py -3.13` để tạo venv. Sau khi kích hoạt venv thì dùng `python`.
- Đường dẫn: code dùng `pathlib`, chạy được với `\`. Trong PowerShell dùng `\` cho đường dẫn đối số; `eval_manifest.json` dùng `/` vẫn hợp lệ.
- Đặt biến tạm trong PowerShell: `$env:TEN="gia_tri"` (không dùng cú pháp `TEN=gia_tri lệnh` của bash).
- Mã hoá: nên đặt `PYTHONUTF8=1` (`setx PYTHONUTF8 1`, mở terminal mới) để `read_text()` không dùng cp1252.
- CRLF: không có script shell trong dự án. Python ghi `03_output.ldr` ở text mode nên trên Windows file có CRLF; LDraw chấp nhận. Nếu dùng git: `core.autocrlf=true` là đủ.
- Long path: thư viện LDraw không cần, nhưng nếu dự án nằm sâu thì `node_modules` có thể vượt 260 ký tự. Bật (PowerShell Admin): `New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`, và nếu dùng git: `git config --global core.longpaths true`. Đơn giản nhất là đặt dự án ở đường dẫn ngắn như `C:\dev\brick-reverse-ai`.
- MPS: các nhánh `mps` trong code đều có fallback. DINOv2/SlimSAM/CLIPSeg và TripoSR đều tự dùng `cuda` khi có (`LOCAL_3D_DEVICE` chỉ để ghi đè).
- Multiprocessing: code dự án chỉ dùng thread (`ThreadPoolExecutor`), không dùng `multiprocessing`, nên chế độ spawn của Windows không ảnh hưởng. pytest-xdist (`-n 3`) tạo process riêng và chạy được trên Windows.
- Thêm ngoại lệ Windows Defender cho thư mục dự án và `%USERPROFILE%\.cache` nếu quét làm chậm nạp model/thư viện.

## 11. Rủi ro tương thích Windows đã biết

Tìm bằng grep trong code. Các mục 1, 2, 3, 6, 8 đã được sửa trong code (chạy test trên macOS, **chưa thử trên Windows thật**). Các mục 4, 5, 7 chỉ là lưu ý, chưa sửa.

| # | Vị trí | Vấn đề | Cách tránh |
|---|---|---|---|
| 1 | `ai-pipeline/mesh_generator.py` (`_select_local_device`), dùng lại ở `backend/main.py` | **Đã sửa.** Thứ tự `LOCAL_3D_DEVICE` hợp lệ (cpu/cuda/mps) → `mps` → `cuda` → `cpu`. Test: `ai-pipeline/test_device_selection.py` | Không cần |
| 2 | `ai-pipeline/test_mesh_generator.py` (đọc `.env`) | **Đã sửa.** Đọc với `encoding='utf-8'` | Không cần |
| 3 | `brickognize_client.py`, `part_reference_pool.py`, `external_recognizer.py`, `scripts/eval_run.py`, `scripts/render_ldr.py`, `test_rebrickable.py`, `test_visual_matcher_pool.py` | **Đã sửa.** Các chỗ đọc/ghi text (`.env`, JSON, `.ldr`, `.dat`) đều có `encoding='utf-8'`; file nhị phân giữ nguyên | Không cần |
| 4 | `DEV_WORKFLOW.md`, `PROJECT_HANDOFF.md`, docstring `scripts/eval_run.py:5-12`, `scripts/build_rebrickable_cache.py:4` | Lệnh viết dạng `.venv/bin/...` | Dùng `.venv\Scripts\...` hoặc kích hoạt venv |
| 5 | `PROJECT_HANDOFF.md` (lệnh frontend) | `export PATH="$HOME/.local/node/bin:$PATH"` là đường dẫn Node riêng của máy gốc | Cài Node bình thường, bỏ dòng này |
| 6 | `stage_cache.py`, `mesh_generator.py`, `part_id_map.py`, `rebrickable_client.py` | **Đã sửa.** Dùng `replace_with_retry` trong `ai-pipeline/fs_utils.py` (thử lại tối đa 5 lần, nghỉ 0,1 s tăng dần, rồi ném lại lỗi). Test: `ai-pipeline/test_fs_utils.py` | Nếu vẫn lỗi: thêm ngoại lệ Defender |
| 7 | `backend/main.py:918` | CORS chỉ `http://localhost:3000` (không riêng Windows) | Mở frontend bằng `localhost:3000` |
| 8 | `.gitignore` | **Đã sửa.** Thêm `!tests/fixtures/` và `!tests/fixtures/**/*.glb` (kiểm tra bằng `git check-ignore` trong repo tạm) | Không cần |

Không tìm thấy đường dẫn `/tmp`, `/Users/...` hay `/opt/homebrew` cứng trong code Python (chỉ xuất hiện trong báo cáo `.agents/`). Cache dùng `~/.cache/...` qua `expanduser`/`Path.home()`, chạy được trên Windows (`C:\Users\<user>\.cache\...`).

## 12. Xử lý sự cố

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `address already in use` cổng 8000 | Backend cũ còn chạy | macOS: `lsof -nP -iTCP:8000 -sTCP:LISTEN` rồi `kill <PID>`. Windows: `netstat -ano \| findstr :8000` rồi `Stop-Process -Id <PID>`. Hoặc chạy `--port 8001` và đặt `NEXT_PUBLIC_API_URL=http://localhost:8001` cho frontend. |
| Hết RAM, swap, request rất chậm | TripoSR + DINOv2 + SlimSAM + CLIPSeg cùng nạp | Giảm `LOCAL_3D_MC_RESOLUTION` (192, 128), đóng ứng dụng khác, dùng `pytest -n 3` hoặc không `-n`, hoặc chuyển `AI_3D_PROVIDER=huggingface` / `tripo3d` |
| Request đầu chậm (20-60 s, lần đầu tiên có thể vài phút) | Chờ preload model; lần đầu còn tải model và dựng index DINOv2 134-171 s | Bình thường. Xem log preload. Đặt `BRICK_PRELOAD_WARMUP=true` để trả chi phí suy luận đầu tiên lúc khởi động. |
| Log "local_files_only" / không tìm thấy model DINOv2, SAM, CLIPSeg | Chưa tải model, cờ remote đang `false` | Làm bước 8.1 |
| rembg treo trên macOS | Ép CoreML provider | Không ép CoreML; để rembg dùng CPU (mặc định) |
| Cần chạy offline | | Sau khi tải đủ model: `HF_HUB_OFFLINE=1`, giữ `ALLOW_REMOTE_*=false`. `u2netp` phải có sẵn trong `~/.rembg/models` (hoặc `$U2NET_HOME`). |
| Viewer không hiện part / màu sai | Thiếu `frontend/public/ldraw/` hoặc `LDConfig.ldr` | Làm bước 5 |
| Frontend báo lỗi CORS | Mở bằng `127.0.0.1:3000` hoặc cổng khác | Dùng `http://localhost:3000` |
| `torch.cuda.is_available()` = False (Windows) | Cài bản torch CPU | Cài lại bằng index CUDA (bước 4) |
| `AI_3D_API_KEY environment variable is required` | `AI_3D_PROVIDER` trống/`auto` và không có key | Đặt `AI_3D_PROVIDER=local` |
