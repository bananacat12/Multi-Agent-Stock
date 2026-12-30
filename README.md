# Hệ thống Tư vấn Chứng khoán - Điều phối Định sẵn (Deterministic Orchestration) & Tổng hợp LLM (LLM Synthesis)

Live Demo: https://bananacat12.github.io/Multi-Agent-Stock/

## Preview
![Stock Analysis Desk](./assets/screenshot.png)

![Python](https://img.shields.io/badge/python-3.11-blue)
[Kiểm thử offline](eval/results.md) · [Workflow CI](.github/workflows/offline.yml)

Stock Analysis Desk điều phối các nguồn giá, tin tức và cảm xúc theo câu hỏi. Có thể chạy bộ kiểm thử offline từ thư mục gốc mà không cần API key hoặc PostgreSQL. Xem [30 kịch bản và kết quả](eval/results.md).

Demo URL: https://mutli-agent-stock.onrender.com

## Web Interface

1. Open the live demo: https://bananacat12.github.io/Multi-Agent-Stock/
2. Enter a stock ticker (e.g. `AAPL`, `TSLA`, `NVDA`, `BRK.B`) or click a quick-ticker chip.
3. Click `Analyze` and wait for the multi-agent result (no API key required on the public demo).

## Architecture

```text
Client / A2A / MCP
        |
        v
FastAPI A2A Server ---- MCP FastMCP Server
        |
        v
Root Workflow
        |
        v
Planner -> AgentRequest contracts -> Parallel Executor
        |                         |          |
        v                         v          v
  Price Tool                 News Tool   Reddit Sentiment Tool
        \______________________|__________/
                               v
                      Task + Trace Store
                         PostgreSQL
```

### Chi tiết Kiến trúc Hệ thống

Hệ thống được thiết kế theo các nguyên tắc kiến trúc hiện đại nhằm đảm bảo độ tin cậy và hiệu năng cao nhất:

1. **Mô hình "Sweet Spot" (Tools-as-Agents với Centralized Orchestrator)**:
   - Thay vì xây dựng các Agent tự do giao tiếp và tự đưa ra quyết định luồng (dễ dẫn đến lặp vô hạn hoặc sai lệch luồng), hệ thống sử dụng một **Centralized Orchestrator** (Bộ điều phối trung tâm) để quản lý luồng chạy xác định (Deterministic Workflow).
   - Các Agent đóng vai trò là các "Tool-based Agents" được kích hoạt và kiểm soát rõ ràng bởi Orchestrator.

2. **Vai trò của các Sub-agents (Price, News, Sentiment) - Tool Wrappers bằng Code thuần**:
   - Các Sub-agents thực chất là các hàm bọc code thuần (Tool Wrappers) thực hiện các tác vụ chuyên biệt (truy vấn giá Alpha Vantage/yfinance, thu thập tin tức từ NewsAPI, phân tích Sentiment từ Reddit kèm fallback sang tiêu đề Yahoo Finance & financial lexicon cục bộ khi Reddit chặn IP cloud).
   - Chúng được thực thi hoàn toàn **song song** thông qua cơ chế bất đồng bộ `asyncio.gather()` của Python để tối ưu hóa hiệu năng.
   - Executor phân biệt nguồn trả lỗi, dữ liệu một phần và kết quả đầy đủ. Khi yêu cầu mơ hồ, ứng dụng hỏi lại mã thay vì gọi tool.

3. **Tổng hợp kết quả**
   - Trong workflow A2A, Gemini chọn verdict và thứ tự các nguồn bằng JSON. Ứng dụng xác thực tên nguồn, dựng nội dung từ tool và hiển thị ngày của báo giá. Kết quả vẫn phụ thuộc vào độ chính xác của dữ liệu nguồn và cách mô hình diễn giải chúng.
   - Khi thiếu nguồn, thiếu key hoặc phản hồi sai cấu trúc, hệ thống hiển thị dữ liệu còn dùng được với verdict INSUFFICIENT DATA. Trạng thái tác vụ phản ánh việc thực thi tool. Các trường `synthesis.mode`, `synthesis.reason` và `synthesis.latency_ms` mô tả riêng bước tổng hợp.

## Tech Stack

- Python 3.11
- FastAPI + Uvicorn
- Google ADK agent definitions
- MCP FastMCP
- PostgreSQL (Neon) + SQLAlchemy
- Pydantic contracts
- Alpha Vantage (fallback yfinance), NewsAPI, Reddit (fallback Yahoo Finance headlines + local lexicon)
- Pytest

## Local Development

Copy environment placeholders:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set at least:

```env
AGENT_API_KEY=<liên hệ để lấy API key>
NEWS_API_KEY=<liên hệ để lấy API key>
GOOGLE_API_KEY=<liên hệ để lấy API key>
ALPHAVANTAGE_API_KEY=<liên hệ để lấy API key>
```

The Compose file treats `.env` as optional so configuration can be parsed before secrets are created, but real runs should set the values above.

Run with Docker Compose from this repository root:

```powershell
docker compose up --build
```

Check health:

```powershell
curl http://localhost:8000/health
```

Call A2A:

```powershell
curl -X POST http://localhost:8000/tasks `
  -H "Content-Type: application/json" `
  -H "X-API-Key: <liên hệ để lấy API key>" `
  -d "{\"sessionId\":\"demo\",\"message\":{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"text\":\"Analyze TSLA\"}]}}"
```

## MCP

MCP is included as a separate entrypoint. Run stdio locally:

```powershell
python -m my_agent.mcp_server
```

Run MCP streamable HTTP as a separate service:

```powershell
$env:MCP_TRANSPORT="streamable-http"
$env:MCP_PORT="8001"
python -m my_agent.mcp_server
```

MCP tools require the `api_key` argument when `AGENT_API_KEY` is set.

## Render Deploy

1. Push this repository to GitHub.
2. Go to Render -> New -> Web Service -> Deploy from GitHub.
3. Select the repository.
4. Add a Render PostgreSQL service.
5. Set environment variables on the app service:

```env
DB_URL=<Render Postgres SQLAlchemy URL>
AGENT_API_KEY=<liên hệ để lấy API key>
NEWS_API_KEY=<liên hệ để lấy API key>
GOOGLE_API_KEY=<liên hệ để lấy API key>
ALPHAVANTAGE_API_KEY=<liên hệ để lấy API key>
GOOGLE_GENAI_USE_VERTEXAI=0
ROOT_SYNTHESIS_MODEL=gemini-2.5-flash
A2A_ENABLE_PUSH=0
A2A_PUBLIC_URL=https://mutli-agent-stock.onrender.com
RATE_LIMIT_REQUESTS=60
RATE_LIMIT_WINDOW_SECONDS=60
```

6. Deploy and check `/health`.

If Render gives a PostgreSQL URL in `postgresql://...` format, use SQLAlchemy's PostgreSQL driver format if needed:

```text
postgresql+psycopg2://USER:PASSWORD@HOST:PORT/DATABASE
```

## Tests

Chạy từ thư mục gốc với Python 3.12 và Node.js 20 trở lên.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r my_agent/requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
node --test eval/web.test.cjs
.\.venv\Scripts\python.exe -m eval.run --out reports/offline-v2.json
```

Bộ đánh giá dùng dữ liệu mô phỏng. Xem [phạm vi và cách đọc chỉ số](eval/results.md). Bộ test MCP sử dụng FastMCP thuộc MCP SDK 1.x.
