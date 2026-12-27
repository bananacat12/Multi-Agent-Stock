# Stock Analysis Desk · Kết luận review vòng 2

**GO sang Phase 2 với Gemini thật và dữ liệu tool mô phỏng.** GPT-6.3 Astra đã rà độc lập bản sửa và kiểm tra lại các ca phát hiện thêm. Không còn lỗi P1 hoặc P2 tái hiện được trong sáu finding đã xét ở phạm vi offline. Đây là quyết định chuyển sang phát triển pilot. Chưa đo Gemini thật hay xác nhận sẵn sàng production.

[Review vòng 1](review-phase1.md) · [Đặc tả](spec.md) · [Ca hồi quy mới](../my_agent/tests/test_phase1_regressions.py) · [Test web](web.test.cjs)

| Finding | Trạng thái và bằng chứng |
|---|---|
| S1-01 | Đóng. [Planner](../my_agent/orchestration/planner.py#L51) và [web](../index.html#L835) giữ SHOP.TO, VNM.VN, BRK.B và BRK-B. Mã ghép hoặc ngoài định dạng được yêu cầu nhập lại. Bảo toàn chuỗi mã chưa chứng minh provider có dữ liệu cho mã đó. |
| S1-02 | Đóng. [Kiểm tra nguồn](../my_agent/agent.py#L86) loại ngày lỗi hoặc tương lai, giá trị không hữu hạn, title bị xóa, thống kê thiếu mẫu, ghi chú chèn thêm verdict. [Sentim](../my_agent/sentiment/tool.py#L74) không coi JSON lỗi là mẫu trung tính hợp lệ. |
| S1-03 | Đóng cho hồi quy. [Mẫu kỳ vọng độc lập](run.py#L62) kiểm tra toàn bộ câu, đúng thứ tự nguồn của stub và không có khuyến nghị thừa. [Test cố tình làm sai](../my_agent/tests/test_phase1_regressions.py#L95) nối Recommendation: BUY vào 5 ca nguồn lỗi khiến điểm còn 25/30, từ chối đúng 5/10 và CLI thoát mã 1. Reviewer nối vào mọi ca và xác nhận còn 0/30, 0/10. |
| S1-04 | Đóng. [Đơn vị tiền](../my_agent/price/tool.py#L42) lấy từ OVERVIEW của Alpha Vantage khớp mã hoặc metadata yfinance. Thử USD, CAD, VND, mã không khớp, thiếu đơn vị, GBp. Không tự đổi đơn vị hoặc mặc định USD. Alpha Vantage có thêm một yêu cầu OVERVIEW khi có báo giá khớp. |
| S1-05 | Đóng. [Ngữ cảnh hội thoại](../my_agent/agent.py#L335) lưu mã đã xác định trước khi chạy tool. Kiểm tra cùng session từ AAPL sang TSLA lỗi rồi hỏi “any news?” vẫn lấy TSLA. Phiên khác không dùng chung fact. Có test MORE NEWS?, one-day price và price AAPL and 7203. |
| S1-06 | Đóng. [Executor](../my_agent/orchestration/executor.py#L90) dùng mã lỗi cố định. Không thấy chuỗi đánh dấu exception trong phản hồi, tham số lưu task, trace hay log của ca thử. Trace ID vẫn có. |

## Kết quả local

Windows, Python 3.12.6. 116/116 test pytest, 2/2 test Node.js, pip check và git diff --check đều qua. Bộ v2_exact_reply đạt 30/30, từ chối hoặc hỏi lại đúng 10/10, 108/108 đoạn dữ kiện và 111/111 số hoặc ngày trong mẫu khớp. File cases.csv giữ nguyên hash. Fixture sentiment có thêm số mẫu và số lần thành công. Không dùng điểm số v2 để suy ra mức cải thiện chất lượng mô hình so với v1.

Chạy lại từ thư mục gốc sau khi kích hoạt môi trường theo [README](../README.md#tests).

```powershell
python -B -m pytest -q
node --test eval/web.test.cjs
python -B -m eval.run --out reports/offline-v2.json
```

## Việc đầu tiên của Phase 2

Giữ bộ chấm v2 làm kiểm tra CI. Trước khi gọi Gemini, tạo bộ chấm riêng cho đầu ra thật, cho phép các hoán vị nguồn hợp lệ, kiểm tra schema, khả năng từ chối và đối chiếu verdict với nhãn độc lập. Không ép HOLD hoặc thứ tự đảo của stub. Dùng tập câu hỏi mới và dữ liệu tool cố định, lưu riêng tỷ lệ fallback, độ trễ và chi phí. Chưa chạy dịch vụ thật, PostgreSQL hay CI từ xa.
