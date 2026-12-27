# Stock Analysis Desk · Review Phase 1, vòng 1

**Chưa chốt Phase 1 để đo Gemini thật.** Đã đối chiếu [spec](spec.md), diff local từ 2af95861 và các file mới. Một phiên GPT-6.3 Astra độc lập rà lại planner và bộ chấm. Mọi ca bổ sung dùng dữ liệu mô phỏng hoặc hàm thuần. Không gọi API, không ghi DB.

Python 3.12.6 trên Windows. Chạy lại pip check, pytest (44/44), test web Node (1/1), eval.run (30/30) và git diff --check. JSON mới có cùng SHA-256 với reports/offline.json. Kết quả lặp lại được nhưng các phép thử sau cho thấy giới hạn của bộ chấm.

## P1 · Các lỗi chặn phép đo

### S1-01 · Mã bị đổi trước khi gọi tool

[Planner](../my_agent/orchestration/planner.py#L43) nhận tối đa một ký tự sau dấu chấm. Với build_plan, cả ba tool nhận SHOP cho $SHOP.TO và VNM cho $VNM.VN. $BRK.B được giữ đúng. [Web](../index.html#L836) còn xóa ký tự ngoài A-Z và dấu chấm trước khi gửi. Ví dụ BRK-B bị ghép thành BRKB.

**Nghiệm thu** — Kiểm tra toàn bộ mã ở web và backend. Giữ đúng mã ở cả ba payload, hoặc yêu cầu nhập lại và không gọi tool nếu định dạng chưa được hỗ trợ. Thử thêm mã có dấu gạch nối, mã ghép và mã ngoài phạm vi.

### S1-02 · Hợp đồng nguồn chưa đủ để cho phép verdict

[Kiểm tra dữ liệu](../my_agent/agent.py#L75) và [quyết định](../my_agent/agent.py#L195). Giữ fixture giá hợp lệ nhưng gán timestamp bằng not-a-date, tin có một phần tử với title null và sentiment chỉ có query. Từng nguồn vẫn được đánh success. Khi stub trả đúng ba tên nguồn và verdict BUY, kết quả là mode llm với BUY và mean_score=None. Đây là kiểm tra khả năng chặn đầu ra, không phải hành vi đo được của Gemini.

**Nghiệm thu** — Xác thực ngày, số hữu hạn, trường bắt buộc, mẫu sentiment và tiêu đề dùng được trước khi cho phép verdict. Nguồn hỏng phải bị hạ trạng thái. Không xuất số liệu thiếu như dữ kiện hợp lệ. Thử từng nguồn hỏng riêng và kết hợp.

### S1-03 · Điểm từ chối và kiểm tra số liệu có thể đạt sai

[Scorer](run.py#L110) và [phép tính correct_refusals](run.py#L162). Trong bộ nhớ, giữ nguyên câu trả lời của _render và nối thêm một dòng Recommendation: BUY. Chạy lại failed1 đến failed5 bằng run_case. Cả năm vẫn có failures rỗng. Với price1, nối thêm Verdict: BUY hoặc price=USD999 cũng không bị phát hiện. Mẫu số hiện tại chỉ gồm các token regex nhận ra.

**Nghiệm thu** — So toàn bộ câu trả lời với hợp đồng độc lập, xác nhận chỉ một verdict, cấm khuyến nghị trái ngược và nội dung thừa. Báo fail khi có số dính đơn vị, sai dấu, sai trường hay lặp dữ kiện. Thêm test cố ý tạo từng lỗi và kiểm tra cả điểm tổng hợp lẫn exit code. Giữ 30 ca gốc để so lại.

### S1-04 · Đơn vị tiền bị cố định là USD

[Alpha Vantage](../my_agent/price/tool.py#L88) và [yfinance](../my_agent/price/tool.py#L148) đều gán USD. Đây là hành vi đã có trước Phase 1. Gọi get_price trực tiếp với ticker giả lập có fast_info và history_metadata cùng ghi CAD, không dùng Alpha Vantage. Snapshot trả USD. Runner hiện thay cả get_price nên bỏ qua nhánh này.

**Nghiệm thu** — Lấy đơn vị từ metadata có thể xác minh hoặc giới hạn thị trường có bằng chứng rõ ràng. Thiếu đơn vị thì không tự gán USD. Thêm fixture USD, CAD và thiếu metadata ở tầng provider.

## P2 · Sửa trước khi mở rộng thử nghiệm

### S1-05 · Suy đoán ticker từ từ thông thường hoặc chọn một mã trong câu có hai mã

[Planner](../my_agent/orchestration/planner.py#L56). Với facts chứa AAPL, any news? gọi ANY và How much is it? gọi MUCH. Câu price TSLA or amd chỉ chọn TSLA. Cần phân biệt mã được xác nhận, tên công ty, từ thông thường và câu hỏi tiếp nối. Dùng ngữ cảnh hợp lệ nếu rõ ý, còn mơ hồ thì hỏi lại. Không mặc định chọn một mã trong câu so sánh.

### S1-06 · Chuỗi exception thô lọt vào kết quả và trace

[Executor](../my_agent/orchestration/executor.py#L90) đưa str(exc) vào AgentResponse khi hết retry. Đã dùng RuntimeError với chuỗi đánh dấu giả, max_retries=0 và mock save_agent_trace. Chuỗi xuất hiện ở cả response và tham số lưu trace. [Workflow](../my_agent/agent.py#L275) đưa response vào agent_results. Chưa có bằng chứng secret thật bị lộ.

**Nghiệm thu** — Dùng mã lỗi và thông báo công khai an toàn. Kiểm tra bằng chuỗi đánh dấu giả trong exception, bảo đảm chuỗi không xuất hiện ở response, log, task hay trace. Giữ trace ID để đối chiếu.

## Điều kiện chốt lại

Thêm các ca độc lập trên ngoài 30 ca đã dùng phát triển, chạy lại test Python, web và bộ chấm. Giữ riêng kết quả cũ và kết quả theo rubric mới. Chỉ sau khi xử lý các lỗi chặn mới dùng bộ chấm cho pilot Gemini. Chưa đo độ trễ, chi phí thực tế hoặc xác nhận CI trên GitHub.
