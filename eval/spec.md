# Stock Analysis Desk · Hồi quy offline

Mốc gốc 2af95861. Chạy 30 ca cố định trong cases.csv qua handle_user_message_v2_async → planner → AgentExecutor → các runner → tổng hợp. Thay DB, HTTP/tool provider và Gemini bằng dữ liệu giả. Không gọi dịch vụ ngoài. Không tính số đo này là hiệu năng model, giá thị trường, chi phí hay độ trễ production.

- 5 ca mỗi nhóm giá, tin, nhiều tool, thiếu/mơ hồ ticker, thiếu một phần và hỏng toàn bộ. P là giá, N là tin, S là sentiment.
- Đo tập tool chính xác và ticker riêng, trạng thái từng tool và tác vụ, fallback theo lý do, tỷ lệ từ chối đúng khi không đủ nguồn, kiểm tra dữ kiện trên câu cuối. Với ticker không rõ, hỏi lại và không gọi tool. Với toàn bộ nguồn lỗi, không gọi LLM hoặc tự khuyến nghị.
- Đầu ra LLM dùng JSON gồm verdict và danh sách tên nguồn theo thứ tự ưu tiên. Chỉ nhận danh sách đúng đủ nguồn, không trùng, và verdict trong tập cho phép. Giá, đơn vị, thời điểm và tên mã do code dựng từ tool. Hỏng cấu trúc, chèn thêm dữ kiện, thiếu key hoặc lỗi LLM thì chuyển dự phòng. Kết quả thiếu một phần phải báo giới hạn.
- Xuất báo cáo từng ca, mẫu số và lý do thất bại. CI chạy pytest và lệnh tạo báo cáo có exit code khác 0 nếu còn ca sai. Không ghi key hoặc nội dung thật của người dùng vào báo cáo.

## Bổ sung sau vòng 2

- Giữ nguyên cases.csv. Các test phá vỡ hợp đồng đầu ra nằm riêng trong my_agent/tests/test_phase1_regressions.py. Scorer v2_exact_reply đối chiếu nguyên câu trả lời với mẫu độc lập cho từng fixture, bao gồm thứ tự được stub chỉ định, chỉ một verdict và không có văn bản thừa. Chỉ tính từ chối đúng khi toàn bộ ca đạt. Chỉ ghi nhận số liệu được hỗ trợ cho câu khớp đầy đủ.
- Phạm vi là hồi quy offline. Khi dùng Gemini thật cần chấm tính hợp lệ của verdict và tập nguồn, cho phép nhiều thứ tự nguồn. Đo chất lượng quyết định bằng nhãn độc lập. Không lấy verdict cố định trong stub làm đáp án cho Gemini.
