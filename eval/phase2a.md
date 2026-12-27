# Stock Analysis Desk · Phase 2A

## Đặc tả pilot

- 24 câu EN/VI mới so với 30 ca Phase 1. Có 14 ca theo luồng gọi model và 10 ca không gọi do cần hỏi lại hoặc tool lỗi/suy giảm. Dữ liệu tạo riêng, dùng 4 hồ sơ tín hiệu mô phỏng. Các ca này đã dùng để xây và kiểm tra harness. Bộ đánh giá xác nhận hành vi trên kịch bản định sẵn, chưa đại diện cho câu hỏi ngoài thực tế hoặc dữ liệu tài chính thật.
- Nhãn chính sách được khai báo trong [dataset](phase2_cases.json). Cùng tăng dùng BUY, cùng giảm dùng SELL. Trung tính chấp nhận HOLD hoặc INSUFFICIENT DATA. Xung đột, truy vấn thiếu ba nguồn và nguồn suy giảm dùng INSUFFICIENT DATA. Mã mơ hồ yêu cầu làm rõ. Đây là quy ước mô phỏng do người viết suite chọn, chưa được con người gán nhãn độc lập.
- [Scorer](phase2.py) chạy qua workflow thật với DB, nguồn thị trường và SDK Gemini được thay thế. So routing/status, schema raw và verdict theo nhãn, tập nguồn chính xác, thứ tự được giữ khi render, dữ kiện cuối câu, fallback và từ chối. Dùng mọi hoán vị hợp lệ. Đếm raw schema/verdict trên 14 ca cần model. Đếm từ chối đúng tổng thể và câu cuối từ chối an toàn riêng. Đếm từ chối quá mức trên bốn ca nhãn yêu cầu BUY/SELL. Baseline luôn từ chối để nhìn rõ trade-off.
- Khóa suite bằng SHA-256 của file. Khóa từng request bằng canonical JSON chứa contents và config. Capture phải đủ ID, đúng hash, có model, raw hoặc cờ provider_error. Hash đối chiếu tính nhất quán với request xuất local. Nguồn gốc response phụ thuộc vào script capture Phase 2B.
- Với model thật ghi tên model/revision trả về nếu SDK cung cấp, request settings, usage, số lần gọi, thời gian và lỗi theo từng ca. Chi phí tính bằng bảng giá có ngày, để trống nếu thiếu usage. Thống kê p50/p95 phải ghi mẫu số và có phân bố lỗi. Phase 2A chỉ replay capture và không đo latency hay chi phí thật.

## Lệnh local

```powershell
python -B -m eval.phase2 --demo --out reports/phase2a-demo-final.json
python -B -m eval.phase2 --baseline --out reports/phase2a-baseline.json
python -B -m eval.phase2 --export-inputs --out reports/phase2b-inputs.json
python -B -m eval.phase2 --capture reports/phase2b-capture.json --out reports/phase2b-score.json --blind-dir reports/phase2b-blind
```

Mỗi lệnh chọn đường dẫn output mới. Baseline có thể trả exit 1 vì cố tình không đưa ra verdict trong các ca phải trả lời. Lệnh cuối dùng sau khi thu capture. Dạng capture gồm `suite_sha256`, `model` và `rows`, mỗi dòng gồm `id`, `input_sha256`, `raw`, `provider_error`. Nếu SDK lỗi dùng `raw: null` và `provider_error: true`. Nếu SDK trả text rỗng dùng cờ false. ID và hash lấy theo manifest. Gửi model đúng `contents` và `config`; không ghép tên ca, nhãn hay đáp án vào prompt.

Để chấm blind, mở Gemini Neon High ở phiên mới, đưa [prompt chấm](prompt-gemini-neon-high-phase2.md) và file `reports/phase2b-blind/packet.json` sau khi có capture. Giữ `local-mapping.json` ở local, dùng để ghép đánh giá sau khi Gemini trả kết quả. Phán quyết của Gemini là đánh giá bổ sung. So riêng điểm tự động và điểm người chấm, ghi nhận ca bất đồng.

## Review độc lập GPT-6.3 Astra

Astra tái hiện ca code ứng dụng đổi trực tiếp giá 84,5 thành 999 trên fixture khiến đáp án trước đó đổi theo. Bản sửa dùng bản sao cho từng lần tool được gọi và giữ dữ liệu đối chiếu riêng. Probe và regression test đều phát hiện câu chứa 999. Hash đầu vào bao gồm cả cấu hình gọi model. Bản chấm blind được xáo trộn, chỉ có ID trung tính, câu hỏi, nguồn và câu trả lời.

Astra chạy 69 tổ hợp verdict và thứ tự nguồn hợp lệ. Tất cả đều qua. Khi mô phỏng lỗi provider ở toàn bộ 14 lượt, số ca có schema hợp lệ về 0 và số fallback lên 14. Bộ chấm vẫn ghi nhận 18/18 câu cuối từ chối an toàn hoặc yêu cầu làm rõ.

Windows local qua 134 test Python, 2 test web và 30/30 ca Phase 1. [Demo Phase 2A](../reports/phase2a-demo-final.json) đạt 24/24, gồm 14/14 raw verdict. [Baseline luôn từ chối](../reports/phase2a-baseline.json) đạt 20/24, gồm 10/14 raw verdict và 4/4 ca từ chối quá mức. Đã xuất [manifest 14 request](../reports/phase2b-inputs.json). Hai báo cáo dùng dữ liệu mô phỏng.

**GO để triển khai Phase 2B trên dữ liệu tool cố định.** Việc cần hoàn tất trước lượt gọi thật là capture đúng request đã khóa, thu usage và độ trễ theo từng ca. Chưa có điểm Gemini thực tế.
