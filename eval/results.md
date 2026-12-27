# Stock Analysis Desk · Kiểm thử agent offline

[Đặc tả](spec.md) · [30 câu hỏi và kỳ vọng](cases.csv) · [Mã đánh giá](run.py) · [Workflow](../.github/workflows/offline.yml)

## Trạng thái sau review vòng 2

Xem [biên bản vòng 2](review-phase1-r2.md) và [test cho S1-01 đến S1-06](../my_agent/tests/test_phase1_regressions.py). Dùng `reports/offline-v2.json` cho lần chạy mới. Các số dưới đây là mốc lịch sử trước vòng sửa S1.

## Kết quả trên Windows, Python 3.12.6 trước vòng sửa S1

So sánh bản gốc [2af95861](https://github.com/bananacat12/Mutli-Agent-Stock/tree/2af95861f9982e9292d4c2cd440a11c58164aa8c) và bản sửa local. Cả hai lần dùng cùng CSV, runner và môi trường MCP 1.30.0. Bộ cài không giới hạn MCP của bản gốc kéo MCP 2.4.1, làm lỗi import FastMCP khi pytest thu thập test. Đã giới hạn SDK ở nhánh 1.x.

| Chỉ số có thể so sánh | Gốc | Sau sửa |
|---|---:|---:|
| Chọn đúng toàn bộ tool, kể cả trường hợp cần hỏi lại | 19/30 | 30/30 |
| Gọi đúng mã, hoặc không gọi nếu mã mơ hồ | 24/30 | 30/30 |
| Đúng tập tool và trạng thái từng tool | 11/30 | 30/30 |
| Đúng trạng thái tác vụ | 15/30 | 30/30 |

Ví dụ với câu hỏi giá và tin tức của một mã, planner cũ còn gọi sentiment. Một lỗi khác xảy ra khi nguồn báo lỗi trong JSON nhưng hàm vẫn return bình thường. Executor cũ ghi nhận thành công. Bản sửa phân biệt lỗi trả trong JSON, nguồn một phần và nguồn đầy đủ.

## Kiểm tra hợp đồng mới

- 30/30 kịch bản qua mọi kiểm tra. 44 test Python và 1 test Node.js cũng qua trên máy local. GitHub Actions được cấu hình chạy Python 3.11 và 3.12, chưa chạy trên GitHub.
- 6/30 ca nhận JSON hợp lệ từ mô hình giả, 14/30 dùng fallback, 5/30 yêu cầu làm rõ và 5/30 từ chối do mọi nguồn lỗi. Đúng 10/10 ca cần hỏi lại hoặc từ chối, không gọi mô hình trong các ca này.
- Trong 14 ca fallback có 5 ca thiếu nguồn, 6 ca JSON sai hợp đồng, 1 ca thiếu key, 1 ca phản hồi trống và 1 ca lỗi nhà cung cấp. Các trường hợp chèn giá, đơn vị, ngày và mã sai bị từ chối do có trường ngoài schema.
- 108/108 đoạn dữ kiện kỳ vọng xuất hiện. 111/111 số hoặc ngày nhận diện được nằm trong các đoạn đã khớp. Một đoạn có thể chứa nhiều số. Bộ chấm kiểm tra mẫu văn bản của fixture, không kiểm tra mọi diễn đạt tự nhiên. Có test chèn thêm một số ngoài mẫu để đảm bảo bộ chấm phát hiện.
- Không so điểm tổng hợp với code gốc vì stub trả JSON theo hợp đồng mới, trong khi bản cũ nhận văn bản tự do và thiếu trường synthesis. Các chỉ số trong bảng chỉ phụ thuộc vào những bước diễn ra trước khi gọi mô hình.

## Phạm vi và cách chạy lại

Từ thư mục repo sau khi cài dependencies, chạy `python -m pytest -q`, `node --test eval/web.test.cjs` và `python -m eval.run`. Báo cáo hiện tại ở `reports/offline-v2.json` có hash tập ca, kết quả từng ca và danh sách kiểm tra thất bại. Runner trả mã 1 nếu có ca sai. Để so lại với bản gốc, chép riêng thư mục eval vào bản checkout 2af95861 sạch và chạy cùng môi trường. Các kiểm tra cho hợp đồng mới sẽ thất bại ở bản gốc.

Đây là bộ hồi quy được dùng trong quá trình sửa. Chưa có holdout độc lập, API thật, đo p95 hay chi phí model. Kết quả không đảm bảo nguồn cung cấp dữ liệu chính xác, verdict hợp lý hoặc ticker ngoài tập kiểm thử luôn được nhận diện. Khi triển khai cần theo dõi riêng tỷ lệ fallback theo lý do và kiểm tra một tập câu hỏi mới với đầu ra thực tế.
