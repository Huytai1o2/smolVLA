# AgriVLA: Cài đặt các mô hình ASR

AgriVLA sử dụng **Sherpa-ONNX** để triển khai chức năng nhận diện giọng nói (**Automatic Speech Recognition – ASR**). Hệ thống kết hợp ba mô hình chuyên biệt nhằm tự động phát hiện ngôn ngữ đầu vào và chuyển đổi giọng nói tiếng Việt hoặc tiếng Anh thành văn bản.

| Mô hình | Chức năng | Bản phát hành |
| --- | --- | --- |
| Zipformer Vietnamese | Nhận diện giọng nói tiếng Việt | `sherpa-onnx-zipformer-vi-30M-int8-2026-02-09` |
| Zipformer English | Nhận diện giọng nói tiếng Anh | `sherpa-onnx-zipformer-en-2023-04-01` |
| Whisper Base | Tự động nhận diện ngôn ngữ đầu vào | `sherpa-onnx-whisper-base` |

## Cài đặt Sherpa-ONNX

Di chuyển vào thư mục gốc `agriVLA` và cài đặt thư viện `sherpa-onnx` trực tiếp vào môi trường `.venv-train` của dự án:

~~~bash
cd agriVLA
agri-soybean-vla/.venv-train/bin/python -m pip install sherpa-onnx
~~~

## Tải các mô hình

Các mô hình được lưu trữ **bên ngoài repository** để tránh làm tăng dung lượng mã nguồn. Từ thư mục gốc `agriVLA`, tạo thư mục `asr-models` ở cấp cha và di chuyển vào đó:

~~~bash
mkdir -p ../asr-models
cd ../asr-models
~~~

Tải và giải nén mô hình **Vietnamese ASR – Zipformer** để nhận diện giọng nói tiếng Việt:

~~~bash
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2
tar -xf sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2
~~~

Tải và giải nén mô hình **English ASR – Zipformer** để nhận diện giọng nói tiếng Anh:

~~~bash
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-en-2023-04-01.tar.bz2
tar -xf sherpa-onnx-zipformer-en-2023-04-01.tar.bz2
~~~

Tải và giải nén mô hình **Language Identification – Whisper Base** để tự động nhận diện ngôn ngữ trước khi chuyển sang mô hình ASR tương ứng:

~~~bash
wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-base.tar.bz2
tar -xf sherpa-onnx-whisper-base.tar.bz2
~~~

## Cấu trúc thư mục sau khi cài đặt

~~~text
<PROJECT_PARENT>/
├── asr-models/
│   ├── sherpa-onnx-zipformer-vi-30M-int8-2026-02-09/
│   ├── sherpa-onnx-zipformer-en-2023-04-01/
│   └── sherpa-onnx-whisper-base/
└── agriVLA/
    ├── speech/
    ├── gateway/
    ├── web/
    └── agri-soybean-vla/
~~~

Thư mục `asr-models/` **bắt buộc phải nằm cùng cấp với `agriVLA/`**. Các tệp trọng số mô hình chỉ lưu cục bộ và **không được đưa vào Git repository**. Ngoài ra, không được đổi tên các thư mục mô hình sau khi giải nén nếu bạn chưa cập nhật lại đường dẫn tương ứng trong cấu hình.

## Tài liệu tham khảo

Hệ thống ASR sử dụng mã nguồn và mô hình từ [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx) cùng kho [Sherpa-ONNX Pre-trained Models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models). Bạn có thể trải nghiệm trước khả năng nhận diện tiếng Việt tại [Vietnamese ASR Demo](https://huggingface.co/spaces/hynt/k2-automatic-speech-recognition-demo).