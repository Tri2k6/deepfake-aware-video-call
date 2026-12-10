# Huấn luyện & Đánh giá Mô hình Phát hiện Deepfake

Thư mục này lưu trữ toàn bộ mã nguồn notebook huấn luyện, chưng cất tri thức (Knowledge Distillation) và đánh giá mô hình được thực hiện trên **Kaggle GPU**, nhằm tạo ra checkpoint triển khai cho ứng dụng cuộc gọi video WebRTC (`checkpoints/student_model_state_dict_finetune.pth`).

## 1. Tổng quan Kiến trúc & Quy trình

Pipeline huấn luyện được xây dựng xuyên nguồn trên 3 bộ dữ liệu (**VCF**, **FaceForensics++ c23**, **Celeb-DF**) với chia tập tách danh tính (`identity-safe split`), kiểm tra rò rỉ dữ liệu theo `group_id`/`video_id`, và tối ưu giải mã JPEG trực tiếp trên GPU (`nvjpeg`).

```text
Datasets (VCF + FF++ c23 + Celeb-DF)
  ├── Identity-safe manifest & group_id leak-check
  └── GPU JPEG Decode (nvjpeg) → Sequence Tensor [B, T, 3, H, W]
        │
        ├── Teacher: EfficientNet-B0 + BiLSTM + Temporal Attention (300×300)
        │       └── Confidence-gated Knowledge Distillation (video-level)
        │
        └── Student (S0-V21): MobileNetV3-Small + 1-layer GRU (12 frames, 224×224)
                └── Production Fine-tune → student_model_state_dict_finetune.pth
```

### Cấu hình mô hình Student triển khai (`student_mobilenet_gru`)

| Tham số | Giá trị |
|---|---|
| Backbone | `mobilenet_v3_small` |
| Temporal Head | 1-layer GRU (`hidden_dim = 128`, `dropout = 0.35`, `last` pooling) |
| Chuỗi đầu vào | `12` khung mặt (`224 × 224`, RGB, chuẩn hóa ImageNet) |
| Bố cục Tensor | `[B, 12, 3, 224, 224]` |
| Tỷ trọng tập huấn luyện | VCF `0.50` · FF++ `0.25` · Celeb-DF `0.25` |

## 2. Danh sách Notebook (`notebooks/`)

### Giai đoạn 1 — Video-level Teacher & Knowledge Distillation (24 khung hình)
| Notebook | Mô tả |
|---|---|
| [`vcf-teacher-effb0-bilstm-attn-videolevel-strong.ipynb`](notebooks/vcf-teacher-effb0-bilstm-attn-videolevel-strong.ipynb) | Huấn luyện Teacher `EfficientNet-B0 + BiLSTM + Temporal Attention` (24 frame, `300×300`, GPU `nvjpeg` decode). |
| [`vcf-teacher-effb0-bilstm-attn-videolevel-strong-ev.ipynb`](notebooks/vcf-teacher-effb0-bilstm-attn-videolevel-strong-ev.ipynb) | Đánh giá độc lập mô hình Teacher ở mức sequence-level, video-level và kiểm thử độ bền (robustness). |
| [`vcf-student-mobilenetv3-gru-distill-videolevel.ipynb`](notebooks/vcf-student-mobilenetv3-gru-distill-videolevel.ipynb) | Chưng cất tri thức (hard label + confidence-gated KD) từ Teacher đóng băng sang Student nhẹ `MobileNetV3-Small + GRU`. |

### Giai đoạn 2 — Giao thức Cross-Manipulation 2.1.1 (12 khung hình) & Production Fine-tune
| Notebook | Mô tả |
|---|---|
| [`student-s0-v21-cross-manipulation.ipynb`](notebooks/student-s0-v21-cross-manipulation.ipynb) | Huấn luyện baseline Student **S0-V21** (`MobileNetV3-Small + GRU`, 12 frame, `224×224`), cách ly hoàn toàn `deeplivecam_enhance` và `neuraltextures` để đánh giá cross-manipulation. |
| [`teacher-v21-cross-manipulation.ipynb`](notebooks/teacher-v21-cross-manipulation.ipynb) | Huấn luyện Teacher **V21** (`EfficientNet-B0 + BiLSTM + Temporal Attention`, 12 frame, `300×300`) trên cùng giao thức 2.1.1 để đối chiếu hiệu năng với S0-V21. |
| [`student-v21-production-finetune.ipynb`](notebooks/student-v21-production-finetune.ipynb) | Fine-tune trực tiếp từ checkpoint **S0-V21** trên dữ liệu bổ sung để xuất file trọng số triển khai cho web server WebRTC (`student_model_state_dict_finetune.pth`). |

## 3. Lưu ý về Checkpoint (`.pth`)

Các file trọng số `.pth` được loại trừ khỏi Git qua `.gitignore` (thư mục `checkpoints/`). Sau khi chạy [`student-v21-production-finetune.ipynb`](notebooks/student-v21-production-finetune.ipynb) trên Kaggle (hoặc tải file checkpoint đã xuất), đặt file vào:

```text
checkpoints/student_model_state_dict_finetune.pth
```

và xác minh hợp đồng mô hình từ thư mục gốc của repo bằng lệnh:

```bash
python verify_model.py
```
