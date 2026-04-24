# Flatland Challenge: GAT-Integrated PS-PPO 🚂

Dự án này tập trung vào việc giải quyết bài toán điều phối đường sắt phức tạp trong môi trường Flatland bằng cách sử dụng các kỹ thuật Học tăng cường đa tác tử (MARL) tiên tiến, kết hợp mạng đồ thị (GNN) và tối ưu hóa chính sách PPO.

## 🌟 Các tính năng nổi bật

- **Kiến trúc GAT-PPO**: Tích hợp lớp **Graph Attention Network (GAT)** với 4 heads để xử lý thông tin quan sát dạng cây, giúp Agent hiểu rõ mối quan hệ không gian giữa các nút giao và các đoàn tàu khác.
- **Parameter Sharing (PS-PPO)**: Tất cả các tác tử chia sẻ chung một "bộ não" mạng Neural, giúp tăng tốc độ hội tụ và giảm đáng kể yêu cầu về VRAM (Tối ưu cho GPU 4GB).
- **Curriculum Learning (70 Levels)**: Lộ trình huấn luyện tự động từ dễ đến khó, giúp Agent học cách điều phối từ 1 tàu đến 10 tàu trên các bản đồ quy mô lớn.
- **Advanced Action Masking**: Hỗ trợ hai cơ chế Masking (Additive & Multiplicative) để ngăn chặn Agent thực hiện các hành động không hợp lệ tại các nút giao.
- **Recursive Tree-to-Graph Observation**: Chuyển đổi dữ liệu `TreeObs` thô của Flatland thành cấu trúc đồ thị (Nodes & Edges) để khai thác tối đa sức mạnh của mạng GNN.

## 📂 Cấu trúc dự án

```text
├── models          # Chứa các checkpoint (.pth) của mô hình đã huấn luyện
├── src
│   ├── common      # Wrapper, Observation và các tiện ích dùng chung
│   ├── curriculum  # Pipeline huấn luyện Curriculum Learning (70 levels)
│   └── psppo       # Lõi thuật toán PPO, GAT Model và Policy
└── wandb           # Chứa logs và biểu đồ huấn luyện (đồng bộ hóa trực tuyến)
```

## 🚀 Hướng dẫn bắt đầu

### 1. Cài đặt môi trường
Khuyên dùng Python 3.10+ và tạo môi trường ảo `venv`:

```bash
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường ảo (Windows)
.venv\Scripts\activate

# Kích hoạt môi trường ảo (Linux/MacOS)
source .venv/bin/activate

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

### 2. Huấn luyện với Curriculum Learning (Khuyên dùng)
Đây là cách tốt nhất để huấn luyện Agent từ đầu qua 70 cấp độ:

```bash
python -m src.curriculum.curriculum_learning --masking_type additive
```

### 3. Chạy phương pháp nghiên cứu (Post-Softmax Multiplicative)
Để chạy mô hình với cơ chế Masking nhân trực tiếp vào xác suất sau Softmax:

```bash
python -m src.psppo.ps_ppo_main --masking_type multiplicative
```

### 4. Huấn luyện PS-PPO cơ bản
Nếu bạn muốn chạy một kịch bản cố định:

```bash
python -m src.psppo.ps_ppo_main --n_agents 4 --x_dim 40 --y_dim 40
```

## 🧠 Cấu hình Hyperparameters quan trọng

- **Observation Depth**: 3 (Tầm nhìn qua 40 nút giao).
- **GAT Heads**: 4 (Đa góc nhìn liên kết thông tin).
- **Deadlock Penalty**: -5.0 (Cân bằng giữa sự an toàn và tốc độ).
- **Stop Penalty**: -0.5 (Ép Agent phải liên tục rẽ nhánh để tìm đường).
- **Entropy Coefficient**: 0.1 (Thúc đẩy khám phá các hành động rẽ mới).

## 📊 Theo dõi kết quả
Dự án được tích hợp sẵn **Weights & Biases (WandB)**. Bạn có thể theo dõi tỉ lệ `Done`, `Deadlocks` và `Reward` trực tuyến thông qua bảng điều khiển của WandB.

