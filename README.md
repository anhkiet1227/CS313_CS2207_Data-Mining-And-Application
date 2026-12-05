# CS313 / CS2207 — Khai Thác Dữ Liệu và Ứng Dụng (Data Mining and Application)

**Trường Đại Học Công Nghệ Thông Tin — ĐHQG-HCM (UIT - VNUHCM)**  
**Nhóm thực hiện (Nhóm 5):**
- Đặng Thị Thúy Hồng — `26848070`
- Đặng Anh Khoa — `26848099`
- Phạm Duy Khánh — `26848096`
- Võ Anh Kiệt — `26848109`
- Nguyễn Quan Liêm — `26848111`

---

## 📁 Cấu Trúc Thư Mục Dự Án

```text
CS313_CS2207_Data-Mining-And_Application/
├── midterm/                           # Báo cáo & Ứng dụng Demo Giữa Kỳ (Chuyên đề ANN)
│   ├── app.py                         # Ứng dụng tương tác Streamlit minh họa Toán học & Thực nghiệm ANN
│   ├── actual_benchmark.ipynb         # Notebook huấn luyện và đo đạc thực nghiệm trên tập dữ liệu MNIST
│   └── actual_benchmark_summary.csv   # Bảng tổng hợp kết quả thực nghiệm đối sánh các mô hình
├── final/                             # Đồ án Cuối Kỳ (Chuyên đề DirectAU — KDD '22)
│   ├── app.py                         # Ứng dụng tương tác Streamlit gồm 6 module mô phỏng & gợi ý Top-K
│   ├── process_and_benmark.ipynb      # Notebook tải dữ liệu, tiền xử lý, huấn luyện & benchmark toàn diện
│   ├── dataset/                       # Dữ liệu gốc (.inter) từ nguồn thống nhất & các tập chia train/valid/test
│   ├── model/                         # Trọng số mô hình đã huấn luyện (.pt) cho Beauty, Gowalla, Yelp2018
│   └── benchmark_results/             # Bảng audit, lịch sử train, benchmark 5 seeds, độ nhạy γ, case study & hình học S^63
├── ref/                               # Bài báo gốc DirectAU.pdf và mã nguồn tham chiếu THUwangcy/DirectAU
├── LICENSE
└── README.md                          # Tài liệu hướng dẫn và giải thích chi tiết dự án
```

---

# Phần I: Đồ Án Giữa Kỳ (`midterm/`)
## Chuyên Đề: Mạng Nơ-ron Nhân Tạo (ANN) — Từ Perceptron Đến Backpropagation

> **Câu hỏi xuyên suốt:** *"Làm thế nào những phép tính đơn giản có thể học được một ranh giới quyết định phức tạp?"*

Ứng dụng [`midterm/app.py`](midterm/app.py) được xây dựng bằng **Streamlit** nhằm trực quan hóa toàn bộ nền tảng toán học đằng sau mạng **Multilayer Perceptron (MLP)**: từ giới hạn của đường phân chia tuyến tính, cơ chế uốn cong không gian bằng hàm kích hoạt phi tuyến, sự kết hợp giữa hàm kích hoạt đầu ra với hàm mất mát (Loss Function), động lực học của các thuật toán tối ưu (Optimizer), khả năng tổng quát hóa (Generalization), cho đến thực nghiệm phân loại chữ số viết tay **MNIST**.

### 🚀 Hướng Dẫn Cài Đặt & Chạy Ứng Dụng Giữa Kỳ

1. **Cài đặt các thư viện phụ thuộc:**
   ```bash
   pip install streamlit numpy pandas matplotlib seaborn scikit-learn plotly tensorflow
   ```
2. **Khởi chạy ứng dụng Streamlit:**
   ```bash
   streamlit run midterm/app.py
   ```

---

### 🔬 Giải Thích Chi Tiết Kiến Trúc & 5 Module Trong `midterm/app.py`

#### 0. Lõi Toán Học Tự Hiện Thực (`InteractiveMLP` bằng NumPy thuần)

Thay vì dùng thư viện hộp đen (black-box) cho phần mô phỏng 2D, lớp `InteractiveMLP` trong [`midterm/app.py`](midterm/app.py) được cài đặt hoàn toàn bằng **NumPy** để có thể trích xuất và vẽ lại ranh giới quyết định (Decision Boundary) tại bất kỳ Epoch nào:

- **Khởi tạo trọng số (Weight Initialization):**
  - **Vì sao cần công thức khởi tạo riêng?** Nếu khởi tạo tất cả trọng số bằng $0$, mọi nơ-ron trong cùng tầng ẩn sẽ tính ra cùng một giá trị kích hoạt và nhận cùng một gradient (vấn đề *đối xứng trọng số - Symmetry Breaking*). Ngược lại, nếu khởi tạo ngẫu nhiên quá lớn hoặc quá nhỏ, tín hiệu sẽ phát nổ hoặc triệt tiêu ngay ở bước truyền thẳng.
  - **Công thức sử dụng:**
    - Với hàm kích hoạt `ReLU`: Dùng **khởi tạo He** vì ReLU triệt tiêu nửa miền âm nên cần nhân đôi phương sai để giữ nguyên năng lượng tín hiệu:

$$
\mathbf{W}^{(\ell)} \sim \mathcal{N}\left(0, \sqrt{\frac{2}{n_{\text{in}}}}\right)
$$

    - Với hàm kích hoạt `Tanh` / `Sigmoid`: Dùng **khởi tạo Xavier/Glorot**:

$$
\mathbf{W}^{(\ell)} \sim \mathcal{N}\left(0, \sqrt{\frac{1}{n_{\text{in}}}}\right)
$$

---

#### Module 1: 🎯 Live Demo — Nắn Đường Phân Loại Theo Epoch (Boundary Warping)

##### 1. Tại sao vấn đề xảy ra? (Giới hạn của mô hình tuyến tính)
- Một **Perceptron đơn lẻ (Single-layer Perceptron)** thực hiện phép tính:

$$
z = \mathbf{w}^T \mathbf{x} + b
$$

  Phương trình $\mathbf{w}^T \mathbf{x} + b = 0$ chỉ tạo ra **một siêu phẳng tuyến tính duy nhất** (một đường thẳng trong không gian 2D). Do đó, nó bất lực trước các bài toán **không khả phân tuyến tính (Non-linearly Separable)** như cổng logic **XOR**, dữ liệu hình hai vầng trăng khuyết (**Two Moons**) hoặc các đường tròn đồng tâm (**Circles**).

- Hơn nữa, nếu ghép nhiều tầng ẩn lại mà **không có hàm kích hoạt phi tuyến** (chỉ dùng phép biến đổi affine):

$$
\mathbf{h}_1 = \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1, \quad \mathbf{h}_2 = \mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2, \quad \mathbf{y} = \mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3
$$

  Khi thế ngược vào nhau, toàn bộ mạng đa tầng rút gọn về $\mathbf{y} = (\mathbf{W}_3 \mathbf{W}_2 \mathbf{W}_1)\mathbf{x} + \mathbf{b}' = \mathbf{W}\mathbf{x} + \mathbf{b}'$, tức vẫn chỉ là một bộ phân loại tuyến tính!

##### 2. Sử dụng công thức nào & Tại sao giải quyết được?
- **Lan truyền thẳng (Forward Propagation) có phi tuyến:**

$$
\mathbf{z}^{(\ell)} = \mathbf{W}^{(\ell)} \mathbf{a}^{(\ell-1)} + \mathbf{b}^{(\ell)}, \quad \mathbf{a}^{(\ell)} = g^{(\ell)}\left(\mathbf{z}^{(\ell)}\right)
$$

  Với lớp đầu ra phân loại nhị phân:

$$
\hat{y} = \sigma\left(\mathbf{z}^{(L)}\right) = \frac{1}{1 + e^{-\mathbf{z}^{(L)}}}
$$

- **Bản chất hình học (Manifold Warping):**
  - Mỗi nơ-ron thứ $j$ ở lớp ẩn tạo ra một đường cắt tuyến tính $z_j = \mathbf{w}_j^T \mathbf{x} + b_j$.
  - Khi đi qua hàm phi tuyến $g(\cdot)$ như **ReLU** ($\max(0, z)$ — tạo nếp gấp tại $z=0$) hoặc **Tanh** ($\frac{e^z - e^{-z}}{e^z + e^{-z}}$ — uốn cong mềm hình chữ S), không gian đặc trưng ban đầu bị **bẻ gập và co giãn**.
  - Lớp đầu ra kết hợp tuyến tính các vùng không gian đã bị bẻ gập đó. Qua từng **Epoch** cập nhật trọng số bằng Backpropagation, đường đồng mức quyết định $\{\mathbf{x} \mid P(\hat{y}=1\mid\mathbf{x}) = 0.5\}$ được **"nắn" (warp)** từ một đường thẳng thô sơ thành đường cong uốn lượn ôm sát phân bố dữ liệu.

---

#### Module 2: 📐 Mô Phỏng Tương Tác — Hàm Loss & Xung Lực Gradient

##### 1. Tại sao vấn đề xảy ra? (Hiện tượng tê liệt Gradient khi dùng MSE cho phân loại)
- Giả sử ta dùng hàm mất mát bình phương trung bình **MSE (Mean Squared Error)** kết hợp với đầu ra **Sigmoid** $\hat{y} = \sigma(z)$ cho bài toán phân loại nhị phân:

$$
\mathcal{L}_{\text{MSE}} = \frac{1}{2}(y - \hat{y})^2
$$

- Áp dụng quy tắc chuỗi (**Chain Rule**), đạo hàm của hàm mất mát MSE theo đầu vào tuyến tính $z$ là:

$$
\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial z} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} = (\hat{y} - y) \cdot \sigma'(z) = (\hat{y} - y)\hat{y}(1 - \hat{y})
$$

- **Nghịch lý toán học:** Khi mô hình **dự đoán sai nghiêm trọng nhất** (ví dụ nhãn thật $y = 1$, nhưng mô hình dự đoán $\hat{y} \approx 0.001$), lẽ ra mô hình phải nhận được một lực đẩy (gradient) cực lớn để sửa sai. Thế nhưng tại $\hat{y} \approx 0.001$, đạo hàm của Sigmoid rơi vào vùng bão hòa:

$$
\sigma'(z) = \hat{y}(1 - \hat{y}) \approx 0.001 \times 0.999 \approx 0.000999 \approx 0
$$

  Dẫn đến đạo hàm $\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial z} \approx 0$. Mô hình bị **tê liệt hoàn toàn (Learning Slowdown)** dù đang đoán sai trầm trọng!

##### 2. Sử dụng công thức nào & Tại sao? (Nguyên lý phối hợp Output Activation + Loss)
- Để khắc phục, **Output Activation và Loss Function bắt buộc phải đi cặp với nhau**:

1. **Binary Classification (Sigmoid + Binary Cross-Entropy - BCE):**

$$
\mathcal{L}_{\text{BCE}} = -\left[y \ln(\hat{p}) + (1 - y)\ln(1 - \hat{p})\right]
$$

   Đạo hàm của hàm mất mát BCE theo xác suất dự đoán $\hat{p}$ là:

$$
\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial \hat{p}} = -\frac{y}{\hat{p}} + \frac{1 - y}{1 - \hat{p}} = \frac{\hat{p} - y}{\hat{p}(1 - \hat{p})}
$$

   Khi nhân với đạo hàm của Sigmoid $\frac{\partial \hat{p}}{\partial z} = \hat{p}(1 - \hat{p})$ theo Chain Rule:

$$
\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial z} = \frac{\hat{p} - y}{\hat{p}(1 - \hat{p})} \cdot \hat{p}(1 - \hat{p}) = \hat{p} - y
$$

   **Tại sao công thức này tối ưu?** Nhân tử gây bão hòa $\hat{p}(1-\hat{p})$ ở mẫu số và tử số **triệt tiêu hoàn toàn cho nhau**! Độ lớn xung lực gradient $|\hat{p} - y|$ tỷ lệ thuận trực tiếp với độ sai lệch: đoán sai càng xa ($|\hat{p} - y| \to 1$), lực đẩy sửa trọng số càng mạnh!

2. **Multiclass Classification (Softmax + Categorical Cross-Entropy - CCE):**

$$
\hat{p}_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \quad \mathcal{L}_{\text{CCE}} = -\sum_{k=1}^K y_k \ln(\hat{p}_k) \implies \frac{\partial \mathcal{L}_{\text{CCE}}}{\partial z_k} = \hat{p}_k - y_k
$$

---

#### Module 3: ⚡ Thuật Toán Tối Ưu (SGD, Momentum, Adam) & Generalization

Module này được chia làm 2 Tab tương ứng với bước **Cập nhật tham số (Optimization)** và **Đánh giá mô hình (Generalization)**:

##### Tab 1: Bộ Tối Ưu Hóa — SGD vs Momentum vs Adam
- **Tại sao vấn đề xảy ra với SGD tiêu chuẩn?**
  - Trên bề mặt hàm mất mát thực tế thường xuất hiện:
    1. **Hẻm núi dốc hẹp (Elongated Ravine):** $L(w_1, w_2) = 0.05 w_1^2 + 2.0 w_2^2$. Độ dốc theo hướng $w_2$ lớn gấp $40$ lần hướng $w_1$.
    2. **Điểm yên ngựa (Saddle Point):** $L(w_1, w_2) = 0.2 w_1^2 - 0.1 w_2^2 + 0.05 w_2^4$, nơi gradient tiệm cận $\mathbf{0}$ dù chưa phải cực tiểu.
    3. **Thung lũng cong Rosenbrock (Banana Valley):** $L(w_1, w_2) = (1 - w_1)^2 + 10(w_2 - w_1^2)^2$.
  - Thuật toán **SGD** cập nhật thuần túy theo gradient tức thời $\mathbf{g}_t = \nabla_\theta \mathcal{L}(\theta_{t-1})$:

$$
\theta_t = \theta_{t-1} - \eta \mathbf{g}_t
$$

  Tại hẻm núi hẹp, SGD bị lực đẩy lớn theo phương dốc đứng làm **dao động zigzag** văng qua lại hai vách núi, trong khi tiến rất chậm dọc theo đáy thung lũng về phía cực tiểu.

- **Sử dụng công thức cải tiến nào & Tại sao?**
  1. **Momentum (Quán tính):**

$$
\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \eta \mathbf{g}_t, \quad \theta_t = \theta_{t-1} - \mathbf{v}_t
$$

     - *Lý giải:* Tích lũy trung bình động của các vector gradient quá khứ. Các thành phần gradient đổi dấu liên tục (phương ngang vách núi) sẽ tự triệt tiêu nhau, trong khi thành phần cùng chiều (dọc đáy thung lũng) được cộng hưởng giúp giảm hẳn zigzag và lướt qua vùng yên ngựa.

  2. **Adam (Adaptive Moment Estimation):**
     - Kết hợp **Moment bậc 1** (hướng di chuyển trung bình $\mathbf{m}_t$) và **Moment bậc 2** (trung bình bình phương gradient $\mathbf{v}_t$):

$$
\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t^2
$$

     - Thực hiện **Hiệu chỉnh độ lệch (Bias Correction)** ở những bước đầu tiên và cập nhật tham số:

$$
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}, \quad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} \hat{\mathbf{m}}_t
$$

     - *Lý giải:* Việc chia cho $\sqrt{\hat{\mathbf{v}}_t}$ giúp Adam **tự động điều chỉnh bước nhảy riêng cho từng tham số**: chiều nào dốc đứng ($\hat{v}_t$ lớn) thì bước nhảy tự thu nhỏ lại để không văng bờ; chiều nào thoải ($\hat{v}_t$ nhỏ) thì bước nhảy tự mở rộng để hội tụ nhanh hơn. *(Lưu ý: Adam là một baseline thuận tiện, nhưng kết quả vẫn phụ thuộc vào learning rate, dữ liệu, kiến trúc và mục tiêu generalization).*

##### Tab 2: Khả Năng Generalization — Training, Validation & Early Stopping
- **Tại sao vấn đề xảy ra? (Hiện tượng Overfitting / Học vẹt)**
  - Khi mạng nơ-ron có nhiều tham số và được huấn luyện qua quá nhiều Epoch trên tập **Training**, mô hình không chỉ học quy luật tổng quát mà còn bắt đầu khớp vào cả nhiễu ngẫu nhiên (noise) của tập huấn luyện.
  - Hệ quả là `Training Loss` tiếp tục giảm sát về $0$, nhưng sai số trên dữ liệu mới (`Validation Loss`) lại bắt đầu **uốn cong đi lên**.
- **Giải pháp & Cơ chế trong App:**
  - Phân tách dữ liệu thành 3 tập: **Training set** (tính gradient cập nhật trọng số), **Validation set** (theo dõi độc lập sau mỗi epoch để chọn hyperparameter & dừng sớm), và **Test set** (chỉ đánh giá đúng 1 lần cuối cùng).
  - Áp dụng **Early Stopping**: Dừng quá trình huấn luyện ngay tại Epoch $t^*$ mà `Validation Loss` đạt cực tiểu:

$$
t^* = \arg\min_{t} \mathcal{L}_{\text{val}}(t)
$$

---

#### Module 4: 🧪 Vấn Đề Tầng Ẩn — Vanishing Gradient & Dying ReLU

##### 1. Tại sao xảy ra Vanishing Gradient (Triệt tiêu đạo hàm)?
- Trong giải thuật **Backpropagation**, tín hiệu lỗi $\delta^{(\ell)} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(\ell)}}$ tại tầng ẩn thứ $\ell$ được truyền ngược từ tầng đầu ra $L$ về các tầng đầu tiên theo công thức đệ quy (**Chain Rule**):

$$
\delta^{(\ell)} = \left(\mathbf{W}^{(\ell+1)}\right)^T \delta^{(\ell+1)} \odot g'\left(\mathbf{z}^{(\ell)}\right)
$$

  Nếu khai triển cho tầng ẩn đầu tiên $\ell = 1$ trong mạng có $L$ tầng:

$$
\delta^{(1)} \propto \prod_{k=1}^{L-1} g'\left(\mathbf{z}^{(k)}\right)
$$

- **Nguyên nhân toán học:** Nếu dùng hàm kích hoạt **Sigmoid** ở các tầng ẩn, đạo hàm của nó là:

$$
\sigma'(z) = \sigma(z)(1 - \sigma(z)) \in (0, 0.25]
$$

  Giá trị lớn nhất của $\sigma'(z)$ chỉ bằng **$0.25$** (đạt tại $z = 0$). Khi nhân chuỗi liên tiếp qua $L$ tầng ẩn, hệ số suy giảm tỉ lệ với $0.25^L$. Ví dụ với $L = 10$ tầng ẩn:

$$
0.25^{10} \approx 9.53 \times 10^{-7} \approx 0
$$

  Gradient truyền về đến các tầng đầu tiên gần như bằng $0$, khiến các tầng trích xuất đặc trưng đầu tiên không thể cập nhật trọng số!

##### 2. Tại sao dùng ReLU lại sinh ra Dying ReLU, và khắc phục bằng công thức nào?
- **Giải pháp ReLU:** Hàm **ReLU** được định nghĩa là:

$$
\text{ReLU}(z) = \max(0, z), \quad \text{ReLU}'(z) = \begin{cases} 1, & z > 0 \\ 0, & z < 0 \end{cases}
$$

  Ở miền dương ($z > 0$), đạo hàm luôn bằng **$1$**, giúp nhân chuỗi qua nhiều tầng ($1^L = 1$) mà **không bị suy hao gradient**.
- **Vấn đề phát sinh (Dying ReLU):** Nếu một bước cập nhật lớn đẩy trọng số/bias của một nơ-ron sang vùng âm khiến $z < 0$ với mọi mẫu dữ liệu, nơ-ron đó sẽ xuất ra $a = 0$ và nhận đạo hàm $\text{ReLU}'(z) = 0$. Vì gradient bằng $0$, trọng số của nơ-ron đó không bao giờ được cập nhật nữa (nơ-ron bị "chết" vĩnh viễn).
- **Khắc phục bằng Leaky ReLU** (với $0 < \alpha < 1$, thường chọn $\alpha = 0.01$):

$$
\text{LeakyReLU}(z) = \max(\alpha z, z), \quad \text{LeakyReLU}'(z) = \begin{cases} 1, & z > 0 \\ \alpha, & z < 0 \end{cases}
$$

  Nhờ duy trì một độ dốc nhỏ $\alpha \neq 0$ ở miền âm, nơ-ron vẫn nhận được gradient khác $0$ để tự điều chỉnh và thoát khỏi vùng âm.

---

#### Module 5: 📊 Thực Nghiệm MNIST — EDA, Chiếu 2D/3D & Đối Sánh ANN Vượt Trội

Module này liên hệ lý thuyết ANN vào bài toán **Phân loại hình ảnh đa lớp (Multiclass Classification)** thực tế trong Khai thác Dữ liệu trên bộ dữ liệu chuẩn **MNIST** ($60,000$ ảnh huấn luyện và $10,000$ ảnh kiểm thử, kích thước $28 \times 28 = 784$ chiều, $K = 10$ lớp chữ số từ $0 \to 9$).

##### 1. Phân Tích Dữ Liệu Khám Phá (EDA) & Chiếu Không Gian PCA 2D/3D
- **Đặc trưng dữ liệu (EDA):** Phân phối số lượng mẫu giữa 10 lớp chữ số cân bằng (~$5,400$ đến $6,700$ mẫu/lớp), nhưng hơn $80\%$ điểm ảnh có cường độ bằng $0$ (nền đen), tạo ra không gian vector $784$ chiều rất thưa (sparse).
- **Phép chiếu giảm chiều PCA (Principal Component Analysis):**
  - Để quan sát cấu trúc hình học của dữ liệu $784$ chiều, ứng dụng tính ma trận hiệp phương sai và chiếu dữ liệu lên $k \in \{2, 3\}$ vector riêng (eigenvectors) ứng với các trị riêng lớn nhất:

$$
\mathbf{Z}_{\text{PCA}} = (\mathbf{X} - \boldsymbol{\mu})\mathbf{U}_k
$$

  - **Vì sao mô hình tuyến tính thất bại qua góc nhìn hình học 2D/3D?** Trên biểu đồ PCA 2D và 3D, chỉ có chữ số `0` và `1` tách rời tương đối rõ, trong khi nhóm chữ số có nét cong/chéo tương đồng như **`(4, 7, 9)`** và **`(3, 5, 8)`** đan xen, chồng lấn phi tuyến dày đặc ở vùng tâm. Mọi siêu phẳng tuyến tính ($\mathbf{W}\mathbf{x} + \mathbf{b} = \mathbf{0}$) bắt buộc phải cắt ngang qua các cụm này.

##### 2. Công Thức Kiến Trúc ANN & Các Độ Đo Đánh Giá Thực Nghiệm
- **Kiến trúc ANN (MLP) sử dụng:** `784 (Input) -> 128 (Hidden, ReLU) -> 10 (Output, Softmax)`, huấn luyện với hàm mất mát **Categorical Cross-Entropy (CCE)** và bộ tối ưu **Adam**.
- **Các chỉ số đánh giá (Evaluation Metrics):**

$$
\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}, \quad \text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}
$$

$$
\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad \text{F1-Score} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
$$

- **Kết quả thực nghiệm đối sánh trên 10,000 ảnh MNIST Test Set** *(trích xuất từ [`midterm/actual_benchmark.ipynb`](midterm/actual_benchmark.ipynb))*:

| Mô Hình | Cơ Chế Học | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Thời Gian Train (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree (CART)** | Chia cắt trực giao từng pixel độc lập | `87.54%` | `87.53%` | `87.54%` | `87.53%` | `16.72s` |
| **Linear SVM** | Siêu phẳng lề cực đại tuyến tính | `91.91%` | `91.89%` | `91.91%` | `91.88%` | `14.11s` |
| **Logistic Regression** | Phân loại xác suất tuyến tính | `92.60%` | `92.58%` | `92.60%` | `92.58%` | `56.75s` |
| **Random Forest (100 cây)** | Tập hợp Bagging 100 cây quyết định | `97.04%` | `97.04%` | `97.04%` | `97.04%` | `4.54s` |
| **ANN (MLP: 784 $\to$ 128 $\to$ 10)** | **Học biểu diễn phi tuyến (Representation Learning)** | **`97.52%`** | **`97.54%`** | **`97.52%`** | **`97.52%`** | `8.22s` |

- **Lý giải tại sao ANN đạt hiệu năng cao nhất:**
  - *So với Decision Tree (`87.54%`):* Cây quyết định rẽ nhánh theo từng ngưỡng pixel riêng lẻ ($x_i > \tau$), làm mất tính liên kết không gian 2 chiều của nét chữ và rất dễ bị Overfitting khi cây mọc sâu.
  - *So với Linear SVM (`91.91%`) & Logistic Regression (`92.60%`):* Cả hai đều bị giới hạn bởi biên quyết định tuyến tính phẳng, không thể tách được các chữ số chồng lấn phi tuyến như cặp `4 - 9` hoặc `3 - 5 - 8`.
  - *So với Random Forest (`97.04%`):* Nhờ tầng ẩn `128` nơ-ron kích hoạt phi tuyến `ReLU`, **ANN** tự động học được các đặc trưng tổ hợp bậc cao (từ các nét gạch, vòng cung cơ bản ghép thành hình dáng chữ số), giúp bẻ cong không gian biểu diễn để phân tách chính xác tới **9,752 / 10,000 mẫu (`97.52%`)** với kích thước tham số rất gọn nhẹ (`101,770` tham số).

---

# Phần II: Đồ Án Cuối Kỳ (`final/`)
## Chuyên Đề: DirectAU (KDD '22) — Towards Representation Alignment and Uniformity in Collaborative Filtering

> **Câu hỏi xuyên suốt:** *"Làm thế nào để tối ưu trực tiếp chất lượng hình học của không gian biểu diễn trên mặt cầu đơn vị trong Lọc cộng tác mà không cần lấy mẫu âm (Negative-Sample-Free)?"*

Dựa trên bài báo gốc *Towards Representation Alignment and Uniformity in Collaborative Filtering* (Chenyang Wang và cộng sự, KDD 2022 — [`ref/DirectAU.pdf`](ref/DirectAU.pdf)), phần đồ án cuối kỳ trong thư mục [`final/`](final/) hiện thực hóa hoàn chỉnh quy trình từ tải dữ liệu thô từ một nguồn thống nhất, tiền xử lý **Iterative 5-Core**, chia tập **80%/10%/10% theo từng User**, huấn luyện đối sánh **BPRMF** vs **DirectAU**, thực nghiệm triệt tiêu (**Ablation Study**), khảo sát độ nhạy siêu tham số $\gamma$, đến ứng dụng trực quan hóa & gợi ý tương tác **Streamlit** ([`final/app.py`](final/app.py)).

---

### 1. Giới Thiệu Bài Toán & Mục Tiêu
- **Tên đề tài cuối kỳ:** Hiện thực hóa, tái lập thực nghiệm và mô phỏng trực quan phương pháp **DirectAU** trong Hệ thống gợi ý Lọc cộng tác (Collaborative Filtering).
- **Vấn đề của phương pháp truyền thống (BPRMF):**
  - Hàm mục tiêu BPR phụ thuộc vào việc lấy mẫu âm ngẫu nhiên (negative sampling). Khi điểm dự đoán của cặp tương tác dương $(u, i^+)$ lớn hơn mẫu âm dễ $(u, i^-)$, đạo hàm $\sigma(s(u, i^-) - s(u, i^+)) \to 0$ làm quá trình kéo cặp dương lại gần bị chậm hoặc chững lại, đồng thời dễ gây suy giảm độ đồng đều trên mặt cầu biểu diễn.
- **Mục tiêu thực hiện trong [`final/process_and_benmark.ipynb`](final/process_and_benmark.ipynb) và [`final/app.py`](final/app.py):**
  1. Xây dựng pipeline tự động tải cả 3 bộ dữ liệu chuẩn (`Beauty`, `Gowalla`, `Yelp2018`) từ **1 nguồn thống nhất duy nhất**, kiểm định **Iterative 5-Core**, đối chiếu khớp **100%** với Bảng 1 của bài báo.
  2. Tách bạch rõ ràng dữ liệu (`final/dataset/`), trọng số mô hình (`final/model/`), và bảng thống kê/kết quả (`final/benchmark_results/`) với tiền tố đặt tên rõ ràng (`beauty_*`, `gowalla_*`, `yelp2018_*`).
  3. Huấn luyện & đánh giá **Full-Item Ranking** (`Recall@10, 20, 50` và `NDCG@10, 20, 50`) trên toàn bộ người dùng và toàn bộ catalog sản phẩm của cả 3 bộ dữ liệu.
  4. Kiểm chứng thực nghiệm **Ablation Study** (Section 5.3), **Độ nhạy tham số $\gamma$** trên cả 3 tập (Section 5.6), minh họa gợi ý **Top-10 / Top-20 / Top-50** & hình học mặt cầu $\mathbb{S}^{63}$ trên cả 3 tập, và tích hợp vào giao diện tương tác 6 module trên Streamlit.

---

### 2. Tập Dữ Liệu & Tiền Xử Lý (`final/dataset/`)

Toàn bộ 3 bộ dữ liệu được tải bằng một hàm xử lý thống nhất `download_and_preprocess_dataset()` từ **cùng một nguồn chính thức** của nhóm tác giả DirectAU (`https://raw.githubusercontent.com/THUwangcy/DirectAU/main/dataset/`), kiểm tra schema, khử trùng lặp `(user_token, item_token)`, và lọc **Iterative 5-Core** (`filter_core(..., minimum=5)`):

| Bộ Dữ Liệu | Tệp Gốc Tải Về | Số Users | Số Items | Số Tương Tác (5-Core) | Min User Deg | Min Item Deg | Avg Inter / User | Mật Độ (Density) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Beauty** | `final/dataset/beauty.inter` | `22,363` | `12,101` | `198,502` | `5` | `5` | `8.88` | `0.0734%` |
| **Gowalla** | `final/dataset/gowalla.inter` | `29,858` | `40,981` | `1,027,370` | `9` | `10` | `34.41` | `0.0840%` |
| **Yelp2018** | `final/dataset/yelp2018.inter` | `31,668` | `38,048` | `1,561,406` | `18` | `10` | `49.31` | `0.1296%` |

- **Chia tập dữ liệu (`RO_RS,full`, `group_by_user=True`, `SEEDS = (0, 1, 2, 3, 4)`):** Đã thực thi theo đúng chuẩn RecBole — xáo trộn toàn cục (global shuffle) trước khi gom theo từng user, rồi chia **80% Train / 10% Valid / 10% Test** theo `_calcu_split_ids` ($n_{\text{valid}} = \max(1, \lfloor 0.1 n \rfloor)$, $n_{\text{test}} = \max(1, \lfloor 0.1 n \rfloor)$), kiểm tra chặt chẽ `train ∩ valid = ∅`, `train ∩ test = ∅`, `valid ∩ test = ∅`. Các tệp chia tập hiện lưu trong `final/dataset/` tương ứng với hạt giống đại diện `PRIMARY_SEED = 0`:
  - **Beauty:** Train `148,766` | Valid `24,868` | Test `24,868`
  - **Gowalla:** Train `845,292` | Valid `91,039` | Test `91,039`
  - **Yelp2018:** Train `1,274,132` | Valid `143,637` | Test `143,637`
- **Tệp xuất ra tại `final/dataset/`:** Với mỗi bộ `<prefix>` $\in \{\text{beauty}, \text{gowalla}, \text{yelp2018}\}$, notebook tự động sinh đầy đủ: `<prefix>.inter`, `<prefix>_processed_interactions.csv`, `<prefix>_user_mapping.csv`, `<prefix>_item_mapping.csv`, `<prefix>_train.csv`, `<prefix>_valid.csv`, `<prefix>_test.csv`, `<prefix>_eval_users.npy` (dùng trong Section 9 Top-10/20/50 case study và Streamlit Module 6), và `dataset_source_info.json`.

---

### 3. Phương Pháp Đề Xuất, Kiến Trúc Mô Hình & Giao Thức Huấn Luyện (`final/model/`)

1. **Bộ mã hóa (`Encoder`):**
   - Cài đặt **Matrix Factorization (`MF`)** với `EMBEDDING_DIM = 64`, khởi tạo `xavier_normal_`, cùng kiến trúc đồ thị **LightGCN (`LGCNEncoder`)** kiểm thử trong bộ unit test toán học `run_pipeline_checks()`.
2. **Hàm mục tiêu DirectAU (Eq. 6 & Eq. 7):** Chuẩn hóa $L_2$ các vector biểu diễn lên mặt cầu đơn vị $\mathbb{S}^{d-1}$:

$$
\tilde{f}(u) = \frac{f(u)}{\lVert f(u) \rVert_2}, \qquad \tilde{f}(i) = \frac{f(i)}{\lVert f(i) \rVert_2}
$$

$$
l_{\text{align}} = \mathbb{E}_{(u, i) \sim p_{\text{pos}}} \lVert \tilde{f}(u) - \tilde{f}(i) \rVert_2^2
$$

$$
l_{\text{uniform}} = \frac{1}{2} \log \mathbb{E}_{u, u' \sim p_{\text{user}}} e^{-2\lVert \tilde{f}(u) - \tilde{f}(u') \rVert_2^2} + \frac{1}{2} \log \mathbb{E}_{i, i' \sim p_{\text{item}}} e^{-2\lVert \tilde{f}(i) - \tilde{f}(i') \rVert_2^2}
$$

$$
\mathcal{L}_{\text{DirectAU}} = l_{\text{align}} + \gamma \, l_{\text{uniform}}
$$

   Trong đó, nhờ vector đã chuẩn hóa đơn vị ($\lVert \tilde{f}(x) \rVert = 1$), ta có đồng nhất thức:

$$
-2\lVert \tilde{f}(x) - \tilde{f}(y) \rVert_2^2 = 4\langle \tilde{f}(x), \tilde{f}(y) \rangle - 4
$$

   biểu thức này được tính qua tích ma trận đối xứng trừ đường chéo chính (`(exp.sum() - B) / (B*(B-1))`), tương đương chính xác `torch.pdist` trong cả giá trị lẫn gradient.
3. **Giao thức huấn luyện công bằng chuẩn bài báo trong [`final/process_and_benmark.ipynb`](final/process_and_benmark.ipynb):**
   - Sử dụng bộ tối ưu chuẩn **`torch.optim.Adam` (`fused=True, capturable=True`)**, tăng tốc bằng **`CUDAGraphTrainer`**, lấy mẫu âm toàn epoch trực tiếp trên GPU và đánh giá tiền đệm toàn tập trên GPU ở độ chính xác FP32 thuần (**`NVIDIA GeForce RTX 3050 6GB Laptop GPU`**, `REQUIRE_GPU = True`).
   - Dùng chung **`LEARNING_RATE = 1e-3`**, `WEIGHT_DECAY = 1e-6`, ngân sách tối đa **`MAX_EPOCHS = 300`** kèm **Early Stopping** (`STOPPING_STEP = 10` theo `Validation NDCG@20` trên **100% users**) cho **cả `BPR` lẫn `DirectAU`**.
   - Duyệt **100% dữ liệu train mỗi epoch** (`MAX_BATCHES_PER_EPOCH = None`), cấu hình `batch_size` và $\gamma$ khớp lệnh chính thức của tác giả: `Beauty` (`256`, $\gamma = 0.5$), `Gowalla` (`1024`, $\gamma = 5.0$), `Yelp2018` (`1024`, $\gamma = 1.0$).
   - Đã huấn luyện đủ **5 random seeds `(0, 1, 2, 3, 4)`** (tổng cộng 30 lượt chạy trong ~2 giờ 34 phút trên `RTX 3050 6GB`, lưu tại `final/benchmark_results/all_datasets_seed_results.csv`, tổng hợp `mean ± std` tại `final/benchmark_results/all_datasets_benchmark_results.csv`) và lưu trọng số tốt nhất của seed đại diện (`PRIMARY_SEED = 0`) vào `final/model/`:
     - `beauty_BPR_best.pt`, `beauty_DirectAU_best.pt`
     - `gowalla_BPR_best.pt`, `gowalla_DirectAU_best.pt`
     - `yelp2018_BPR_best.pt`, `yelp2018_DirectAU_best.pt`

---

### 4. Kết Quả Thực Nghiệm & Đánh Giá (`final/benchmark_results/`)

#### A. Kết quả Full-Item Ranking trên toàn bộ Users & Catalog Items (`all_datasets_benchmark_results.csv`)
Bảng dưới tổng hợp giá trị **trung bình ± độ lệch chuẩn qua 5 seeds `(0, 1, 2, 3, 4)`** trên **100% users và 100% catalog items** chạy trên GPU `RTX 3050 6GB`:

| Bộ Dữ Liệu | Phương Pháp | $\gamma$ | Avg Best / Run Ep | Recall@10 | Recall@20 | Recall@50 | NDCG@10 | NDCG@20 | NDCG@50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Beauty** | `BPR` | — | `107 / 118` | `0.0816 ± 0.0027` | `0.1180 ± 0.0051` | `0.1809 ± 0.0063` | `0.0453 ± 0.0016` | `0.0548 ± 0.0022` | `0.0677 ± 0.0024` |
| **Beauty** | **`DirectAU`** | `0.5` | `198 / 209` | **`0.1003 ± 0.0019`** | **`0.1401 ± 0.0016`** | **`0.2068 ± 0.0016`** | **`0.0583 ± 0.0008`** | **`0.0687 ± 0.0006`** | **`0.0824 ± 0.0005`** |
| **Gowalla** | `BPR` | — | `107 / 118` | `0.0943 ± 0.0006` | `0.1375 ± 0.0008` | `0.2216 ± 0.0026` | `0.0688 ± 0.0008` | `0.0812 ± 0.0008` | `0.1016 ± 0.0010` |
| **Gowalla** | **`DirectAU`** | `5.0` | `115 / 126` | **`0.1382 ± 0.0010`** | **`0.2001 ± 0.0014`** | **`0.3127 ± 0.0017`** | **`0.0983 ± 0.0010`** | **`0.1161 ± 0.0011`** | **`0.1436 ± 0.0012`** |
| **Yelp2018** | `BPR` | — | `105 / 116` | `0.0427 ± 0.0007` | `0.0710 ± 0.0009` | `0.1324 ± 0.0014` | `0.0344 ± 0.0008` | `0.0438 ± 0.0009` | `0.0616 ± 0.0010` |
| **Yelp2018** | **`DirectAU`** | `1.0` | `95 / 106` | **`0.0694 ± 0.0011`** | **`0.1099 ± 0.0009`** | **`0.1934 ± 0.0011`** | **`0.0561 ± 0.0010`** | **`0.0696 ± 0.0010`** | **`0.0937 ± 0.0009`** |

- **Mức cải thiện tương đối của DirectAU so với BPRMF dưới cùng giao thức công bằng:**
  - **Beauty** (`22,363` users / `12,101` items): **`+18.7%`** `Recall@20` (`0.1180 -> 0.1401`), **`+25.3%`** `NDCG@20` (`0.0548 -> 0.0687`).
  - **Gowalla** (`29,858` users / `40,981` items): **`+45.5%`** `Recall@20` (`0.1375 -> 0.2001`), **`+43.1%`** `NDCG@20` (`0.0812 -> 0.1161`).
  - **Yelp2018** (`31,668` users / `38,048` items): **`+54.9%`** `Recall@20` (`0.0710 -> 0.1099`), **`+58.7%`** `NDCG@20` (`0.0438 -> 0.0696`).
- Chi tiết toàn bộ 30 lượt chạy từng seed được lưu tại [`final/benchmark_results/all_datasets_seed_results.csv`](final/benchmark_results/all_datasets_seed_results.csv).

#### B. Đối Chiếu Chi Tiết: Kết Quả Tái Lập vs Bài Báo Gốc (Kiểm Định Sai Lệch)

##### 1. Đối chiếu toàn bộ 36 chỉ số với Table 2 ([`ref/DirectAU.pdf`](ref/DirectAU.pdf), trang 6)

| Bộ Dữ Liệu | Độ Đo | `BPRMF` (Tự chạy) | `BPRMF` (Bài báo) | Sai lệch $\Delta$ (`BPR`) | `DirectAU` (Tự chạy) | `DirectAU` (Bài báo) | Sai lệch $\Delta$ (`DirectAU`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Beauty** | `Recall@10` | `0.0816` | `0.0806` | `+0.0010 (+1.26%)` | `0.1003` | `0.1002` | `+0.0001 (+0.07%)` |
| **Beauty** | `Recall@20` | `0.1180` | `0.1153` | `+0.0027 (+2.38%)` | `0.1401` | `0.1400` | `+0.0001 (+0.05%)` |
| **Beauty** | `Recall@50` | `0.1809` | `0.1763` | `+0.0046 (+2.60%)` | `0.2068` | `0.2062` | `+0.0006 (+0.31%)` |
| **Beauty** | `NDCG@10` | `0.0453` | `0.0444` | `+0.0009 (+2.12%)` | `0.0583` | `0.0582` | `+0.0001 (+0.24%)` |
| **Beauty** | `NDCG@20` | `0.0548` | `0.0534` | `+0.0014 (+2.63%)` | `0.0687` | `0.0686` | `+0.0001 (+0.14%)` |
| **Beauty** | `NDCG@50` | `0.0677` | `0.0658` | `+0.0019 (+2.82%)` | `0.0824` | `0.0820` | `+0.0004 (+0.46%)` |
| **Gowalla** | `Recall@10` | `0.0943` | `0.0866` | `+0.0077 (+8.87%)` | `0.1382` | `0.1394` | `-0.0012 (-0.83%)` |
| **Gowalla** | `Recall@20` | `0.1375` | `0.1263` | `+0.0112 (+8.88%)` | `0.2001` | `0.2014` | `-0.0013 (-0.66%)` |
| **Gowalla** | `Recall@50` | `0.2216` | `0.2040` | `+0.0176 (+8.64%)` | `0.3127` | `0.3127` | `0.0000 (0.00%)` |
| **Gowalla** | `NDCG@10` | `0.0688` | `0.0622` | `+0.0066 (+10.63%)` | `0.0983` | `0.0991` | `-0.0008 (-0.76%)` |
| **Gowalla** | `NDCG@20` | `0.0812` | `0.0736` | `+0.0076 (+10.26%)` | `0.1161` | `0.1170` | `-0.0009 (-0.73%)` |
| **Gowalla** | `NDCG@50` | `0.1016` | `0.0926` | `+0.0090 (+9.77%)` | `0.1436` | `0.1442` | `-0.0006 (-0.40%)` |
| **Yelp2018** | `Recall@10` | `0.0427` | `0.0416` | `+0.0011 (+2.70%)` | `0.0694` | `0.0684` | `+0.0010 (+1.43%)` |
| **Yelp2018** | `Recall@20` | `0.0710` | `0.0693` | `+0.0017 (+2.42%)` | `0.1099` | `0.1096` | `+0.0003 (+0.28%)` |
| **Yelp2018** | `Recall@50` | `0.1324` | `0.1293` | `+0.0031 (+2.37%)` | `0.1934` | `0.1935` | `-0.0001 (-0.04%)` |
| **Yelp2018** | `NDCG@10` | `0.0344` | `0.0335` | `+0.0009 (+2.64%)` | `0.0561` | `0.0553` | `+0.0008 (+1.44%)` |
| **Yelp2018** | `NDCG@20` | `0.0438` | `0.0428` | `+0.0010 (+2.43%)` | `0.0696` | `0.0691` | `+0.0005 (+0.68%)` |
| **Yelp2018** | `NDCG@50` | `0.0616` | `0.0602` | `+0.0014 (+2.40%)` | `0.0937` | `0.0933` | `+0.0004 (+0.46%)` |

*(Ghi chú: cột tự chạy là trung bình qua 5 seeds; hiệu $\Delta$ tính trên giá trị chính xác trước khi làm tròn 4 chữ số).*

##### 2. Đối chiếu độ nhạy $\gamma$ trên cả 3 tập (`all_datasets_gamma_sensitivity.csv`, 1 seed) vs Figure 6a–c (5 seeds)

| Bộ Dữ Liệu | $\gamma$ | `Recall@20` (Tự chạy) | `Recall@20` (Fig. 6) | $\Delta$ `Recall@20` | `NDCG@20` (Tự chạy) | `NDCG@20` (Fig. 6) | $\Delta$ `NDCG@20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Beauty | `0.2` | `0.1214` | `0.1248` | `-0.0034` | `0.0563` | `0.0574` | `-0.0011` |
| **Beauty** | **`0.5`** | **`0.1393`** | **`0.1400`** | `-0.0007` | **`0.0681`** | **`0.0686`** | `-0.0005` |
| Beauty | `1` | `0.1355` | `0.1344` | `+0.0011` | `0.0671` | `0.0671` | `+0.0000` |
| Beauty | `2` | `0.1298` | `0.1266` | `+0.0032` | `0.0648` | `0.0635` | `+0.0013` |
| Beauty | `5` | `0.1036` | `0.1030` | `+0.0006` | `0.0520` | `0.0507` | `+0.0013` |
| Beauty | `10` | `0.0772` | `0.0874` | `-0.0102` | `0.0384` | `0.0436` | `-0.0052` |
| Gowalla | `0.2` | `0.1129` | `0.0331` | `+0.0798` | `0.0657` | `0.0200` | `+0.0457` |
| Gowalla | `0.5` | `0.1578` | `0.1535` | `+0.0043` | `0.0933` | `0.0893` | `+0.0040` |
| Gowalla | `1` | `0.1811` | `0.1809` | `+0.0002` | `0.1079` | `0.1051` | `+0.0028` |
| Gowalla | `2` | `0.1955` | `0.1956` | `-0.0001` | `0.1149` | `0.1144` | `+0.0005` |
| **Gowalla** | **`5`** | **`0.1994`** | **`0.2014`** | `-0.0020` | **`0.1153`** | **`0.1170`** | `-0.0017` |
| Gowalla | `10` | `0.1911` | `0.1892` | `+0.0019` | `0.1095` | `0.1080` | `+0.0015` |
| Yelp2018 | `0.2` | `0.0505` | `0.0512` | `-0.0007` | `0.0310` | `0.0305` | `+0.0005` |
| Yelp2018 | `0.5` | `0.0960` | `0.0986` | `-0.0026` | `0.0602` | `0.0610` | `-0.0008` |
| **Yelp2018** | **`1`** | **`0.1084`** | **`0.1096`** | `-0.0012` | **`0.0683`** | **`0.0691`** | `-0.0008` |
| Yelp2018 | `2` | `0.1087` | `0.1099` | `-0.0012` | `0.0688` | `0.0690` | `-0.0002` |
| Yelp2018 | `5` | `0.0996` | `0.1009` | `-0.0013` | `0.0622` | `0.0630` | `-0.0008` |
| Yelp2018 | `10` | `0.0870` | `0.0870` | `+0.0000` | `0.0535` | `0.0532` | `+0.0003` |

##### 3. Kết luận kiểm định & giải thích nguyên nhân sai lệch
- **Tiền xử lý dữ liệu (Table 1):** Khớp **100%** (sai lệch `0%`) về số lượng Users, Items và Interactions trên cả 3 tập dữ liệu (`Beauty`, `Gowalla`, `Yelp2018`).
- **`DirectAU` (Table 2 — 18 chỉ số):** **Không có sai lệch hệ thống.** Có **17/18 chỉ số nằm gọn trong $\pm 1\sigma$** (và **18/18 trong $\pm 2\sigma$**) của phân phối 5 seeds; độ lệch tuyệt đối lớn nhất chỉ **`0.0013`** (`-0.83%` đến `+1.44%`), hoàn toàn do biến thiên ngẫu nhiên của 5 seeds (`RO_RS` split + khởi tạo trọng số + xáo trộn batch) và khác biệt phiên bản PyTorch/CUDA.
- **`BPRMF` (Table 2 — 18 chỉ số):** Cao hơn nhẹ bài báo trên `Beauty` (`+1.26%` đến `+2.82%`, 6/6 chỉ số vẫn trong $\pm 1\sigma$), `Yelp2018` (`+2.37%` đến `+2.70%`), và **cao hơn đáng kể trên `Gowalla` (`+8.64%` đến `+10.63%`, `+0.0066` đến `+0.0176`)**. Nguyên nhân kỹ thuật:
  1. Bài báo dò `weight_decay` trong `[0, 1e-8, 1e-6, 1e-4]` và không công bố siêu tham số riêng của `BPRMF` trong repo; trong khi thực nghiệm này cố định cùng `weight_decay = 1e-6`, `batch_size` (`256/1024/1024`), và `lr = 1e-3` cho cả `BPR` và `DirectAU` để so sánh công bằng trên một cấu hình chuẩn.
  2. `RecBole` mặc định tính `BPRLoss` bằng `-log(1e-10 + sigmoid(pos - neg))`, còn notebook dùng `F.softplus(neg - pos)` ổn định số học hơn và lấy mẫu âm ngẫu nhiên lại mỗi epoch với bộ loại trừ toàn bộ tương tác dương tập train.
  - Việc baseline `BPRMF` trong thực nghiệm này mạnh hơn mức bài báo công bố càng khẳng định phần vượt trội của `DirectAU` (`+18.7%` đến `+58.7%`) là thực chất.
- **Độ nhạy $\gamma$ (Fig. 6a–c) & Ablation Study (Fig. 5):**
  - Đường cong thực nghiệm tái lập sát cả 3 đồ thị Figure 6: đỉnh **`γ* = 0.5`** trên `Beauty` (`ΔR@20 = -0.0007`, `ΔN@20 = -0.0005`), **`γ* = 5.0`** trên `Gowalla` (`ΔR@20 = -0.0020`, `ΔN@20 = -0.0017`), và vùng đỉnh phẳng **`γ ∈ [1.0, 2.0]`** trên `Yelp2018` (`γ = 1.0`: `R@20 = 0.1084`, `N@20 = 0.0683` vs `γ = 2.0`: `0.1087` / `0.0688`).
  - Tại sao chọn **`γ* = 1.0`** trên vùng đỉnh phẳng của `Yelp2018`? Đây là **điểm khuỷu tay (elbow point)**: `l_uniform` gần như đã bão hòa ở `-3.7161` (tăng lên `γ = 2` chỉ cải thiện thêm `-0.1034` nhưng làm `l_align` xấu đi `+15.2%` từ `0.9123` lên `1.0511`), đồng thời `γ = 1.0` hội tụ nhanh hơn gần **1.8 lần** (Epoch `62` vs `110`) và khớp chuẩn Table 2 bài báo.
  - Sai lệch lớn hơn ở các điểm cực biên (`Beauty` `γ = 10.0`: `-0.0102`; `Gowalla` `γ = 0.2`: `+0.0798`) do khảo sát $\gamma$ chạy 1 seed (`PRIMARY_SEED = 0`) tại vùng bất ổn/gần sụp đổ biểu diễn. Ngoài ra, phần Ablation Study (`50` epochs) kiểm chứng hiện tượng Dimensional Collapse trên **Beauty** thay vì **Yelp2018** như Figure 5 của bài báo.

#### C. Ablation Study, Độ nhạy $\gamma$ (3 tập), Case Study Top-10/20/50 & Hình học $\mathbb{S}^{63}$ (3 tập)
- **Ablation Study trên Beauty (`beauty_ablation_history.csv`, `50` epochs, `100%` users = `22,363`, `PRIMARY_SEED = 0`):**
  - `align_only` ($\gamma = 0$): $l_{\text{align}}$ giảm từ `2.0077` (Epoch 0) xuống `0.0473` (Epoch 50), nhưng $\exp(l_{\text{uniform}})$ tăng vọt gấp **39.7 lần** (từ `0.0238` lên `0.9467`), gây sụp đổ biểu diễn (Dimensional Collapse) làm `Valid NDCG@20` đạt đỉnh ngắn tại `0.0176` (Epoch 3) rồi tụt xuống `0.0094` (Epoch 50).
  - `uniform_only`: Giữ $\exp(l_{\text{uniform}}) \approx 0.0209$ nhưng $l_{\text{align}}$ đứng yên quanh `1.9995`, khiến `Valid NDCG@20` chỉ đạt `0.0019` ở Epoch 50.
  - `directau` ($\gamma = 0.5$): Giữ ổn định độ đồng đều ($\exp(l_{\text{uniform}}) \approx 0.0237$) trong khi kéo $l_{\text{align}}$ xuống `0.7567`, giúp `Valid NDCG@20` tăng trưởng bền vững lên **`0.0588`** và `Valid Recall@20` đạt **`0.1235`** ở Epoch 50.

- **Khảo sát độ nhạy $\gamma$ trên cả 3 tập (`all_datasets_gamma_sensitivity.csv`, Early Stopping trên `100%` users, `PRIMARY_SEED = 0`):**

  | Bộ Dữ Liệu | $\gamma$ | Best Epoch | Valid NDCG@20 | Test Recall@20 | Test NDCG@20 | $l_{\text{align}}$ | $l_{\text{uniform}}$ |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | Beauty | `0.2` | `56` | `0.0558` | `0.1214` | `0.0563` | `0.4028` | `-2.3838` |
  | **Beauty** | **`0.5`** | **`198`** | **`0.0696`** | **`0.1393`** | **`0.0681`** | `0.7071` | `-3.7471` |
  | Beauty | `1` | `203` | `0.0684` | `0.1355` | `0.0671` | `0.7594` | `-3.8250` |
  | Beauty | `2` | `253` | `0.0649` | `0.1298` | `0.0648` | `0.7959` | `-3.8529` |
  | Beauty | `5` | `146` | `0.0520` | `0.1036` | `0.0520` | `0.8416` | `-3.8650` |
  | Beauty | `10` | `115` | `0.0390` | `0.0772` | `0.0384` | `0.8912` | `-3.8683` |
  | Gowalla | `0.2` | `32` | `0.0639` | `0.1129` | `0.0657` | `0.2525` | `-2.3324` |
  | Gowalla | `0.5` | `89` | `0.0895` | `0.1578` | `0.0933` | `0.5981` | `-3.5136` |
  | Gowalla | `1` | `173` | `0.1032` | `0.1811` | `0.1079` | `0.7512` | `-3.7397` |
  | Gowalla | `2` | `129` | `0.1101` | `0.1955` | `0.1149` | `0.8612` | `-3.8199` |
  | **Gowalla** | **`5`** | **`105`** | **`0.1113`** | **`0.1994`** | **`0.1153`** | `0.9729` | `-3.8571` |
  | Gowalla | `10` | `95` | `0.1064` | `0.1911` | `0.1095` | `1.0412` | `-3.8665` |
  | Yelp2018 | `0.2` | `17` | `0.0300` | `0.0505` | `0.0310` | `0.1605` | `-1.7351` |
  | Yelp2018 | `0.5` | `38` | `0.0587` | `0.0960` | `0.0602` | `0.6596` | `-3.3351` |
  | **Yelp2018** | **`1`** | **`62`** | **`0.0667`** | **`0.1084`** | **`0.0683`** | `0.9123` | `-3.7161` |
  | Yelp2018 | `2` | `110` | `0.0675` | `0.1087` | `0.0688` | `1.0511` | `-3.8195` |
  | Yelp2018 | `5` | `120` | `0.0614` | `0.0996` | `0.0622` | `1.1679` | `-3.8591` |
  | Yelp2018 | `10` | `77` | `0.0524` | `0.0870` | `0.0535` | `1.2324` | `-3.8681` |

  - **Quy luật phụ thuộc mật độ:** `Beauty` rất thưa (`8.88` tương tác/user, `batch_size = 256`) chỉ cần **`γ* = 0.5`**; trong khi `Gowalla` (`34.41` tương tác/user) và `Yelp2018` (`49.31` tương tác/user, `batch_size = 1024`) có lực kéo alignment mạnh hơn nhiều nên cần trọng số uniformity lớn hơn (**`γ* = 5.0`** trên `Gowalla` và **`γ* = 1.0`** trên `Yelp2018`).

- **Minh họa gợi ý Top-10 / Top-20 / Top-50 trên `512` `eval_users` cho cả 3 tập (`all_datasets_topk_hit_summary.csv`, `all_datasets_topk_comparison.csv`):**

  | Bộ Dữ Liệu | Mốc Top-K | `BPR` Hit Rate (Tổng Hits) | `DirectAU` Hit Rate (Tổng Hits) | DirectAU Thắng / BPR Thắng / Hòa |
  | :--- | :---: | :---: | :---: | :---: |
  | Beauty | `Top-10` | `8.20%` (`43` Hits) | **`9.77%` (`52` Hits)** | `21 / 13 / 478` |
  | Beauty | `Top-20` | `11.91%` (`64` Hits) | **`13.28%` (`73` Hits)** | `25 / 17 / 470` |
  | Beauty | `Top-50` | `16.99%` (`98` Hits) | **`20.90%` (`121` Hits)** | `38 / 15 / 459` |
  | Gowalla | `Top-10` | `18.55%` (`114` Hits) | **`26.56%` (`167` Hits)** | `94 / 52 / 366` |
  | Gowalla | `Top-20` | `26.95%` (`181` Hits) | **`37.11%` (`260` Hits)** | `120 / 60 / 332` |
  | Gowalla | `Top-50` | `41.80%` (`316` Hits) | **`52.15%` (`422` Hits)** | `145 / 68 / 299` |
  | Yelp2018 | `Top-10` | `18.36%` (`113` Hits) | **`22.85%` (`147` Hits)** | `74 / 43 / 395` |
  | Yelp2018 | `Top-20` | `24.80%` (`169` Hits) | **`32.81%` (`233` Hits)** | `108 / 53 / 351` |
  | Yelp2018 | `Top-50` | `38.48%` (`303` Hits) | **`51.37%` (`445` Hits)** | `153 / 51 / 308` |

  - **User tiêu biểu đứng đầu mỗi tập (`{ds}_showcase_users.json`):** `Beauty` User `11120` (`DirectAU` trúng `2 / 4 / 4` vs `BPR` `0 / 1 / 3` ở Top-10/20/50); `Gowalla` User `3836` (`DirectAU` `5 / 9 / 11` vs `BPR` `0 / 1 / 4`); `Yelp2018` User `19850` (`DirectAU` `4 / 5 / 7` vs `BPR` `1 / 3 / 4`).

- **Hình học không gian biểu diễn trên $\mathbb{S}^{63}$ (`all_datasets_embedding_geometry.csv`, `PRIMARY_SEED = 0`):**

  | Bộ Dữ Liệu | Phương Pháp | Cặp Test Dương | Positive Cosine (Mean ± Std) | Random Cosine (Mean ± Std) | Mean Chordal Dist² |
  | :--- | :--- | :---: | :---: | :---: | :---: |
  | Beauty | `BPR` | `24,868` | `0.2411 ± 0.2893` | `-0.0027 ± 0.1474` | `1.5178` |
  | **Beauty** | **`DirectAU`** | `24,868` | **`0.2531 ± 0.2680`** | `0.0055 ± 0.1364` | **`1.4934`** |
  | Gowalla | `BPR` | `91,039` | `0.6763 ± 0.2230` | `-0.0018 ± 0.2207` | `0.6473` |
  | **Gowalla** | **`DirectAU`** | `91,039` | `0.3640 ± 0.2266` | **`-0.0012 ± 0.1246`** | `1.2720` |
  | Yelp2018 | `BPR` | `143,637` | `0.7100 ± 0.2031` | `-0.0103 ± 0.2988` | `0.5799` |
  | **Yelp2018** | **`DirectAU`** | `143,637` | `0.4705 ± 0.2346` | **`-0.0016 ± 0.1436`** | `1.0590` |

  - Trên các tập dày như `Gowalla` và `Yelp2018`, `BPR` kéo góc cosine cặp dương lên cao (`0.68–0.71`) nhưng làm các cặp ngẫu nhiên bị phân tán rộng (`Random Cosine Std = 0.2207` và `0.2988`), trong khi **`DirectAU`** giữ các vector ngẫu nhiên trải đều gần trực giao quanh `0` (`Std = 0.1246` và `0.1436`), giúp phân tách xếp hạng tổng thể tốt hơn hẳn.

- **Tệp xuất ra tại `final/benchmark_results/`:**
  - *Tiền xử lý & thống kê tập:* `all_datasets_audit.csv`, `table1_dataset_stats.csv`, `all_datasets_split_stats.csv`, `all_datasets_degree_distributions.json`, `dataset_source_info.json`, cùng `<prefix>_preprocessing_audit.csv`, `<prefix>_split_stats.csv`.
  - *Huấn luyện & đối sánh 5 seeds:* `all_datasets_benchmark_results.csv`, `all_datasets_seed_results.csv`, `<prefix>_benchmark_results.csv`, `<prefix>_BPR_history.csv`, `<prefix>_DirectAU_history.csv`.
  - *Ablation & độ nhạy $\gamma$:* `beauty_ablation_history.csv`, `all_datasets_gamma_sensitivity.csv`, `<prefix>_gamma_sensitivity.csv`.
  - *Case Study Top-10/20/50 & hình học $\mathbb{S}^{63}$:* `all_datasets_topk_hit_summary.csv`, `all_datasets_topk_comparison.csv`, `all_datasets_embedding_geometry.csv`, cùng `<prefix>_showcase_users.json`, `<prefix>_topk_comparison.csv`, `<prefix>_embedding_geometry.json`.

#### D. Ứng dụng Tương tác Streamlit (`final/app.py`) gồm 6 Module
1. **Hình học Mặt cầu Đơn vị:** Mô phỏng tối ưu hóa trực tiếp trên $\mathbb{S}^1$ (2D) & $\mathbb{S}^2$ (3D xoay 360°) cho 4 chế độ (`Ngẫu nhiên`, `Chỉ Alignment`, `Chỉ Uniformity`, `DirectAU`) kèm biểu đồ diễn biến `l_align` & `l_uniform` theo từng bước gradient.
2. **Tiền xử lý Dữ liệu:** Nhật ký tải từ nguồn thống nhất, đối chiếu Table 1, chia tập 80/10/10 và phân phối bậc Long-Tail trên cả 3 tập.
3. **Động lực Học tập:** Tab 1 theo dõi đường cong hội tụ `NDCG@20`, `Recall@20` và quỹ đạo $(l_{\text{uniform}}, l_{\text{align}})$ thực nghiệm trên cả 3 tập; Tab 2 đối chiếu `BPRMF` vs `DirectAU` trên mặt phẳng Figure 4 (kèm tùy chọn bật thêm 6 baselines SOTA bài báo).
4. **Ablation Study & Độ nhạy $\gamma$:** Biểu đồ minh họa hiện tượng Dimensional Collapse trên `Beauty` và đối chiếu độ nhạy $\gamma$ (`Recall@20`/`NDCG@20` vs Figure 6 + đánh đổi `l_align`–`l_uniform` + đường kẻ chuẩn $\gamma^* \in \{0.5, 5, 1\}$) cho từng bộ dữ liệu **`Beauty`, `Gowalla`, `Yelp2018`**.
5. **Đối sánh Toàn diện (4 Tabs):** Tab 1 đối chứng trực tiếp 6 độ đo giữa Bài báo Table 2 và Thực nghiệm; Tab 2 so sánh `BPRMF` vs `DirectAU` theo ngưỡng `Top-10 / Top-20 / Top-50`; Tab 3 biểu đồ toàn khung mức cải thiện tương đối (`%`); Tab 4 biểu đồ toàn khung phân bố góc Cosine $\cos(\theta)$ trên $\mathbb{S}^{63}$ cho cả 3 tập.
6. **Hệ thống Gợi ý Top-K Thực tế:** Nạp checkpoint trực tiếp từ `final/model/` để gợi ý và kiểm tra Hit/Recall/NDCG theo thời gian thực cho cả **Beauty**, **Gowalla**, và **Yelp2018**.

---

### 5. Hướng Dẫn Chạy Mã Nguồn Cuối Kỳ (`final/`)

1. **Cài đặt các thư viện cần thiết (khuyến nghị bản PyTorch hỗ trợ CUDA cho GPU NVIDIA):**
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu130
   pip install numpy pandas scipy matplotlib plotly streamlit
   ```
   *(Thay `cu130` bằng phiên bản CUDA tương ứng với driver của máy nếu cần).*
2. **Chạy Notebook thực nghiệm (yêu cầu GPU NVIDIA):**
   Mở file [`final/process_and_benmark.ipynb`](final/process_and_benmark.ipynb) và bấm **Run All**. Notebook mặc định bật `REQUIRE_GPU = True` cùng `CUDAGraphTrainer` và `Adam(fused=True)` để khai thác tối đa GPU ở FP32, tự động chạy đủ **5 seeds `(0, 1, 2, 3, 4)`** với `lr = 1e-3`, `max_epochs = 300` + Early Stopping, cập nhật toàn bộ dữ liệu trong `final/dataset/`, trọng số mô hình trong `final/model/`, và bảng kết quả trong `final/benchmark_results/`.  
   - **Chạy độc lập nhanh:** Cả **Section 8** (Ablation + Độ nhạy $\gamma$ cho 3 tập, với `RESUME_EXISTING_RESULTS = True` & `REUSE_SECTION7_PRIMARY_SEED = True`) và **Section 9** (Top-10/20/50 & $\mathbb{S}^{63}$ cho 3 tập) đều có khối khởi tạo dự phòng hoàn chỉnh — có thể chạy thẳng từng cell trên kernel mới mà không cần chạy lại Section 7.
   - *(Nếu muốn chạy nhanh thử nghiệm 1 seed trên máy cá nhân, chỉ cần sửa dòng `SEEDS = (0,)` trong Cell 1).*
3. **Khởi chạy ứng dụng Streamlit cuối kỳ (nạp trực tiếp checkpoint & bảng kết quả đã huấn luyện):**
   ```bash
   streamlit run final/app.py
   ```