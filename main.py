import pandas as pd

#Phần 1-2: đọc dữ liệu 

# 1. Đường dẫn tới file dữ liệu, file adult.data tải từ UCI
duong_dan = "adult.data"

# 2. Danh sách tên 15 cột (vì file gốc không ghi sẵn dòng tiêu đề)
ten_cot = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
]

# 3. Đọc dữ liệu vào bảng df
# skipinitialspace=True: tự xóa khoảng trắng thừa
# na_values='?': dấu '?' chính là ô bị thiếu dữ liệu
df = pd.read_csv(duong_dan, names=ten_cot, skipinitialspace=True, na_values='?')

print("Kích thước bảng (số dòng, số cột):", df.shape)
print("\n5 dòng đầu tiên của bảng:")
print(df.head())

# Phần 3: dọn dẹp dữ liệu

# 1. Xóa các dòng có ô trống (bị thiếu dữ liệu) - có ghi lại số dòng bị mất để đưa vào báo cáo
so_dong_truoc = df.shape[0]
df = df.dropna()
so_dong_mat = so_dong_truoc - df.shape[0]
print(f"\nĐã xóa {so_dong_mat} dòng thiếu dữ liệu ({so_dong_mat / so_dong_truoc * 100:.2f}% tổng số dòng)")

# 2. xóa 2 cột không cần thiết
# fnlwgt: trọng số lấy mẫu của điều tra dân số, không phải đặc trưng của cá nhân
# education: trùng thông tin với education-num (giữ lại dạng số)
df = df.drop(['fnlwgt', 'education'], axis=1)

# 3. Đổi cột mục tiêu income từ chữ sang số 0 và 1
# 0 = thu nhập <=50K, 1 = thu nhập >50K
df['income'] = df['income'].map({'<=50K': 0, '>50K': 1})

# 4. Đổi các cột chữ còn lại sang số 0/1 (One-Hot Encoding)
# Vì mô hình chỉ hiểu số, không hiểu chữ
cot_chu = [
    'workclass', 'marital-status', 'occupation',
    'relationship', 'race', 'sex', 'native-country'
]
df = pd.get_dummies(df, columns=cot_chu, drop_first=True, dtype=int)

print("\n--- SAU KHI DỌN DẸP ---")
print("Kích thước bảng mới (số dòng, số cột):", df.shape)
print("Tổng số ô còn bị thiếu:", df.isnull().sum().sum())

# Xem tỷ lệ 2 lớp để biết dữ liệu có mất cân bằng không
ty_le = df['income'].value_counts(normalize=True) * 100
print(f"\nTỷ lệ <=50K: {ty_le[0]:.2f}%  |  Tỷ lệ >50K: {ty_le[1]:.2f}%")

# Phần 4 (khúc 1): CHIA DỮ LIỆU và CHẠY MÔ HÌNH ĐẦU TIÊN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Tách bảng thành 2 phần:
# X = các cột thông tin của người (đầu vào), y = cột income (đáp án cần dự đoán)
X = df.drop(['income'], axis=1)
y = df['income']

# 2. Chia 80% Train, 20% Test 
# stratify=y: giữ tỷ lệ 2 nhóm thu nhập giống nhau ở cả train và test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Chuẩn hóa 5 cột số (Z-Norm): học thang đo trên Train rồi áp dụng cho cả Train và Test
cot_so = ['age', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()
X_train[cot_so] = scaler.fit_transform(X_train[cot_so])
X_test[cot_so] = scaler.transform(X_test[cot_so])

# mốc so sánh: đoán đại hết là <=50K 
# Nếu mô hình thật không hơn đáng kể mốc này thì mô hình chưa có giá trị
diem_co_so = (y_test == 0).mean()
print(f"\n[Mốc so sánh] Đoán toàn bộ là <=50K cũng đạt accuracy: {diem_co_so * 100:.2f} %")

# mô hình 1: Logistic Regression
model_lor = LogisticRegression(max_iter=1000, random_state=42)
model_lor.fit(X_train, y_train)

y_du_doan_lor = model_lor.predict(X_test)
diem_lor = accuracy_score(y_test, y_du_doan_lor)

print("\n--- KẾT QUẢ MÔ HÌNH 1: LOGISTIC REGRESSION ---")
print("Số người dùng để học (Train):", X_train.shape[0])
print("Số người dùng để thi (Test):", X_test.shape[0])
print("Độ chính xác (Accuracy):", round(diem_lor * 100, 2), "%")

# Phần 4 (khúc 2): KNN VÀ MLP
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score

# mô hình 2: KNN
# KNN cần chọn số láng giềng k. thử nhiều giá trị k rồi chọn k cho điểm cao nhất
# việc chọn k dùng cross-validation trên tập train, nên tập test vẫn "sạch"
# tập test chỉ dùng 1 lần duy nhất ở cuối để chấm điểm
print("\n--- ĐANG CHẠY MÔ HÌNH 2: KNN (chờ khoảng 1-3 phút) ---")

danh_sach_k = [1, 3, 5, 7, 9, 11, 13, 15, 17, 21, 25, 31]
danh_sach_diem_cv = []  # lưu điểm trung bình của từng k

for k in danh_sach_k:
    model_tam = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    # cross-validation: chia tập train làm 5 phần, lần lượt lấy 1 phần để kiểm tra, 4 phần để học
    # rồi lấy trung bình 5 lần
    diem_5_lan = cross_val_score(model_tam, X_train, y_train, cv=5,
                                 scoring='accuracy', n_jobs=-1)
    diem_tb = diem_5_lan.mean()
    danh_sach_diem_cv.append(diem_tb)
    print(f"KNN (k = {k}): Accuracy cross-validation = {round(diem_tb * 100, 2)} %")

# Lấy k có điểm cao nhất
diem_cv_tot_nhat = max(danh_sach_diem_cv)
k_tot_nhat = danh_sach_k[danh_sach_diem_cv.index(diem_cv_tot_nhat)]
print(f"--> K tốt nhất (chọn bằng cross-validation) là k = {k_tot_nhat}")

# Huấn luyện lại với k tốt nhất rồi mới chấm trên tập Test (1 lần duy nhất)
model_knn = KNeighborsClassifier(n_neighbors=k_tot_nhat, metric='euclidean')
model_knn.fit(X_train, y_train)
y_du_doan_knn = model_knn.predict(X_test)
diem_knn = accuracy_score(y_test, y_du_doan_knn)
print(f"Accuracy KNN (k = {k_tot_nhat}) trên tập Test:", round(diem_knn * 100, 2), "%")

# MÔ HÌNH 3: MLP (mạng nơ-ron)
print("\n--- ĐANG CHẠY MÔ HÌNH 3: MLP (MẠNG NƠ-RON) ---")

# - hidden_layer_sizes=(64, 32): 2 lớp ẩn, lớp đầu 64 nơ-ron, lớp sau 32 nơ-ron
# - max_iter=300: cho mạng tối đa 300 vòng học
# - early_stopping=True: tự dừng sớm nếu điểm không tăng nữa, đỡ tốn thời gian
model_mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    max_iter=300,
    early_stopping=True,
    random_state=42
)
model_mlp.fit(X_train, y_train)
y_du_doan_mlp = model_mlp.predict(X_test)
diem_mlp = accuracy_score(y_test, y_du_doan_mlp)
print("Độ chính xác MLP:", round(diem_mlp * 100, 2), "%")

# Phần 5: ĐÁNH GIÁ CHI TIẾT & VẼ BIỂU ĐỒ 
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, f1_score, ConfusionMatrixDisplay

# 1. In báo cáo chi tiết (precision, recall, f1) của từng mô hình
print("\n=== BẢNG ĐÁNH GIÁ CHI TIẾT: LOGISTIC REGRESSION ===")
print(classification_report(y_test, y_du_doan_lor, target_names=['<=50K', '>50K']))

print(f"\n=== BẢNG ĐÁNH GIÁ CHI TIẾT: KNN (k = {k_tot_nhat}) ===")
print(classification_report(y_test, y_du_doan_knn, target_names=['<=50K', '>50K']))

print("\n=== BẢNG ĐÁNH GIÁ CHI TIẾT: MLP (MẠNG NƠ-RON) ===")
print(classification_report(y_test, y_du_doan_mlp, target_names=['<=50K', '>50K']))

# 2. Bảng tổng hợp 3 mô hình: Accuracy và F1 của nhóm >50K
# Accuracy cao chưa chắc tốt vì dữ liệu lệch (đa số là <=50K)
# F1 của nhóm >50K cho biết mô hình có tìm ra được người thu nhập cao hay không
ten_mo_hinh = ['Logistic Regression', f'KNN (k={k_tot_nhat})', 'MLP']
du_doan_3_mo_hinh = [y_du_doan_lor, y_du_doan_knn, y_du_doan_mlp]
diem_acc = [diem_lor * 100, diem_knn * 100, diem_mlp * 100]
diem_f1 = [f1_score(y_test, d) * 100 for d in du_doan_3_mo_hinh]

bang_tong_hop = pd.DataFrame({
    'Mô hình': ten_mo_hinh,
    'Accuracy (%)': [round(d, 2) for d in diem_acc],
    'F1 lớp >50K (%)': [round(d, 2) for d in diem_f1]
})
print("\n=== BẢNG TỔNG HỢP 3 MÔ HÌNH ===")
print(bang_tong_hop.to_string(index=False))
print(f"(Mốc so sánh: đoán toàn bộ <=50K đạt accuracy {diem_co_so * 100:.2f} %, F1 lớp >50K = 0)")

# 3. Biểu đồ 1: Accuracy theo từng giá trị k của KNN (để thấy vì sao chọn k đó)
plt.figure(figsize=(8, 5))
plt.plot(danh_sach_k, [d * 100 for d in danh_sach_diem_cv], marker='o')
plt.xlabel('Giá trị k')
plt.ylabel('Accuracy cross-validation (%)')
plt.title('Accuracy vs. k trong KNN (Adult Census Income)')
plt.xticks(danh_sach_k)
plt.grid()
plt.savefig('bieu_do_1_knn.png', dpi=300)
plt.close()

# 4. Biểu đồ 2: So sánh Accuracy và F1 của 3 mô hình (cột cạnh nhau)
# Trục y bắt đầu từ 0 để sự chênh lệch giữa các cột không bị nhìn quá to
vi_tri = range(len(ten_mo_hinh))
do_rong = 0.35

plt.figure(figsize=(9, 5))
cot_acc = plt.bar([i - do_rong / 2 for i in vi_tri], diem_acc, do_rong,
                  label='Accuracy', color='#4C72B0')
cot_f1 = plt.bar([i + do_rong / 2 for i in vi_tri], diem_f1, do_rong,
                 label='F1 lớp >50K', color='#C44E52')
plt.xticks(list(vi_tri), ten_mo_hinh)
plt.ylim(0, 100)
plt.ylabel('Điểm (%)')
plt.title('So sánh 3 mô hình trên tập Adult Census Income')
plt.axhline(diem_co_so * 100, color='gray', linestyle=':', label='Mốc: đoán toàn bộ <=50K')
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
plt.tight_layout()

# Ghi số lên đầu mỗi cột cho dễ đọc
for cot in list(cot_acc) + list(cot_f1):
    plt.text(cot.get_x() + cot.get_width() / 2, cot.get_height() + 1,
             f'{cot.get_height():.1f}', ha='center', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('bieu_do_2_so_sanh.png', dpi=300)
plt.close()

# 5. Biểu đồ 3: Ma trận nhầm lẫn (confusion matrix) của 3 mô hình
# Cho thấy mô hình đoán đúng/sai bao nhiêu người ở mỗi nhóm
fig, truc = plt.subplots(1, 3, figsize=(15, 4.5))
for t, ten, du_doan in zip(truc, ten_mo_hinh, du_doan_3_mo_hinh):
    ConfusionMatrixDisplay.from_predictions(
        y_test, du_doan, display_labels=['<=50K', '>50K'],
        cmap='Blues', ax=t, colorbar=False
    )
    t.set_title(ten)
    t.set_xlabel('Dự đoán')
    t.set_ylabel('Thực tế')
plt.tight_layout()
plt.savefig('bieu_do_3_confusion_matrix.png', dpi=300)
plt.close()

# Phần 6: NHÓM NGƯỜI NÀO CÓ THU NHẬP CAO? 
# Dùng hệ số của Logistic Regression để trả lời câu hỏi này
# - Hệ số dương: đặc trưng này làm tăng khả năng thu nhập >50K
# - Hệ số âm: đặc trưng này làm giảm khả năng thu nhập >50K
# Các hệ số so sánh được với nhau vì cột số đã chuẩn hóa, cột one-hot chỉ có giá trị 0/1
he_so = pd.Series(model_lor.coef_[0], index=X.columns).sort_values()

print("\n=== 8 ĐẶC TRƯNG LÀM TĂNG KHẢ NĂNG THU NHẬP >50K ===")
print(he_so.tail(8)[::-1].round(3))
print("\n=== 8 ĐẶC TRƯNG LÀM GIẢM KHẢ NĂNG THU NHẬP >50K ===")
print(he_so.head(8).round(3))

# Biểu đồ 4: 16 đặc trưng mạnh nhất (xanh = tăng, đỏ = giảm)
plt.figure(figsize=(9, 6))
top = pd.concat([he_so.head(8), he_so.tail(8)])
plt.barh(top.index, top.values, color=['#C44E52' if v < 0 else '#55A868' for v in top.values])
plt.xlabel('Hệ số Logistic Regression')
plt.title('8 hệ số dương và 8 hệ số âm lớn nhất của Logistic Regression')
plt.axvline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig('bieu_do_4_he_so_lor.png', dpi=300)
plt.show()
