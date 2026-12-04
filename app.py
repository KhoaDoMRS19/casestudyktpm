import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split, cross_val_score  # [CẬP NHẬT] thêm cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score  # [CẬP NHẬT] thêm f1_score
import matplotlib.pyplot as plt  # [CẬP NHẬT] vẽ biểu đồ hệ số dạng thanh ngang
st.set_page_config(page_title="Dự đoán Thu nhập - Adult Census", page_icon="💰", layout="centered")

# show_spinner: hiện thông báo chờ khi huấn luyện lần đầu (KNN chạy cross-validation nên hơi lâu)
@st.cache_resource(show_spinner="Đang huấn luyện 3 mô hình lần đầu, vui lòng chờ khoảng 2-4 phút...")
def huan_luyen_mo_hinh():
    ten_cot = [
        'age', 'workclass', 'fnlwgt', 'education', 'education-num',
        'marital-status', 'occupation', 'relationship', 'race', 'sex',
        'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
    ]
    df_goc = pd.read_csv("adult.data", names=ten_cot, skipinitialspace=True, na_values='?')
    df_goc = df_goc.dropna().copy()

    edu_map = (
        df_goc[['education-num', 'education']]
        .drop_duplicates()
        .sort_values('education-num')
        .set_index('education-num')['education']
        .to_dict()
    )
    cot_chu = [
        'workclass', 'marital-status', 'occupation',
        'relationship', 'race', 'sex', 'native-country'
    ]
    lua_chon = {col: sorted(df_goc[col].unique().tolist()) for col in cot_chu}

    # Tiền xử lý dữ liệu (giống file đã cải tiến)
    df = df_goc.drop(['fnlwgt', 'education'], axis=1)
    df['income'] = df['income'].map({'<=50K': 0, '>50K': 1})
    df = pd.get_dummies(df, columns=cot_chu, drop_first=True, dtype=int)

    X = df.drop(['income'], axis=1)
    y = df['income']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cot_so = ['age', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[cot_so] = scaler.fit_transform(X_train[cot_so])
    X_test[cot_so] = scaler.transform(X_test[cot_so])

    # [MỚI] Mốc so sánh: đoán toàn bộ là <=50K
    diem_co_so = (y_test == 0).mean()

    # ---------- Mô hình 1: Logistic Regression ----------
    model_lor = LogisticRegression(max_iter=1000, random_state=42)
    model_lor.fit(X_train, y_train)
    du_doan_lor = model_lor.predict(X_test)

    # ---------- Mô hình 2: KNN ----------
    # [CẬP NHẬT] Chọn k bằng cross-validation trên tập Train (thay vì gán cứng k=15)
    # Danh sách k được mở rộng để thấy được đỉnh của đường cong
    danh_sach_k = [1, 3, 5, 7, 9, 11, 13, 15, 17, 21, 25, 31]
    diem_cv = []
    for k in danh_sach_k:
        diem_5_lan = cross_val_score(
            KNeighborsClassifier(n_neighbors=k, metric='euclidean'),
            X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1
        )
        diem_cv.append(diem_5_lan.mean())
    k_tot_nhat = danh_sach_k[diem_cv.index(max(diem_cv))]

    model_knn = KNeighborsClassifier(n_neighbors=k_tot_nhat, metric='euclidean')
    model_knn.fit(X_train, y_train)
    du_doan_knn = model_knn.predict(X_test)

    # ---------- Mô hình 3: MLP ----------
    # [CẬP NHẬT] max_iter tăng từ 30 lên 300 cho mạng đủ thời gian học
    model_mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation='relu',
        max_iter=300, early_stopping=True, random_state=42
    )
    model_mlp.fit(X_train, y_train)
    du_doan_mlp = model_mlp.predict(X_test)

    # [MỚI] Gom điểm Accuracy và F1 lớp >50K của 3 mô hình vào một bảng
    ten_knn = f"KNN (k={k_tot_nhat})"
    bang_diem = pd.DataFrame({
        'Mô hình': ["MLP - Mạng nơ-ron", "Logistic Regression", ten_knn],
        'Accuracy (%)': [
            round(accuracy_score(y_test, du_doan_mlp) * 100, 2),
            round(accuracy_score(y_test, du_doan_lor) * 100, 2),
            round(accuracy_score(y_test, du_doan_knn) * 100, 2)
        ],
        'F1 lớp >50K (%)': [
            round(f1_score(y_test, du_doan_mlp) * 100, 2),
            round(f1_score(y_test, du_doan_lor) * 100, 2),
            round(f1_score(y_test, du_doan_knn) * 100, 2)
        ]
    })

    # [MỚI] Hệ số Logistic Regression: 8 đặc trưng tăng và 8 đặc trưng giảm khả năng thu nhập cao nhất
    he_so = pd.Series(model_lor.coef_[0], index=X.columns).sort_values()
    he_so_noi_bat = pd.concat([he_so.head(8), he_so.tail(8)])

    # Key của dictionary là tên thuần, điểm số hiển thị riêng trong bảng đánh giá
    return {
        "models": {
            "MLP - Mạng nơ-ron": model_mlp,
            "Logistic Regression": model_lor,
            ten_knn: model_knn
        },
        "bang_diem": bang_diem,
        "diem_co_so": diem_co_so,
        "he_so_noi_bat": he_so_noi_bat,
        "scaler": scaler,
        "feature_columns": X.columns.tolist(),
        "cot_so": cot_so,
        "cot_chu": cot_chu,
        "edu_map": edu_map,
        "lua_chon": lua_chon
    }

data = huan_luyen_mo_hinh()

# ================= GIAO DIỆN TRANG WEB =================
st.title("💰 Demo Dự đoán Thu nhập (>50K USD/năm)")
st.caption("Đề tài cuối kỳ: Adult Census Income Classification")

# [MỚI] Phần đánh giá mô hình, thu gọn mặc định để không chiếm chỗ của form nhập liệu
with st.expander("📊 Xem đánh giá chất lượng 3 mô hình (trên tập Test)"):
    st.dataframe(data["bang_diem"], hide_index=True, use_container_width=True)
    st.caption(
        f"Mốc so sánh: một mô hình 'ngây thơ' đoán toàn bộ là <=50K cũng đạt accuracy "
        f"{data['diem_co_so'] * 100:.2f}% nhưng F1 lớp >50K bằng 0. "
        f"Vì dữ liệu mất cân bằng nên cần nhìn cả F1 của lớp >50K, không chỉ accuracy."
    )
    # [CẬP NHẬT] Tiêu đề đúng với cách chọn: 8 hệ số dương lớn nhất + 8 hệ số âm lớn nhất
    st.markdown("**8 đặc trưng làm tăng và 8 đặc trưng làm giảm khả năng thu nhập >50K nhiều nhất (hệ số Logistic Regression)**")
    st.caption("Thanh xanh: làm tăng khả năng thu nhập >50K. Thanh đỏ: làm giảm.")
    # [CẬP NHẬT] Thanh ngang, sắp xếp theo giá trị, hiện đủ tên đặc trưng (thay cho st.bar_chart)
    he_so_ve = data["he_so_noi_bat"].sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(he_so_ve.index, he_so_ve.values,
            color=['#C44E52' if v < 0 else '#55A868' for v in he_so_ve.values])
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Hệ số Logistic Regression')
    fig.tight_layout()
    st.pyplot(fig)

ten_model = st.selectbox("Chọn mô hình AI sử dụng:", list(data["models"].keys()))
model_dang_dung = data["models"][ten_model]

st.divider()
st.subheader("Nhập thông tin cá nhân cần dự đoán")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Độ tuổi (age)", min_value=17, max_value=90, value=35)
    education_num = st.selectbox(
        "Trình độ học vấn (education)",
        options=list(data["edu_map"].keys()),
        index=list(data["edu_map"].keys()).index(13),
        format_func=lambda x: f"Cấp {x} - {data['edu_map'][x]}"
    )
    hours_per_week = st.slider("Số giờ làm/tuần (hours-per-week)", 1, 99, 40)
    workclass = st.selectbox("Loại hình công việc (workclass)", data["lua_chon"]["workclass"])
    occupation = st.selectbox("Nghề nghiệp (occupation)", data["lua_chon"]["occupation"])
    sex = st.selectbox("Giới tính (sex)", data["lua_chon"]["sex"],
                       index=data["lua_chon"]["sex"].index("Male"))

with col2:
    marital_status = st.selectbox("Tình trạng hôn nhân (marital-status)", data["lua_chon"]["marital-status"],
                                  index=data["lua_chon"]["marital-status"].index("Married-civ-spouse"))
    relationship = st.selectbox("Vai trò gia đình (relationship)", data["lua_chon"]["relationship"])
    race = st.selectbox("Chủng tộc (race)", data["lua_chon"]["race"])
    native_country = st.selectbox(
        "Quốc gia (native-country)",
        data["lua_chon"]["native-country"],
        index=data["lua_chon"]["native-country"].index("United-States")
    )
    capital_gain = st.number_input("Lãi vốn trong năm (capital-gain)", min_value=0, max_value=100000, value=0, step=500)
    capital_loss = st.number_input("Lỗ vốn trong năm (capital-loss)", min_value=0, max_value=5000, value=0, step=100)

st.divider()

if st.button("🔍 Dự đoán thu nhập", type="primary", use_container_width=True):
    # =======================================================
    # LỚP KIỂM TRA LOGIC ĐẦU VÀO (INPUT VALIDATION) - giữ nguyên
    # =======================================================
    loi_logic = []
    canh_bao = []

    # 1. Các lỗi vô lý tuyệt đối -> Chặn đứng không cho dự đoán
    if sex == "Male" and relationship == "Wife":
        loi_logic.append("Giới tính Nam (Male) không thể có vai trò là Vợ (Wife).")
    if sex == "Female" and relationship == "Husband":
        loi_logic.append("Giới tính Nữ (Female) không thể có vai trò là Chồng (Husband).")
    if marital_status == "Never-married" and relationship in ["Husband", "Wife"]:
        loi_logic.append("Chưa từng kết hôn (Never-married) không thể là Vợ hoặc Chồng.")
    if marital_status in ["Divorced", "Widowed", "Separated"] and relationship in ["Husband", "Wife"]:
        loi_logic.append(f"Tình trạng '{marital_status}' mâu thuẫn với vai trò '{relationship}'.")
    if age - education_num < 6:
        loi_logic.append(
            f"Độ tuổi ({age}) không khớp với trình độ '{data['edu_map'][education_num]}' (quá trẻ để đạt bằng cấp này)."
        )

    # 2. Các trường hợp hiếm gặp -> Hiện cảnh báo vàng nhưng vẫn cho dự đoán tham khảo
    if education_num == 16 and age < 25:
        canh_bao.append("Rất hiếm trường hợp dưới 25 tuổi đã có bằng Tiến sĩ (Doctorate).")
    if hours_per_week > 80:
        canh_bao.append(f"Số giờ làm việc ({hours_per_week} giờ/tuần) cao bất thường.")

    if loi_logic:
        for loi in loi_logic:
            st.error(f"❌ Dữ liệu không hợp lệ: {loi}")
        st.stop()  # Dừng lại ngay đây, không chạy phần AI dự đoán bên dưới

    if canh_bao:
        for cb in canh_bao:
            st.warning(f"⚠️ Cảnh báo: {cb} Kết quả dự đoán chỉ mang tính tham khảo.")

    # =======================================================
    # PHẦN DỰ ĐOÁN CỦA AI (chỉ chạy khi vượt qua lớp kiểm tra)
    # =======================================================
    input_df = pd.DataFrame([{
        'age': age,
        'workclass': workclass,
        'education-num': education_num,
        'marital-status': marital_status,
        'occupation': occupation,
        'relationship': relationship,
        'race': race,
        'sex': sex,
        'capital-gain': capital_gain,
        'capital-loss': capital_loss,
        'hours-per-week': hours_per_week,
        'native-country': native_country
    }])

    input_encoded = pd.get_dummies(input_df, columns=data["cot_chu"], dtype=int)
    input_encoded = input_encoded.reindex(columns=data["feature_columns"], fill_value=0)
    input_encoded[data["cot_so"]] = data["scaler"].transform(input_encoded[data["cot_so"]])

    ket_qua = model_dang_dung.predict(input_encoded)[0]
    xac_suat_tren_50k = model_dang_dung.predict_proba(input_encoded)[0][1]

    if ket_qua == 1:
        st.success("### Kết quả: Thu nhập TRÊN 50.000 USD/năm (>50K)")
    else:
        st.info("### Kết quả: Thu nhập DƯỚI HOẶC BẰNG 50.000 USD/năm (<=50K)")

    st.write(f"**Xác suất đạt thu nhập >50K:** `{xac_suat_tren_50k * 100:.2f}%`")
    st.progress(float(xac_suat_tren_50k))
