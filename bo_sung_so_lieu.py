# -*- coding: utf-8 -*-
"""
bo_sung_so_lieu.py - Tính các số liệu bổ sung cho báo cáo Adult Census Income.

Dùng ĐÚNG quy trình của main.py (xóa dòng thiếu, bỏ fnlwgt/education, one-hot drop_first,
chia 80/20 stratify random_state=42, chuẩn hóa Z-score 5 cột số, 3 mô hình cùng cấu hình),
và in thêm những số liệu main.py chưa in: thống kê dữ liệu thiếu, nhóm tham chiếu, tham số
chuẩn hóa, độ lệch chuẩn kiểm định chéo, kiểm định chéo dùng Pipeline, số vòng lặp, Precision/
Recall 4 chữ số, kiểm định McNemar, hệ số đầy đủ, thống kê khám phá và số dòng vi phạm quy tắc
kiểm tra logic của app.py.

Cách chạy (đặt cùng thư mục với main.py và adult.data):
    python bo_sung_so_lieu.py
    python bo_sung_so_lieu.py --data duong_dan/adult.data --json ket_qua.json
"""
import argparse, json, math
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="adult.data")
ap.add_argument("--json", default=None)
args = ap.parse_args()
out = {}

TEN_COT = ['age', 'workclass', 'fnlwgt', 'education', 'education-num', 'marital-status', 'occupation',
           'relationship', 'race', 'sex', 'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']
COT_CHU = ['workclass', 'marital-status', 'occupation', 'relationship', 'race', 'sex', 'native-country']
COT_SO = ['age', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
DS_K = [1, 3, 5, 7, 9, 11, 13, 15, 17, 21, 25, 31]

goc = pd.read_csv(args.data, names=TEN_COT, skipinitialspace=True, na_values='?')
sach = goc.dropna()
bi_xoa = goc[goc.isna().any(axis=1)]

# ---------- 1. Dữ liệu gốc, dữ liệu thiếu ----------
out['so_dong_goc'] = len(goc)
out['nhan_goc'] = goc.income.value_counts().to_dict()
out['nhan_sach'] = sach.income.value_counts().to_dict()
out['thieu_theo_cot'] = {c: int(v) for c, v in goc.isna().sum().items() if v > 0}
out['thieu_ca_workclass_va_occupation'] = int((goc.workclass.isna() & goc.occupation.isna()).sum())
out['never_worked_goc'] = int((goc.workclass == 'Never-worked').sum())
out['never_worked_thieu_occupation'] = bool(goc[goc.workclass == 'Never-worked'].occupation.isna().all())
out['ty_le_gt50k_dong_bi_xoa'] = float((bi_xoa.income == '>50K').mean() * 100)
out['ty_le_gt50k_dong_giu_lai'] = float((sach.income == '>50K').mean() * 100)
out['so_gia_tri_goc'] = {c: int(goc[c].nunique()) for c in TEN_COT}
out['khoang_gia_tri_goc'] = {c: [int(goc[c].min()), int(goc[c].max())] for c in COT_SO + ['fnlwgt']}
out['khoang_gia_tri_sach'] = {c: [int(sach[c].min()), int(sach[c].max())] for c in COT_SO}
out['ty_le_capital_gain_bang_0'] = float((sach['capital-gain'] == 0).mean() * 100)

# ---------- 2. Nhóm tham chiếu (drop_first) ----------
out['so_gia_tri_sach'] = {c: int(sach[c].nunique()) for c in COT_CHU}
out['nhom_tham_chieu'] = {c: sorted(sach[c].unique())[0] for c in COT_CHU}
out['dem_sach'] = {c: {k: int(v) for k, v in sach[c].value_counts().items()} for c in COT_CHU}
out['ty_le_gt50k_theo_gia_tri'] = {c: {k: float(v) for k, v in (sach.groupby(c).income.apply(lambda s: (s == '>50K').mean() * 100)).items()} for c in COT_CHU}

# ---------- 3. Thống kê khám phá (Bảng 1.2) ----------
def nhom(mask_dict):
    return {ten: [int(m.sum()), float((sach.income[m] == '>50K').mean() * 100)] for ten, m in mask_dict.items()}
e, a, h = sach['education-num'], sach.age, sach['hours-per-week']
out['kham_pha'] = {
    'Giới tính': nhom({'Nữ (Female)': sach.sex == 'Female', 'Nam (Male)': sach.sex == 'Male'}),
    'Tình trạng hôn nhân': nhom({'Married-civ-spouse': sach['marital-status'] == 'Married-civ-spouse',
                                 'Các tình trạng khác': sach['marital-status'] != 'Married-civ-spouse'}),
    'Học vấn (education-num)': nhom({'1–8: chưa tốt nghiệp THPT': e <= 8, '9: HS-grad': e == 9,
                                     '10–12: Some-college, Assoc': e.between(10, 12), '13: Bachelors': e == 13,
                                     '14–16: Masters, Prof-school, Doctorate': e >= 14}),
    'Tuổi': nhom({'17–24': a <= 24, '25–34': a.between(25, 34), '35–44': a.between(35, 44),
                  '45–54': a.between(45, 54), '55–64': a.between(55, 64), '65–90': a >= 65}),
    'Số giờ làm mỗi tuần': nhom({'1–34': h <= 34, '35–40': h.between(35, 40), '41–49': h.between(41, 49), '50–99': h >= 50}),
}

# ---------- 4. Quy tắc kiểm tra logic của app.py ----------
s = sach
out['vi_pham_quy_tac'] = {
    'Male_Wife': int(((s.sex == 'Male') & (s.relationship == 'Wife')).sum()),
    'Female_Husband': int(((s.sex == 'Female') & (s.relationship == 'Husband')).sum()),
    'NeverMarried_HusbandWife': int(((s['marital-status'] == 'Never-married') & s.relationship.isin(['Husband', 'Wife'])).sum()),
    'DivWidSep_HusbandWife': int((s['marital-status'].isin(['Divorced', 'Widowed', 'Separated']) & s.relationship.isin(['Husband', 'Wife'])).sum()),
    'Tuoi_tru_hocvan_duoi_6': int(((s.age - s['education-num']) < 6).sum()),
    'Doctorate_duoi_25': int(((s['education-num'] == 16) & (s.age < 25)).sum()),
    'Gio_lam_tren_80': int((s['hours-per-week'] > 80).sum()),
}

# ---------- 5. Pipeline giống main.py ----------
df = sach.drop(['fnlwgt', 'education'], axis=1).copy()
df['income'] = df['income'].map({'<=50K': 0, '>50K': 1})
df = pd.get_dummies(df, columns=COT_CHU, drop_first=True, dtype=int)
X, y = df.drop(['income'], axis=1), df['income']
out['kich_thuoc_sau_ma_hoa'] = list(df.shape)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train_goc = X_train.copy()
scaler = StandardScaler()
X_train = X_train.copy(); X_test = X_test.copy()
X_train[COT_SO] = scaler.fit_transform(X_train[COT_SO]); X_test[COT_SO] = scaler.transform(X_test[COT_SO])
out['train_test'] = [len(X_train), len(X_test)]
out['test_am_duong'] = [int((y_test == 0).sum()), int((y_test == 1).sum())]
out['moc_co_so'] = float((y_test == 0).mean() * 100)
out['chuan_hoa_mu'] = dict(zip(COT_SO, map(float, scaler.mean_)))
out['chuan_hoa_sigma'] = dict(zip(COT_SO, map(float, scaler.scale_)))

# Kiểm định chéo KNN: (a) đúng như main.py, (b) chuẩn hóa nằm trong Pipeline
cv_a, cv_b = {}, {}
ct = ColumnTransformer([('so', StandardScaler(), COT_SO)], remainder='passthrough')
for k in DS_K:
    d1 = cross_val_score(KNeighborsClassifier(n_neighbors=k, metric='euclidean'), X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    d2 = cross_val_score(Pipeline([('ct', ct), ('knn', KNeighborsClassifier(n_neighbors=k, metric='euclidean'))]),
                         X_train_goc, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    cv_a[k] = [float(d1.mean() * 100), float(d1.std() * 100)]
    cv_b[k] = [float(d2.mean() * 100), float(d2.std() * 100)]
    print(f"k={k:2d}: CV như main.py = {cv_a[k][0]:.2f} ± {cv_a[k][1]:.2f} | CV dùng Pipeline = {cv_b[k][0]:.2f} ± {cv_b[k][1]:.2f}")
k_tot = max(DS_K, key=lambda k: cv_a[k][0]); k_tot_pipe = max(DS_K, key=lambda k: cv_b[k][0])
out['cv_knn'] = cv_a; out['cv_knn_pipeline'] = cv_b; out['k_tot_nhat'] = k_tot; out['k_tot_nhat_pipeline'] = k_tot_pipe
out['cv_chenh_lech_max'] = max(abs(cv_a[k][0] - cv_b[k][0]) for k in DS_K)

lor = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
knn = KNeighborsClassifier(n_neighbors=k_tot, metric='euclidean').fit(X_train, y_train)
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=300, early_stopping=True, random_state=42).fit(X_train, y_train)
out['lr_so_vong_lap'] = int(lor.n_iter_[0])
out['mlp_so_epoch'] = int(mlp.n_iter_); out['mlp_val_tot_nhat'] = float(mlp.best_validation_score_ * 100)
du_doan = {'LR': lor.predict(X_test), 'KNN': knn.predict(X_test), 'MLP': mlp.predict(X_test)}
out['ket_qua'] = {}
for ten, p in du_doan.items():
    out['ket_qua'][ten] = dict(acc=accuracy_score(y_test, p) * 100, prec=precision_score(y_test, p) * 100,
                               rec=recall_score(y_test, p) * 100, f1=f1_score(y_test, p) * 100,
                               cm=confusion_matrix(y_test, p).tolist())
    r = out['ket_qua'][ten]
    print(f"{ten}: Accuracy {r['acc']:.2f} | Precision {r['prec']:.2f} | Recall {r['rec']:.2f} | F1 {r['f1']:.2f} | CM {r['cm']}")

# McNemar (kiểm định chính xác) cho từng cặp mô hình trên cùng tập kiểm tra
out['mcnemar'] = {}
for a1, a2 in (('LR', 'MLP'), ('LR', 'KNN'), ('KNN', 'MLP')):
    d1, d2 = du_doan[a1] == y_test.values, du_doan[a2] == y_test.values
    n12, n21 = int((d1 & ~d2).sum()), int((~d1 & d2).sum())
    pv = float(binomtest(n12, n12 + n21).pvalue)
    out['mcnemar'][f'{a1}-{a2}'] = [n12, n21, pv]
    print(f"McNemar {a1} vs {a2}: {a1} đúng/{a2} sai = {n12}, {a1} sai/{a2} đúng = {n21}, p = {pv:.3f}")

he_so = pd.Series(lor.coef_[0], index=X.columns)
out['he_so'] = {k: float(v) for k, v in he_so.items()}
out['he_so_8_duong'] = list(he_so.sort_values().tail(8)[::-1].index)
out['he_so_8_am'] = list(he_so.sort_values().head(8).index)
out['he_so_top16_tri_tuyet_doi'] = list(he_so.abs().sort_values().tail(16)[::-1].index)
print("8 hệ số dương lớn nhất:", {k: round(he_so[k], 3) for k in out['he_so_8_duong']})
print("8 hệ số âm lớn nhất:", {k: round(he_so[k], 3) for k in out['he_so_8_am']})
print("16 hệ số |w| lớn nhất:", {k: round(he_so[k], 3) for k in out['he_so_top16_tri_tuyet_doi']})
print("Số liệu khác:", json.dumps({k: out[k] for k in ('thieu_theo_cot', 'ty_le_gt50k_dong_bi_xoa', 'lr_so_vong_lap', 'mlp_so_epoch',
                                                      'mlp_val_tot_nhat', 'k_tot_nhat_pipeline', 'cv_chenh_lech_max', 'vi_pham_quy_tac')},
                                   ensure_ascii=False))
if args.json:
    json.dump(out, open(args.json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
