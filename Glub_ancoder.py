# -*- coding: utf-8 -*-

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping

# ----------------------------
# 0) Шляхи/налаштування
# ----------------------------
DATA_DIR = Path("data")                         # <- онови, якщо інше місце
CSV_10P = DATA_DIR / "kddcup.data_10_percent_corrected"  # ориг. файл з Kaggle
SAVE_DIR = Path("outputs_ae")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

## ----------------------------
# 1) Завантаження даних (робастне)
# ----------------------------
DATA_DIR = Path("data")  # <- за потреби змініть
CANDIDATE_NAMES = [
    "kddcup.data_10_percent_corrected",
    "kddcup.data_10_percent",                # інколи без "_corrected"
    "kddcup.data_10_percent_corrected.gz",
    "kddcup.data_10_percent.gz",
]

def find_kdd_file(base_dir: Path) -> Path:
    # 1) прямі кандидати в DATA_DIR
    for name in CANDIDATE_NAMES:
        p = base_dir / name
        if p.exists():
            return p
    # 2) рекурсивний пошук по проекту
    for p in base_dir.rglob("kddcup.data_10_percent*"):
        if p.is_file():
            return p
    # 3) пошук від кореня репозиторію (папка скрипта)
    root = Path(__file__).resolve().parent
    for p in root.rglob("kddcup.data_10_percent*"):
        if p.is_file():
            return p
    return Path()

CSV_10P = find_kdd_file(DATA_DIR)
if not CSV_10P.exists():
    raise FileNotFoundError(
        "Не знайдено файл 10% KDD'99. "
        "Скачайте з Kaggle (dataset: galaxyh/kdd-cup-1999-data) файл "
        "'kddcup.data_10_percent_corrected' (або *.gz) і покладіть у папку 'data/'.\n"
        f"Шукали у: {DATA_DIR.resolve()}"
    )

# Список колонок KDD’99 (41 фіча + label)
cols = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent",
    "hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login",
    "count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
    "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label"
]

# auto-detect стиснення
compression = "gzip" if CSV_10P.suffix == ".gz" else None
print(f"Завантажуємо файл: {CSV_10P} (compression={compression})")
df = pd.read_csv(CSV_10P, names=cols, compression=compression, header=None)


assert CSV_10P.exists(), f"Файл не знайдено: {CSV_10P}"
df = pd.read_csv(CSV_10P, names=cols)

# ----------------------------
# 2) Мапінг міток: normal→0, інше→1
# ----------------------------
df["label"] = (df["label"].astype(str).str.strip() != "normal.").astype(int)
print("Розподіл міток:", df["label"].value_counts().to_dict())

# ----------------------------
# 3) Train/test: train тільки з normal
# ----------------------------
df_normal = df[df["label"] == 0].copy()
df_attack = df[df["label"] == 1].copy()

# train/val/test пропорції для normal:
Xn_train, Xn_tmp = train_test_split(df_normal, test_size=0.4, random_state=RANDOM_STATE, shuffle=True)
Xn_val,  Xn_test = train_test_split(Xn_tmp,    test_size=0.5, random_state=RANDOM_STATE, shuffle=True)

# тестовий мікс: додаємо атак, щоб було на чому перевіряти
# візьмемо стільки атак, скільки нормалей у Xn_test (або менше, якщо не вистачає)
Xa_test = df_attack.sample(n=min(len(df_attack), len(Xn_test)), random_state=RANDOM_STATE)
df_train = Xn_train.copy()             # тільки нормальні для навчання
df_val   = Xn_val.copy()               # тільки нормальні для підбору порога
df_test  = pd.concat([Xn_test, Xa_test], axis=0).sample(frac=1.0, random_state=RANDOM_STATE)

print(f"Train normals: {len(df_train)}, Val normals: {len(df_val)}, Test mix: {len(df_test)}")

# ----------------------------
# 4) One-Hot + масштабування
# ----------------------------
categorical_cols = ["protocol_type", "service", "flag"]
numeric_cols = [c for c in cols if c not in categorical_cols + ["label"]]

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
scaler = StandardScaler(with_mean=True, with_std=True)

ct = ColumnTransformer(
    transformers=[
        ("cat", ohe, categorical_cols),
        ("num", scaler, numeric_cols),
    ],
    remainder="drop"
)

# Навчимо трансформер на TRAIN+VAL (тільки нормальні) — під задачу детекції це ок
ct.fit(pd.concat([df_train, df_val], axis=0))

def transform_frame(frame: pd.DataFrame):
    X = ct.transform(frame)
    y = frame["label"].values.astype(int)
    return X.astype(np.float32), y

X_train, y_train = transform_frame(df_train)
X_val,   y_val   = transform_frame(df_val)
X_test,  y_test  = transform_frame(df_test)

print("Розміри після OHE/Scale:")
print("X_train:", X_train.shape, "| X_val:", X_val.shape, "| X_test:", X_test.shape)

# ----------------------------
# 5) Глибокий автоенкодер (Keras Model API)
# ----------------------------
input_dim = X_train.shape[1]

# Вхідний символічний тензор (як у вашому поясненні про Input)
input_layer = Input(shape=(input_dim,), name="input")
# Кодувальник: 64 → 32 → bottleneck 4
x = Dense(64, activation="relu", name="enc_dense_64")(input_layer)
x = Dense(32, activation="relu", name="enc_dense_32")(x)
encoded = Dense(4, activation="linear", name="bottleneck")(x)   # 4-розмірний латент

# Декодувальник: 32 → 64 → output
x = Dense(32, activation="relu", name="dec_dense_32")(encoded)
x = Dense(64, activation="relu", name="dec_dense_64")(x)
decoded = Dense(input_dim, activation="sigmoid", name="recon")(x)

autoencoder = Model(inputs=input_layer, outputs=decoded, name="DeepAutoencoder")
encoder = Model(inputs=input_layer, outputs=encoded, name="Encoder")

autoencoder.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")

print(autoencoder.summary())

# ----------------------------
# 6) Навчання (на нормальних)
# ----------------------------
es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, min_delta=1e-5, verbose=1)

hist = autoencoder.fit(
    X_train, X_train,                       # AE вчиться відтворювати вхід
    validation_data=(X_val, X_val),
    epochs=50,
    batch_size=256,
    shuffle=True,
    callbacks=[es],
    verbose=2
)

# Збережемо криву лоса
plt.figure(figsize=(7,4))
plt.plot(hist.history["loss"], label="train")
plt.plot(hist.history["val_loss"], label="val")
plt.title("AE training loss")
plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.tight_layout()
plt.savefig(SAVE_DIR / "ae_loss.png", dpi=130)

# ----------------------------
# 7) Похибка реконструкції та поріг
# ----------------------------
# Реконструкційна помилка MSE по зразку
def recon_error(x, x_hat):
    return np.mean((x - x_hat)**2, axis=1)

# Валідаційні скори (на нормальних)
X_val_hat = autoencoder.predict(X_val, batch_size=1024, verbose=0)
val_scores = recon_error(X_val, X_val_hat)

# Виберемо поріг як, скажімо, 99-й перцентиль похибки на нормальних
threshold = float(np.percentile(val_scores, 99.0))
print(f"Підібраний поріг (99-й перцентиль на валідації): {threshold:.6g}")

# ----------------------------
# 8) Оцінка на тесті (аномалії = помилка > поріг)
# ----------------------------
X_test_hat = autoencoder.predict(X_test, batch_size=1024, verbose=0)
test_scores = recon_error(X_test, X_test_hat)
y_pred = (test_scores > threshold).astype(int)

print("\nЗвіт на тесті:")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=4, zero_division=0))

# Збережемо графік score vs threshold
plt.figure(figsize=(8,4))
plt.scatter(np.arange(len(test_scores)), test_scores, s=6, label="recon error")
plt.axhline(threshold, ls="--", color="C1", label=f"th={threshold:.4g}")
plt.title("Autoencoder: reconstruction error vs threshold")
plt.xlabel("sample idx"); plt.ylabel("MSE"); plt.legend(); plt.tight_layout()
plt.savefig(SAVE_DIR / "ae_scores.png", dpi=130)

# ----------------------------
# 9) Отримання закодованих ознак (bottleneck)
# ----------------------------
encoded_train_features = encoder.predict(X_train, batch_size=1024, verbose=0)
encoded_test_features  = encoder.predict(X_test,  batch_size=1024, verbose=0)

np.save(SAVE_DIR / "encoded_train.npy", encoded_train_features)
np.save(SAVE_DIR / "encoded_test.npy",  encoded_test_features)
print(f"\nЗакодовані ознаки збережено: {SAVE_DIR/'encoded_train.npy'}, {SAVE_DIR/'encoded_test.npy'}")

# Додатково: покажемо розподіл помилок реконструкції по класах
plt.figure(figsize=(7,4))
plt.hist(test_scores[y_test==0], bins=60, alpha=0.6, label="normal")
plt.hist(test_scores[y_test==1], bins=60, alpha=0.6, label="attack")
plt.axvline(threshold, ls="--", color="k", label="threshold")
plt.title("Reconstruction error distribution")
plt.xlabel("MSE"); plt.ylabel("count"); plt.legend(); plt.tight_layout()
plt.savefig(SAVE_DIR / "ae_score_hist.png", dpi=130)

print("\nГотово. Графіки та закодовані ознаки — у папці:", SAVE_DIR)
