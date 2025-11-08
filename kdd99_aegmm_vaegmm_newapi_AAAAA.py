# -*- coding: utf-8 -*-

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_enable_xla_devices=false")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import regularizers as reg

from alibi_detect.models.tensorflow import eucl_cosim_features
from alibi_detect.od import OutlierAEGMM, OutlierVAEGMM
from alibi_detect.od.vaegmm import VAEGMM
import alibi_detect

tf.keras.backend.set_floatx('float32')
print("alibi-detect:", alibi_detect.__version__)

# ----- налаштування -----
np.random.seed(42); tf.random.set_seed(42)
try:
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
except Exception:
    pass

# ----- дані -----
DATA_DIR = Path("kdd99_10pct_processed")
CSV_PATH = DATA_DIR / "dataset_standardized.csv"
assert CSV_PATH.exists(), f"Файл не знайдено: {CSV_PATH}"

df = pd.read_csv(CSV_PATH)
assert 'label' in df.columns, "Очікується колонка 'label'"

X_all = df.drop(columns=['label']).values.astype('float32')
y_raw = df['label'].astype(str).str.strip()
y_all = (y_raw != 'normal.').astype(int)  # 0 normal, 1 attack

assert np.isfinite(X_all).all(), "Дані містять NaN/Inf!"

n_features = X_all.shape[1]
print("X:", X_all.shape, "| #features:", n_features)
print("Label dist:", dict(zip(*np.unique(y_all, return_counts=True))))

# Спочатку поділ, потім масштабування (щоб не тягнути leakage зі всіх даних)
Xn = X_all[y_all == 0]
Xa = X_all[y_all == 1]

Xn_train, Xn_tmp = train_test_split(Xn, test_size=0.4, random_state=42, shuffle=True)
Xn_val, Xn_test_norm = train_test_split(Xn_tmp, test_size=0.5, random_state=42, shuffle=True)
Xa_val = Xa[:len(Xn_val)]

# Масштабатор навчаємо ТІЛЬКИ на трен-нормалах
scaler = StandardScaler(with_mean=True, with_std=True)
scaler.fit(Xn_train)
Xn_train = scaler.transform(Xn_train)
Xn_val = scaler.transform(Xn_val)
Xn_test_norm = scaler.transform(Xn_test_norm)
Xa = scaler.transform(Xa)
Xa_val = scaler.transform(Xa_val)

N = 50_000
X_test = np.vstack([Xn_test_norm[:N], Xa[:N]])
y_test = np.hstack([
    np.zeros(min(N, len(Xn_test_norm)), dtype=int),
    np.ones(min(N, len(Xa)), dtype=int),
])

print("Train normal:", Xn_train.shape, "| Val normal:", Xn_val.shape,
      "| Val attacks:", Xa_val.shape, "| Test mix:", X_test.shape)

# ---------- УТИЛІТИ ----------

def sanitize_scores(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return np.zeros_like(arr, dtype=np.float64)
    med = np.median(arr[finite_mask])
    arr = np.nan_to_num(arr, nan=med, posinf=med, neginf=med)
    return arr

def _get_instance_scores(detector, X) -> np.ndarray:
    old_th = getattr(detector, "threshold", None)
    try:
        detector.threshold = float("inf")
        out = detector.predict(X, return_instance_score=True)
        sc = out["data"]["instance_score"]
        return sanitize_scores(sc)
    finally:
        detector.threshold = old_th

def choose_threshold_by_f1_gt(detector, Xn_val, Xa_val, grid_perc=None):
    if grid_perc is None:
        grid_perc = np.linspace(60.0, 99.5, 80)

    sc_n = _get_instance_scores(detector, Xn_val)
    sc_a = _get_instance_scores(detector, Xa_val)

    if np.allclose(np.std(sc_n), 0.0):
        sc_n = sc_n + np.random.normal(0.0, 1e-6, size=sc_n.shape)
    if np.allclose(np.std(sc_a), 0.0):
        sc_a = sc_a + np.random.normal(0.0, 1e-6, size=sc_a.shape)

    y_true = np.hstack([np.zeros_like(sc_n, dtype=int), np.ones_like(sc_a, dtype=int)])
    scores = np.hstack([sc_n, sc_a])

    def scan(base, src_name):
        best = dict(f1=-1.0, th=None, perc=None, src=src_name)
        for p in grid_perc:
            th = np.percentile(base, p)
            y_pred = (scores > th).astype(int)  # GT-полярність
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best["f1"]:
                best = dict(f1=f1, th=float(th), perc=float(p), src=src_name)
        return best

    best_n = scan(sc_n, "normal")
    best_a = scan(sc_a, "attack")
    best = best_n if best_n["f1"] >= best_a["f1"] else best_a

    if best["f1"] <= 0.0:
        th_fallback = float(np.median(sc_n))
        best = dict(f1=0.0, th=th_fallback, perc=np.nan, src="fallback")

    detector.threshold = float(best["th"])
    detector._polarity = "gt"
    return best

def predict_gt(detector, X, *, return_instance_score=True):
    out = detector.predict(X, return_instance_score=return_instance_score)
    sc = sanitize_scores(out["data"]["instance_score"])
    th = float(getattr(detector, "threshold", np.nan))
    out["data"]["is_outlier"] = (sc > th).astype(int)
    out["data"]["instance_score"] = sc
    return out

# =========================
# AEGMM (детектор) — стабілізація
# =========================
latent_dim_ae = 3
n_gmm_ae = 2
l2 = 3e-5

encoder_ae = tf.keras.Sequential([
    tf.keras.layers.InputLayer((n_features,)),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=reg.l2(l2)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg.l2(l2)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(latent_dim_ae, kernel_regularizer=reg.l2(l2)),
    tf.keras.layers.LayerNormalization(),
    tf.keras.layers.Lambda(lambda t: tf.clip_by_value(t, -6.0, 6.0)),
], name="enc_ae")

decoder_ae = tf.keras.Sequential([
    tf.keras.layers.InputLayer((latent_dim_ae,)),
    tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg.l2(l2)),
    tf.keras.layers.Dropout(0.1),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=reg.l2(l2)),
    tf.keras.layers.Dropout(0.1),
    tf.keras.layers.Dense(n_features, kernel_regularizer=reg.l2(l2)),
], name="dec_ae")

gmm_ae = tf.keras.Sequential([
    tf.keras.layers.InputLayer((latent_dim_ae + 2,)),
    tf.keras.layers.Dense(10, activation='tanh', kernel_regularizer=reg.l2(l2)),
    tf.keras.layers.Dense(n_gmm_ae, activation='softmax', kernel_regularizer=reg.l2(l2)),
], name="gmm_ae")

od_ae = OutlierAEGMM(
    threshold=None,
    encoder_net=encoder_ae,
    decoder_net=decoder_ae,
    gmm_density_net=gmm_ae,
    n_gmm=n_gmm_ae,
    recon_features=eucl_cosim_features,
    data_type='tabular'
)

print("\n[AEGMM] Training (detector.fit) with EarlyStopping & LR scheduling...")
callbacks = [
    # Якщо у твоїй версії підтримується монітор 'loss_ma' — лишаємо саме його
    tf.keras.callbacks.EarlyStopping(monitor='loss_ma', patience=3, min_delta=1e-4,
                                     restore_best_weights=False, verbose=1),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='loss_ma', factor=0.5, patience=2,
                                         min_delta=1e-4, cooldown=1, verbose=1),
    tf.keras.callbacks.TerminateOnNaN()
]

try:
    od_ae.fit(
        Xn_train,
        epochs=30,
        batch_size=256,
        verbose=True,
        callbacks=callbacks
    )
except TypeError:
    print("[AEGMM] fit(): callbacks не підтримуються -> тренуємо коротше без них")
    od_ae.fit(
        Xn_train,
        epochs=12,
        batch_size=256,
        verbose=True
    )

print("[AEGMM] Tune threshold by F1 (GT only) on validation MIX...")
best_ae = choose_threshold_by_f1_gt(od_ae, Xn_val, Xa_val)
print(f"[AEGMM] tuned threshold={best_ae['th']:.6f} (src={best_ae['src']}, perc≈{best_ae['perc']}), "
      f"F1@val={best_ae['f1']:.4f}  [polarity=gt]")

preds_ae = predict_gt(od_ae, X_test, return_instance_score=True)
y_pred_ae = preds_ae["data"]["is_outlier"].astype(int)
score_ae = preds_ae["data"]["instance_score"]

print("[AEGMM] F1@test:", f1_score(y_test, y_pred_ae, zero_division=0))
print("[AEGMM] CM@test:\n", confusion_matrix(y_test, y_pred_ae))
print("[AEGMM] Report@stop:\n", classification_report(y_test, y_pred_ae, digits=4, zero_division=0))

plt.figure(figsize=(7,4))
plt.scatter(np.arange(len(score_ae)), score_ae, s=8, label='instance score')
plt.axhline(od_ae.threshold, ls='--', label=f'th={od_ae.threshold:.3f}')
plt.title('AEGMM: instance score vs threshold (GT)')
plt.xlabel('sample idx'); plt.ylabel('score'); plt.legend(); plt.tight_layout()
plt.savefig("aegmm_scores.png", dpi=120)
print("[AEGMM] Plot saved -> aegmm_scores.png")

# =========================
# VAEGMM (стабільний блок)
# =========================
latent_dim_vae = 8
n_gmm_vae = 3
l2_v = 3e-5

encoder_base = tf.keras.Sequential([
    tf.keras.layers.InputLayer((n_features,)),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=reg.l2(l2_v)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg.l2(l2_v)),
    tf.keras.layers.BatchNormalization(),
], name="enc_base_vae")

decoder_vae = tf.keras.Sequential([
    tf.keras.layers.InputLayer((latent_dim_vae,)),
    tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg.l2(l2_v)),
    tf.keras.layers.Dropout(0.1),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=reg.l2(l2_v)),
    tf.keras.layers.Dropout(0.1),
    tf.keras.layers.Dense(n_features, kernel_regularizer=reg.l2(l2_v)),
], name="dec_vae")

gmm_vae = tf.keras.Sequential([
    tf.keras.layers.InputLayer((latent_dim_vae + 2,)),
    tf.keras.layers.Dense(10, activation='tanh', kernel_regularizer=reg.l2(l2_v)),
    tf.keras.layers.Dense(n_gmm_vae, activation='softmax', kernel_regularizer=reg.l2(l2_v)),
], name="gmm_vae")

vaegmm_model = VAEGMM(
    encoder_net=encoder_base,
    decoder_net=decoder_vae,
    gmm_density_net=gmm_vae,
    n_gmm=n_gmm_vae,
    latent_dim=latent_dim_vae,
    recon_features=eucl_cosim_features
)

od_vae = OutlierVAEGMM(
    vaegmm=vaegmm_model,
    threshold=None,
    data_type='tabular'
)

print("\n[VAEGMM] Training (detector.fit)...")
od_vae.fit(
    Xn_train,
    epochs=15,
    batch_size=256,
    verbose=True,
    callbacks=[tf.keras.callbacks.TerminateOnNaN(),
               tf.keras.callbacks.ReduceLROnPlateau(monitor='loss_ma', factor=0.5,
                                                    patience=2, min_delta=1e-4, cooldown=1, verbose=1)]
)

print("[VAEGMM] Tune threshold by F1 on validation MIX...")
best_v = choose_threshold_by_f1_gt(od_vae, Xn_val, Xa_val)
print(f"[VAEGMM] tuned threshold={best_v['th']:.6f} (src={best_v['src']}, perc≈{best_v['perc']}), "
      f"F1@val={best_v['f1']:.4f}  [polarity=gt]")

preds_v = predict_gt(od_vae, X_test, return_instance_score=True)
y_pred_v = preds_v["data"]["is_outlier"].astype(int)
score_v = preds_v["data"]["instance_score"]

print("[VAEGMM] F1@test:", f1_score(y_test, y_pred_v, zero_division=0))
print("[VAEGMM] CM@test:\n", confusion_matrix(y_test, y_pred_v))
print("[VAEGMM] Report@test:\n", classification_report(y_test, y_pred_v, digits=4, zero_division=0))

plt.figure(figsize=(7,4))
plt.scatter(np.arange(len(score_v)), score_v, s=8, label='instance score')
plt.axhline(od_vae.threshold, ls='--', label=f'th={od_vae.threshold:.3f}')
plt.title('VAEGMM: instance score vs threshold (GT)')
plt.xlabel('sample idx'); plt.ylabel('score'); plt.legend(); plt.tight_layout()
plt.savefig("vaegmm_scores.png", dpi=120)
print("[VAEGMM] Plot saved -> vaegmm_scores.png")

print("\nГотово.")
