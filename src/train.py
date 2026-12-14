"""
Klasifikasi penyakit daun kentang (dataset PLD) - transfer learning + konversi TFLite.

Contoh pakai:
    python train.py --arch mobilenetv2   --train data/PLD/Training --val data/PLD/Validation --test data/PLD/Testing
    python train.py --arch efficientnetb0 --train data/PLD/Training --val data/PLD/Validation --test data/PLD/Testing

Kalau tidak punya folder validation, hilangkan --val: 15% data train dipakai sebagai validasi.
Kedua arsitektur memakai pengaturan SAMA (seed, epoch, learning rate, augmentasi) agar perbandingan adil.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
IMG = (224, 224)

ap = argparse.ArgumentParser()
ap.add_argument("--arch", choices=["mobilenetv2", "efficientnetb0"], required=True)
ap.add_argument("--train", required=True)
ap.add_argument("--val", default=None)
ap.add_argument("--test", required=True)
ap.add_argument("--batch", type=int, default=16)  # naikkan ke 32 kalau GPU/RAM kuat
ap.add_argument("--epochs_head", type=int, default=10)
ap.add_argument("--epochs_ft", type=int, default=10)
ap.add_argument("--unfreeze", type=int, default=30)  # jumlah lapisan teratas yang dibuka saat fine-tuning
args = ap.parse_args()

tf.keras.utils.set_random_seed(SEED)
out_models = pathlib.Path("models"); out_models.mkdir(exist_ok=True)
out_res = pathlib.Path("results"); out_res.mkdir(exist_ok=True)


# ---------- Data ----------
def load(path, **kw):
    return tf.keras.utils.image_dataset_from_directory(
        path, image_size=IMG, batch_size=args.batch, label_mode="categorical", seed=SEED, **kw)

if args.val:
    train_ds = load(args.train, shuffle=True)
    val_ds = load(args.val, shuffle=False)
else:
    train_ds = load(args.train, validation_split=0.15, subset="training")
    val_ds = load(args.train, validation_split=0.15, subset="validation")
test_ds = load(args.test, shuffle=False)

class_names = train_ds.class_names  # urutan alfabetis; SAMA dengan urutan di file label Flutter
n_classes = len(class_names)
pathlib.Path(out_models / "labels.txt").write_text("\n".join(class_names))
print("Kelas:", class_names)

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomBrightness(0.1, value_range=(0, 255)),
])
train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y),
                        num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)


# ---------- Model ----------
def build(arch):
    shape = IMG + (3,)
    inp = tf.keras.Input(shape)  # input: piksel RGB 0-255 (float32), untuk KEDUA arsitektur
    if arch == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(input_shape=shape, include_top=False, weights="imagenet")
        x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)  # normalisasi ikut tersimpan di model
    else:
        base = tf.keras.applications.EfficientNetB0(input_shape=shape, include_top=False, weights="imagenet")
        x = inp  # EfficientNetB0 di Keras sudah punya normalisasi di dalamnya
    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out), base


model, base = build(args.arch)
cb = [tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss")]

# Tahap 1: feature extraction (base dibekukan)
model.compile(tf.keras.optimizers.Adam(1e-3), "categorical_crossentropy", ["accuracy"])
h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, callbacks=cb)

# Tahap 2: fine-tuning (buka lapisan teratas, BatchNorm tetap beku)
base.trainable = True
for layer in base.layers[:-args.unfreeze]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), "categorical_crossentropy", ["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_ft, callbacks=cb)

model.save(out_models / f"{args.arch}.keras")


# ---------- Evaluasi (Keras) ----------
y_true = np.concatenate([y.numpy().argmax(1) for _, y in test_ds])
y_pred = model.predict(test_ds).argmax(1)
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
print(classification_report(y_true, y_pred, target_names=class_names))
print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
results = {"arch": args.arch, "keras_accuracy": report["accuracy"], "report": report,
           "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(), "tflite": {}}


# ---------- Konversi TFLite + evaluasi ----------
def convert(mode):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode == "dynamic_range":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    elif mode == "float16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    return conv.convert()


def eval_tflite(blob):
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    i_in, i_out = interp.get_input_details()[0], interp.get_output_details()[0]
    correct = total = 0
    times = []
    for x, y in test_ds.unbatch().batch(1):
        interp.set_tensor(i_in["index"], x.numpy().astype(np.float32))
        t = time.perf_counter()
        interp.invoke()
        times.append(time.perf_counter() - t)
        correct += int(interp.get_tensor(i_out["index"]).argmax() == y.numpy().argmax())
        total += 1
    return correct / total, 1000 * float(np.mean(times))


for mode in ["float32", "dynamic_range", "float16"]:
    blob = convert(mode)
    path = out_models / f"{args.arch}_{mode}.tflite"
    path.write_bytes(blob)
    acc, ms = eval_tflite(blob)
    results["tflite"][mode] = {"size_mb": round(len(blob) / 1e6, 2), "accuracy": acc,
                               "ms_per_image_pc": round(ms, 2)}  # waktu di PC; untuk RQ2 ukur ulang di HP
    print(mode, results["tflite"][mode])

(out_res / f"{args.arch}.json").write_text(json.dumps(results, indent=2))
print("Selesai. Hasil ada di folder models/ dan results/")
