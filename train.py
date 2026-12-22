"""Latih klasifikasi cuaca 3 kelas (cerah, mendung, hujan): MobileNetV2 transfer learning + evaluasi."""
import json, numpy as np, tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

IMG, BATCH, D = (224, 224), 32, "data/split"
AUTOTUNE = tf.data.AUTOTUNE

train = tf.keras.utils.image_dataset_from_directory(f"{D}/train", image_size=IMG, batch_size=BATCH, seed=1)
val = tf.keras.utils.image_dataset_from_directory(f"{D}/val", image_size=IMG, batch_size=BATCH, shuffle=False)
test = tf.keras.utils.image_dataset_from_directory(f"{D}/test", image_size=IMG, batch_size=BATCH, shuffle=False)
class_names = train.class_names
json.dump(class_names, open("class_names.json", "w"))
print("Kelas:", class_names)

y_train = np.concatenate([y.numpy() for _, y in train])
cw = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_train)
class_weight = dict(enumerate(cw))
train, val, test = [d.prefetch(AUTOTUNE) for d in (train, val, test)]

aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomBrightness(0.25),
    tf.keras.layers.RandomContrast(0.2),
])
base = tf.keras.applications.MobileNetV2(input_shape=IMG + (3,), include_top=False, weights="imagenet")
base.trainable = False

inp = tf.keras.Input(IMG + (3,))
x = aug(inp)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)   # preprocessing ikut di dalam model
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
out = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inp, out)

cbs = [
    tf.keras.callbacks.ModelCheckpoint("weather_model.keras", monitor="val_accuracy", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
]

# Tahap 1: latih lapisan akhir saja
model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
h1 = model.fit(train, validation_data=val, epochs=10, class_weight=class_weight, callbacks=cbs)

# Tahap 2: fine-tuning 30 layer terakhir
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train, validation_data=val, epochs=15, class_weight=class_weight, callbacks=cbs)

# Grafik training (untuk laporan / PPT)
acc = h1.history["accuracy"] + h2.history["accuracy"]
vacc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
loss = h1.history["loss"] + h2.history["loss"]
vloss = h1.history["val_loss"] + h2.history["val_loss"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(acc, label="train"); ax[0].plot(vacc, label="validasi"); ax[0].set_title("Akurasi"); ax[0].legend()
ax[1].plot(loss, label="train"); ax[1].plot(vloss, label="validasi"); ax[1].set_title("Loss"); ax[1].legend()
for a in ax:
    a.axvline(len(h1.history["accuracy"]) - 0.5, ls="--", c="gray")
    a.set_xlabel("epoch (garis putus = mulai fine-tuning)")
plt.tight_layout(); plt.savefig("training_history.png", dpi=150); plt.close()

# Evaluasi pada test set (data yang TIDAK dipakai training/validasi)
model = tf.keras.models.load_model("weather_model.keras")
y_true = np.concatenate([y.numpy() for _, y in test])
y_pred = np.argmax(model.predict(test), axis=1)
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
ax.set_yticks(range(len(class_names)), class_names)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center")
ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)
print("Tersimpan: weather_model.keras, class_names.json, confusion_matrix.png, training_history.png")
