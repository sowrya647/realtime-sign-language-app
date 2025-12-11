# train.py
import os
import numpy as np
import cv2
import mediapipe as mp
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf
from keras import layers, models, callbacks

# ==== PATH SETUP ====
DATA_DIR = r"E:\signlanguage\asl_dataset"
if not os.path.exists(DATA_DIR):
    raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.6)

X, y = [], []

print("\n📂 Scanning dataset:", DATA_DIR)
for label in sorted(os.listdir(DATA_DIR)):
    folder_path = os.path.join(DATA_DIR, label)
    if not os.path.isdir(folder_path):
        continue
    print(f"🔹 Label: {label}")
    for file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if res.multi_hand_landmarks:
            lm_list = []
            hand_landmarks = res.multi_hand_landmarks[0]
            for lm in hand_landmarks.landmark:
                lm_list.append([lm.x, lm.y, lm.z])
            X.append(np.array(lm_list).flatten())
            y.append(label)

X = np.array(X)
y = np.array(y)
print(f"\n✅ Collected samples: {X.shape}, {y.shape}")

# ==== LABEL ENCODING ====
le = LabelEncoder()
y_enc = le.fit_transform(y)
print("Classes:", list(le.classes_))

# ==== TRAIN / TEST SPLIT ====
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ==== MODEL DEFINITION ====
input_shape = X_train.shape[1]
num_classes = len(le.classes_)

model = models.Sequential([
    layers.Input(shape=(input_shape,)),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ==== CALLBACKS (save best model in .h5 format) ====
cb = [
    callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    callbacks.ModelCheckpoint("hand_sign_model.h5", save_best_only=True)
]

# ==== TRAINING ====
print("\n🚀 Starting training (saving only .h5 model)...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=60,
    batch_size=32,
    callbacks=cb
)

# ==== FINAL EVALUATION ====
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nFinal Test Accuracy: {acc*100:.2f}%")
print("Training completed and model saved as hand_sign_model.h5")
