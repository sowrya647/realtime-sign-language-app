import tensorflow as tf
print("Checking GPU availability...")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU detected: {len(gpus)} GPU(s) available")
    for gpu in gpus:
        print("  →", gpu)
else:
    print("⚠️ No GPU detected. Training will use CPU.")