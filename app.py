from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import os
import threading
import time

app = Flask(__name__)

# ==== LOAD MODEL ====
MODEL_PATH = "hand_sign_model.h5"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ==== LOAD CLASSES ====
classes = sorted(os.listdir(r"E:\signlanguage\asl_dataset"))
print("Loaded classes:", classes)

# ==== MEDIAPIPE ====
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

# ==== GLOBAL STATE ====
camera = None
webcam_active = False
lock = threading.Lock()


def generate_frames():
    """Continuously capture frames from the webcam and stream them."""
    global camera, webcam_active

    while True:
        with lock:
            if not webcam_active or camera is None:
                break

            success, frame = camera.read()
            if not success:
                break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        label = "No hand detected"
        if res.multi_hand_landmarks:
            for hand_landmarks in res.multi_hand_landmarks:
                # Get landmarks
                lm_list = [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
                lm_flat = np.array(lm_list).flatten().reshape(1, -1)

                # Predict
                prediction = model.predict(lm_flat, verbose=0)
                class_id = np.argmax(prediction)
                confidence = np.max(prediction)
                label = f"{classes[class_id]} ({confidence*100:.1f}%)"

                # Draw landmarks
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Display label
        cv2.putText(frame, label, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Encode frame for streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

        time.sleep(0.02)  # small delay prevents CPU overuse


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/start_webcam')
def start_webcam():
    """Start the webcam safely."""
    global camera, webcam_active

    with lock:
        if not webcam_active:
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                return jsonify({"status": "error", "message": "Failed to open webcam."})
            webcam_active = True
            print("🎥 Webcam started.")

    return jsonify({"status": "started"})


@app.route('/stop_webcam')
def stop_webcam():
    """Stop the webcam safely."""
    global camera, webcam_active

    with lock:
        webcam_active = False
        if camera:
            camera.release()
            camera = None
            print("🛑 Webcam stopped.")

    return jsonify({"status": "stopped"})


@app.route('/video_feed')
def video_feed():
    """Return video feed stream."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(debug=True, threaded=True)
