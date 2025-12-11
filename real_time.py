"""
Gesture Control Desktop App (Tkinter)
- Shows webcam feed
- Uses Mediapipe + TensorFlow model (hand landmarks as input)
- Maps A-Z gestures to actions and uses pyttsx3 to speak confirmations
- Start / Stop controls, responsive GUI

Before running:
- Place your Keras model as "hand_sign_model.h5" in same folder (or edit MODEL_PATH)
- Ensure the classes folder path is correct (DATASET_PATH)
"""

import os
import time
import threading
import subprocess
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pyautogui
import pyperclip
import pyttsx3
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import messagebox

# ----------------- Configuration -----------------
MODEL_PATH = "hand_sign_model.h5"
DATASET_PATH = r"E:\signlanguage\asl_dataset"  # update if needed
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
ACTION_COOLDOWN = 2.5  # seconds
CONFIDENCE_THRESHOLD = 0.90
# -------------------------------------------------

# ----------------- Voice Engine (Fixed) ------------------
engine = pyttsx3.init()
engine.setProperty("rate", 170)
engine.setProperty("volume", 1.0)

speak_lock = threading.Lock()

def speak_async(text):
    """Speak text without overlapping voices, runs in background thread."""
    def _speak():
        with speak_lock:
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print("Voice error:", e)
    threading.Thread(target=_speak, daemon=True).start()
# -------------------------------------------------

# ----------------- Load model & classes ----------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")

print("Loading model (this may take a moment)...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset/classes path not found: {DATASET_PATH}")

classes = sorted([f for f in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, f)) or f.endswith("")])
if not classes:
    classes = sorted(os.listdir(DATASET_PATH))
print("Classes loaded:", classes)

classes = [c.lower() for c in classes]  # lowercase for comparison

# ----------------- Mediapipe init -----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands_processor = None  # will be created on start

# ----------------- Actions (A-Z) -----------------
def take_screenshot():
    path = "screenshot.png"
    pyautogui.screenshot(path)
    speak_async("Screenshot taken.")
    app_log(f"📸 {path} saved.")

def copy_text():
    pyperclip.copy("Gesture B detected — text copied!")
    speak_async("Text copied to clipboard.")
    app_log("📋 Text copied to clipboard.")

def open_notepad():
    try:
        subprocess.Popen("notepad.exe")
    except Exception:
        subprocess.Popen(["notepad"])
    speak_async("Opening Notepad.")
    app_log("📝 Notepad opened.")

def increase_volume():
    pyautogui.press("volumeup")
    speak_async("Volume increased.")
    app_log("🔊 Volume up.")

def decrease_volume():
    pyautogui.press("volumedown")
    speak_async("Volume decreased.")
    app_log("🔉 Volume down.")

def mute_volume():
    pyautogui.press("volumemute")
    speak_async("Volume muted.")
    app_log("🔇 Volume muted.")

def open_calculator():
    try:
        subprocess.Popen("calc.exe")
    except Exception:
        subprocess.Popen(["gnome-calculator"])
    speak_async("Opening calculator.")
    app_log("🧮 Calculator opened.")

def lock_screen():
    pyautogui.hotkey("win", "l")
    speak_async("Locking the screen.")
    app_log("🔒 Locked screen.")

def close_window():
    pyautogui.hotkey("alt", "f4")
    speak_async("Closing window.")
    app_log("❌ Closed window.")

def open_explorer():
    pyautogui.hotkey("win", "e")
    speak_async("Opening File Explorer.")
    app_log("📁 File Explorer opened.")

def refresh_screen():
    pyautogui.hotkey("f5")
    speak_async("Refreshing the screen.")
    app_log("🔁 Refreshed.")

def open_browser():
    subprocess.Popen("start chrome", shell=True)
    speak_async("Opening Google Chrome.")
    app_log("🌐 Chrome opened.")

def new_tab():
    pyautogui.hotkey("ctrl", "t")
    speak_async("New browser tab opened.")
    app_log("🆕 New tab.")

def next_tab():
    pyautogui.hotkey("ctrl", "tab")
    speak_async("Switched to next tab.")
    app_log("➡️ Next tab.")

def prev_tab():
    pyautogui.hotkey("ctrl", "shift", "tab")
    speak_async("Switched to previous tab.")
    app_log("⬅️ Previous tab.")

def minimize_window():
    pyautogui.hotkey("win", "down")
    speak_async("Window minimized.")
    app_log("🪟 Minimized window.")

def maximize_window():
    pyautogui.hotkey("win", "up")
    speak_async("Window maximized.")
    app_log("⬆️ Maximized window.")

def show_desktop():
    pyautogui.hotkey("win", "d")
    speak_async("Showing desktop.")
    app_log("🖥️ Show desktop.")

def open_task_manager():
    pyautogui.hotkey("ctrl", "shift", "esc")
    speak_async("Opening Task Manager.")
    app_log("🧰 Task Manager opened.")

def open_settings():
    pyautogui.hotkey("win", "i")
    speak_async("Opening Settings.")
    app_log("⚙️ Settings opened.")

def open_terminal():
    subprocess.Popen("cmd.exe")
    speak_async("Opening terminal.")
    app_log("💻 Terminal opened.")

def screenshot_window():
    pyautogui.hotkey("alt", "printscreen")
    speak_async("Screenshot of active window taken.")
    app_log("🖼️ Window screenshot captured.")

def open_snipping_tool():
    subprocess.Popen("snippingtool.exe")
    speak_async("Opening Snipping Tool.")
    app_log("✂️ Snipping Tool opened.")

def copy_clipboard_message():
    pyperclip.copy("Copied via gesture!")
    speak_async("Clipboard updated.")
    app_log("📎 Clipboard updated.")

def pause_media():
    pyautogui.press("playpause")
    speak_async("Media paused or resumed.")
    app_log("⏯️ Media toggled.")

def no_action():
    speak_async("No action assigned for this gesture yet.")
    app_log("❔ No action assigned.")

gesture_actions = {
    "a": take_screenshot,
    "b": copy_text,
    "c": open_notepad,
    "d": increase_volume,
    "e": decrease_volume,
    "f": mute_volume,
    "g": open_calculator,
    "h": lock_screen,
    "i": close_window,
    "j": open_explorer,
    "k": refresh_screen,
    "l": open_browser,
    "m": new_tab,
    "n": next_tab,
    "o": prev_tab,
    "p": minimize_window,
    "q": maximize_window,
    "r": show_desktop,
    "s": open_task_manager,
    "t": open_settings,
    "u": open_terminal,
    "v": screenshot_window,
    "w": open_snipping_tool,
    "x": copy_clipboard_message,
    "y": pause_media,
    "z": no_action
}

# ----------------- GUI Application -----------------
class GestureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ASL Gesture Control - Desktop App")
        self.running = False
        self.capture = None
        self.thread = None
        self.last_action_time = 0

        self.video_label = tk.Label(root)
        self.video_label.pack(padx=8, pady=8)

        ctrl_frame = tk.Frame(root)
        ctrl_frame.pack(fill="x", padx=8, pady=(0,8))

        self.status_var = tk.StringVar(value="Status: Stopped")
        status_lbl = tk.Label(ctrl_frame, textvariable=self.status_var)
        status_lbl.pack(side="left")

        start_btn = tk.Button(ctrl_frame, text="Start", command=self.start)
        start_btn.pack(side="right", padx=4)

        stop_btn = tk.Button(ctrl_frame, text="Stop", command=self.stop)
        stop_btn.pack(side="right", padx=4)

        log_frame = tk.Frame(root)
        log_frame.pack(fill="both", expand=True, padx=8, pady=(0,8))
        self.log_text = tk.Text(log_frame, height=8, state="disabled")
        self.log_text.pack(fill="both", expand=True)

        root.protocol("WM_DELETE_WINDOW", self.on_close)

    def log(self, text):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{timestamp}] {text}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def start(self):
        if self.running:
            return
        global hands_processor
        hands_processor = mp_hands.Hands(static_image_mode=False,
                                         max_num_hands=1,
                                         min_detection_confidence=0.6,
                                         min_tracking_confidence=0.5)
        self.capture = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name=="nt" else 0)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if not self.capture.isOpened():
            messagebox.showerror("Camera Error", "Could not open webcam.")
            return
        self.running = True
        self.status_var.set("Status: Running")
        self.log("⏺️ Started.")
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        speak_async("Gesture recognition started. Ready for commands.")

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.status_var.set("Status: Stopping...")
        self.log("⏹️ Stopping...")
        speak_async("Stopping gesture recognition.")

    def _run_loop(self):
        global hands_processor
        try:
            while self.running and self.capture.isOpened():
                ret, frame = self.capture.read()
                if not ret:
                    self.log("⚠️ Failed to read frame.")
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands_processor.process(rgb)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                        lm_list = [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
                        lm_flat = np.array(lm_list).flatten().reshape(1, -1)
                        try:
                            pred = model.predict(lm_flat, verbose=0)
                            class_id = int(np.argmax(pred))
                            conf = float(np.max(pred))
                            detected = classes[class_id] if class_id < len(classes) else str(class_id)
                        except Exception as e:
                            detected = None
                            conf = 0.0
                            print("Prediction error:", e)

                        label = f"{detected.upper() if detected else 'N/A'} ({conf*100:.1f}%)"
                        cv2.putText(frame, label, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

                        now = time.time()
                        if detected and conf >= CONFIDENCE_THRESHOLD and (now - self.last_action_time) > ACTION_COOLDOWN:
                            key = detected.lower()
                            if key in gesture_actions:
                                def _act(fn, k=key):
                                    try:
                                        fn()
                                    except Exception as e:
                                        self.log(f"⚠️ Action error for {k.upper()}: {e}")
                                        speak_async(f"Error executing action for {k.upper()}.")
                                threading.Thread(target=_act, args=(gesture_actions[key],), daemon=True).start()
                                self.last_action_time = now
                                self.log(f"Gesture: {key.upper()} — action executed.")
                            else:
                                self.log(f"Gesture: {key.upper()} — no action mapped.")
                                speak_async(f"No action assigned for {key.upper()}")

                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
                time.sleep(0.02)

        except Exception as e:
            print("Run loop exception:", e)
            self.log(f"⚠️ Exception in run loop: {e}")
        finally:
            try:
                if self.capture and self.capture.isOpened():
                    self.capture.release()
                if hands_processor:
                    hands_processor.close()
            except Exception:
                pass
            self.running = False
            self.status_var.set("Status: Stopped")
            self.log("🛑 Stopped.")

    def on_close(self):
        if self.running:
            if not messagebox.askyesno("Exit", "Gesture recognition is running. Stop and exit?"):
                return
            self.stop()
            time.sleep(0.5)
        try:
            engine.stop()
        except Exception:
            pass
        self.root.destroy()

# Helper to log from functions
def app_log(msg):
    try:
        app.log(msg)
    except Exception:
        print(msg)

# ----------------- Start App -----------------
if __name__ == "__main__":
    root = tk.Tk()
    app = GestureApp(root)
    root.geometry("760x720")
    root.mainloop()
