import threading
import time
import cv2
import numpy as np
import os
import tensorflow as tf
import serial
import queue
from flask import Flask, render_template, Response, request, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from core.database import log_intrusion, get_recent_logs, init_db
from core.kinematics import KinematicsEngine

# ==========================================
# SYSTEM PRIORITY PROTOCOLS
# Lower number = Higher Urgency
# ==========================================
PRIORITY_CRITICAL_THREAT = 1  # Firing the siren/spotlight
PRIORITY_KINEMATICS = 2       # Moving the pan/tilt motors
PRIORITY_DATABASE = 3         # Logging events to MongoDB

# Initialize the global thread-safe queue
system_queue = queue.PriorityQueue()

# ==========================================
# SAFE SHARED MEMORY 
# ==========================================
global_raw_frame = None
global_processed_frame = None
vision_lock = threading.Lock() # <--- The crucial memory shield

# ==========================================
# SYSTEM OVERRIDE STATE
# ==========================================
system_mode = "AUTO"  # Starts in AI Tracking Mode
manual_pan = 90
manual_tilt = 90

# ==========================================
# 1. GLOBAL SYSTEM STATES & CONFIGURATION
# ==========================================
SYSTEM_AWAKE = False
LAST_ELEPHANT_SEEN_TIME = 0
SLEEP_TIMEOUT = 30 
DROIDCAM_URL = 'http://192.168.137.244:4747/video'
CAMERA_FAULT = False

# Virtual Arm States
CURRENT_PAN = 90.0
CURRENT_TILT = 90.0

# ==========================================
# THREAT STATE TRACKING
# ==========================================
LAST_SEEN_TIME = 0
SIREN_IS_ON = False
TARGET_TIMEOUT = 3.0  # Wait 3 seconds after the elephant leaves before turning off the siren

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'data/'

# Initialize DB and Engines
init_db()
arm_engine = KinematicsEngine()

print("[SYSTEM] Loading High-Power YOLOv8 Engine...")
model = YOLO('yolov8s.pt')

print("[SYSTEM] Loading Micro-Power Seismic AI Core...")
try:
    seismic_model = tf.keras.models.load_model("core/seismic_elephant_model.keras")
except:
    print("[ERROR] Could not find seismic model. Check path.")
    seismic_model = None

# ==========================================
# HARDWARE SERIAL CONNECTION (ESP32)
# ==========================================
# --- New Hardware Fault Tracking Flags ---
ESP32_SERIAL_PORT = 'COM13'  # Changed from '/dev/ttyUSB0' to match the Windows port COM9 used previously
BAUD_RATE = 115200
esp32 = None
ESP32_FAULT = False
IS_RECONNECTING = False

def connect_hardware():
    """Attempts to establish a stable serial connection with the ESP32."""
    global esp32, ESP32_FAULT
    try:
        if esp32 is not None:
            try:
                if esp32.is_open:
                    esp32.close()
            except Exception:
                pass
            
        esp32 = serial.Serial(ESP32_SERIAL_PORT, BAUD_RATE, timeout=1)
        ESP32_FAULT = False
        print("[RECOVERY] ESP32 micro-controller connected successfully.")
        return True
    except Exception as e:
        ESP32_FAULT = True
        print(f"[WARNING] Failed to connect to serial port {ESP32_SERIAL_PORT}: {e}")
        return False

def send_hardware_command(pan, tilt):
    try:
        # The 'M:' tells the ESP32 that this is a Motor command, not a Siren command
        command_string = f"M:{int(pan)},{int(tilt)}\n"
        esp32.write(command_string.encode('utf-8'))
    except Exception as e:
        print(f"[SERIAL ERROR] Failed to send coordinates: {e}")

def attempt_reconnect_background():
    """Triggers a non-blocking background thread to try to reclaim the serial device interface."""
    global IS_RECONNECTING
    import threading
    
    if IS_RECONNECTING:
        return
        
    def reconnection_worker():
        global IS_RECONNECTING
        IS_RECONNECTING = True
        print("[SYSTEM] Starting hardware connection recovery pipeline...")
        
        while ESP32_FAULT:
            print(f"[RETRY] Attempting to hook interface on port {ESP32_SERIAL_PORT}...")
            if connect_hardware():
                break
            time.sleep(3) # Wait 3 seconds between retries to prevent CPU thrashing
            
        IS_RECONNECTING = False

    thread = threading.Thread(target=reconnection_worker, daemon=True)
    thread.start()

def background_task_worker():
    """Consumes tasks from the priority queue asynchronously."""
    print("[SYSTEM] Background Priority Worker Initialized.")
    
    while True:
        try:
            # Block until a task is available in the queue
            priority, task_type, payload = system_queue.get(block=True)
            
            if task_type == "TRIGGER_ACTUATOR":
                print(f"[CRITICAL] Hardware Actuator Command: {payload}")
                try:
                    # payload will be either "SIREN:ON" or "SIREN:OFF"
                    esp32.write(f"{payload}\n".encode('utf-8')) 
                except Exception as e:
                    pass 
                
            elif task_type == "MOVE_MOTORS":
                target_pan, target_tilt = payload
                
                # Proportional Smoothing (P-Controller Logic)
                # Instead of jumping 100%, we only move 20% toward the target per frame.
                # This makes the physical motors glide smoothly like a professional security camera.
                smoothing_factor = 0.20 
                
                global CURRENT_PAN, CURRENT_TILT
                CURRENT_PAN += (target_pan - CURRENT_PAN) * smoothing_factor
                CURRENT_TILT += (target_tilt - CURRENT_TILT) * smoothing_factor
                
                # Round to nearest integer for the ESP32 and send
                send_hardware_command(int(CURRENT_PAN), int(CURRENT_TILT))
                
            elif task_type == "LOG_DATABASE":
                event_details = payload
                log_intrusion() # Calls your MongoDB function
                
            # Mark the specific task as completed in the thread pool
            system_queue.task_done()
            
        except Exception as e:
            print(f"[WORKER FAULT] Failed to process queue task: {e}")

# Initialize hardware connection at startup
print("[SYSTEM] Attempting to connect to ESP32 Motor Controller...")
connect_hardware()

# ==========================================
# 2. VISION & KINEMATICS THREAD
# ==========================================
# ---------------------------------------------------------
# THREAD 1: The Eyes (Safe Capture)
# ---------------------------------------------------------
def camera_capture_worker():
    global global_raw_frame
    print("[VISION] Initializing Camera Feed...")
    cap = cv2.VideoCapture(DROIDCAM_URL)
    
    while True:
        success, frame = cap.read()
        if success:
            # SHIELD ACTIVATED: We copy the frame instantly so OpenCV 
            # can't overwrite it while we are looking at it!
            with vision_lock:
                global_raw_frame = frame.copy() 
        else:
            time.sleep(0.01)

# ---------------------------------------------------------
# THREAD 2: The Brain (RTX 4050 Engine)
# ---------------------------------------------------------
def ai_inference_worker():
    global global_raw_frame, global_processed_frame, system_mode, LAST_SEEN_TIME, SIREN_IS_ON
    print("[VISION] YOLO GPU Engine Online.")
    
    while True:
        with vision_lock:
            if global_raw_frame is None:
                continue
            frame_to_process = global_raw_frame.copy()
            
        # Add classes=[20] to the model parameters. 
        # This explicitly tells YOLO to ignore cars, people, dogs, etc.
        results = model(frame_to_process, stream=True, imgsz=320, verbose=False, device=0, classes=[20])
        
        # Inside your while True loop:
        elephant_in_frame = False

        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0]) 
                
                # Update the logic to ONLY look for Class 20
                if cls == 20:  
                    elephant_in_frame = True
                    LAST_SEEN_TIME = time.time() # Reset the countdown timer!
                    
                    x1, y1, x2, y2 = box.xyxy[0]
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    
                    pan_angle = int(np.interp(center_x, [0, frame_to_process.shape[1]], [180, 0]))
                    tilt_angle = int(np.interp(center_y, [0, frame_to_process.shape[0]], [135, 45]))
                    
                    if system_mode == "AUTO":
                        system_queue.put((PRIORITY_KINEMATICS, "MOVE_MOTORS", (pan_angle, tilt_angle)))
                        
                        # TURN SIREN ON (Only if it isn't already on)
                        if not SIREN_IS_ON:
                            SIREN_IS_ON = True
                            system_queue.put((PRIORITY_CRITICAL_THREAT, "TRIGGER_ACTUATOR", "SIREN:ON"))
                            system_queue.put((PRIORITY_DATABASE, "LOG_DATABASE", "Threat Detected: Siren Engaged"))
                    
                    cv2.rectangle(frame_to_process, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

        # ---------------------------------------------------------
        # THE DISENGAGE LOGIC (Outside the results loop)
        # ---------------------------------------------------------
        if SIREN_IS_ON and system_mode == "AUTO":
            # If the AI hasn't seen the elephant for 3 solid seconds, turn it off.
            if time.time() - LAST_SEEN_TIME > TARGET_TIMEOUT:
                SIREN_IS_ON = False
                system_queue.put((PRIORITY_CRITICAL_THREAT, "TRIGGER_ACTUATOR", "SIREN:OFF"))
                system_queue.put((PRIORITY_DATABASE, "LOG_DATABASE", "Threat Left: Siren Disengaged"))

        # Save the drawn frame safely
        with vision_lock:
            global_processed_frame = frame_to_process.copy()
            
        time.sleep(0.01)

# ---------------------------------------------------------
# THREAD 3: The Mouth (Crash-Proof Web Stream)
# ---------------------------------------------------------
def generate_frames():
    global global_processed_frame
    
    while True:
        with vision_lock:
            if global_processed_frame is None:
                continue
            frame_to_encode = global_processed_frame.copy()
            
        # EXTRA SAFETY: Ensure the frame is totally complete before sending
        if frame_to_encode is not None and frame_to_encode.size > 0:
            try:
                ret, buffer = cv2.imencode('.jpg', frame_to_encode, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except Exception as e:
                print(f"[STREAM WARNING] Dropped incomplete packet: {e}")
                
        time.sleep(0.033) # 30 FPS cap

# ==========================================
# 3. WEB DASHBOARD ROUTES
# ==========================================
@app.route('/')
def index():
    recent_events = get_recent_logs(limit=5)
    return render_template('index.html', logs=recent_events)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/control', methods=['POST'])
def control_node():
    global system_mode, manual_pan, manual_tilt
    data = request.json
    action = data.get("action")

    if action == "TOGGLE_MODE":
        system_mode = "MANUAL" if system_mode == "AUTO" else "AUTO"
        return jsonify({"status": "success", "mode": system_mode})

    # Only accept directional nudges if we are in manual mode
    if system_mode == "MANUAL":
        step = 5  # Degrees to move per button click
        
        if action == "RESET":
            manual_pan, manual_tilt = 90, 90
        elif action == "UP":
            manual_tilt = min(135, manual_tilt + step)
        elif action == "DOWN":
            manual_tilt = max(45, manual_tilt - step)
        elif action == "LEFT":
            manual_pan = min(180, manual_pan + step)
        elif action == "RIGHT":
            manual_pan = max(0, manual_pan - step)

        # Bypass the AI and send directly to the hardware worker
        system_queue.put((PRIORITY_KINEMATICS, "MOVE_MOTORS", (manual_pan, manual_tilt)))

    return jsonify({"status": "success", "pan": manual_pan, "tilt": manual_tilt, "mode": system_mode})

@app.route('/api/status', methods=['GET'])
def system_status():
    global SYSTEM_AWAKE, CURRENT_PAN, CURRENT_TILT, CAMERA_FAULT, ESP32_FAULT, system_mode, SIREN_IS_ON
    return jsonify({
        "awake": SYSTEM_AWAKE,
        "pan": int(CURRENT_PAN),
        "tilt": int(CURRENT_TILT),
        "camera_fault": CAMERA_FAULT,
        "hardware_online": not ESP32_FAULT,
        "mode": system_mode,
        "siren_active": SIREN_IS_ON
    })

@app.route('/api/alarm', methods=['POST'])
def toggle_alarm():
    global SIREN_IS_ON
    SIREN_IS_ON = not SIREN_IS_ON
    payload = "SIREN:ON" if SIREN_IS_ON else "SIREN:OFF"
    system_queue.put((PRIORITY_CRITICAL_THREAT, "TRIGGER_ACTUATOR", payload))
    system_queue.put((PRIORITY_DATABASE, "LOG_DATABASE", f"Manual Alert: {payload}"))
    return jsonify({"status": "success", "siren_active": SIREN_IS_ON})

@app.route('/upload_seismic', methods=['POST'])
def upload_seismic():
    """Receives a spectrogram image, tests it, and wakes the system if it's an elephant"""
    global SYSTEM_AWAKE, LAST_ELEPHANT_SEEN_TIME
    
    if 'file' not in request.files:
        return jsonify({"status": "ERROR", "message": "No file uploaded"}), 400
        
    file = request.files['file']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_spectrogram.png')
    file.save(filepath)
    
    # Process the uploaded image through the CNN
    try:
        img = tf.keras.utils.load_img(filepath, target_size=(64, 64))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)
        
        prediction = seismic_model.predict(img_array, verbose=0)
        
        # Upgraded threshold to 85% to prevent false noise triggers
        is_elephant = prediction[0][0] > 0.85 
        
        if is_elephant:
            SYSTEM_AWAKE = True
            LAST_ELEPHANT_SEEN_TIME = time.time()
            
            # 1. Instantly dispatch CRITICAL actuator command (Priority 1)
            system_queue.put((PRIORITY_CRITICAL_THREAT, "TRIGGER_ACTUATOR", "Siren ON"))
            
            # 2. Dispatch database log (Priority 3 - will wait if hardware is busy)
            system_queue.put((PRIORITY_DATABASE, "LOG_DATABASE", "Seismic Match"))
            
            return jsonify({
                "status": "ALERT", 
                "message": "⚠️ CRITICAL: Elephant frequency pattern matched! System deployed."
            })
        else:
            return jsonify({"status": "SAFE", "message": "Background Noise. Staying asleep."})
            
    except Exception as e:
        return jsonify({"status": "ERROR", "message": str(e)}), 500

if __name__ == "__main__":
    # 1. Start Hardware & Database Worker
    threading.Thread(target=background_task_worker, daemon=True).start()
    
    # 2. Start Independent Camera Thread
    threading.Thread(target=camera_capture_worker, daemon=True).start()
    
    # 3. Start Independent AI Thread
    threading.Thread(target=ai_inference_worker, daemon=True).start()
    
    # Start Flask (Threaded=True allows multiple browser connections without freezing)
    print("[SYSTEM] Booting Flask Interface...")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True, use_reloader=False)