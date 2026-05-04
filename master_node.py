import threading
import time
import cv2
import os
import tensorflow as tf
import serial
from flask import Flask, render_template, Response, request, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from core.database import log_intrusion, get_recent_logs, init_db
from core.kinematics import KinematicsEngine

# ==========================================
# 1. GLOBAL SYSTEM STATES & CONFIGURATION
# ==========================================
SYSTEM_AWAKE = False
LAST_ELEPHANT_SEEN_TIME = 0
SLEEP_TIMEOUT = 30 
DROIDCAM_URL = 'http://172.17.1.1:4747/video'

# Virtual Arm States
CURRENT_PAN = 90
CURRENT_TILT = 90

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'data/'

# Initialize DB and Engines
init_db()
arm_engine = KinematicsEngine()

print("[SYSTEM] Loading High-Power YOLOv8 Engine...")
vision_model = YOLO('yolov8n.pt')

print("[SYSTEM] Loading Micro-Power Seismic AI Core...")
try:
    seismic_model = tf.keras.models.load_model("core/seismic_elephant_model.keras")
except:
    print("[ERROR] Could not find seismic model. Check path.")
    seismic_model = None

# ==========================================
# HARDWARE SERIAL CONNECTION (ESP32)
# ==========================================
print("[SYSTEM] Attempting to connect to ESP32 Motor Controller...")
try:
    # IMPORTANT: Change 'COM3' to your actual ESP32 port (e.g., COM4, COM5)
    esp32 = serial.Serial('COM9', 115200, timeout=1)
    print("[SYSTEM] Hardware Connected Successfully!")
except Exception as e:
    print("[WARNING] Could not connect to ESP32. Running in Virtual Mode only.")
    esp32 = None

# ==========================================
# 2. VISION & KINEMATICS THREAD
# ==========================================
def generate_frames():
    global SYSTEM_AWAKE, LAST_ELEPHANT_SEEN_TIME, CURRENT_PAN, CURRENT_TILT
    
    cap = cv2.VideoCapture(DROIDCAM_URL)
    last_db_log_time = 0  
    COOLDOWN_SECONDS = 60 

    while True:
        success, frame = cap.read()
        
        # --- THE BULLETPROOF CAMERA FIX ---
        if not success:
            print("[WARNING] Video stream stuttered. Attempting to reconnect...")
            cap.release() # Close the broken connection
            time.sleep(1) # Wait a second
            cap = cv2.VideoCapture(DROIDCAM_URL) # Try to reconnect
            continue # Skip to the next frame
        # ----------------------------------
            
        if SYSTEM_AWAKE:
            # Note: Change classes=[20] to classes=[0] if you want to test on yourself
            results = vision_model.track(frame, classes=[20], persist=True, tracker="bytetrack.yaml", verbose=False)
            
            if len(results[0].boxes) > 0:
                LAST_ELEPHANT_SEEN_TIME = time.time()
                
                # --- UPGRADE: THREAT PRIORITIZATION ---
                # Find the elephant closest to the camera (Largest Bounding Box)
                largest_area = 0
                closest_target = None
                
                for box in results[0].boxes:
                    # box.xywh[0] gives [center_x, center_y, width, height]
                    w = box.xywh[0][2]
                    h = box.xywh[0][3]
                    area = w * h # Calculate pixel area
                    
                    if area > largest_area:
                        largest_area = area
                        closest_target = box
                
                # --- KINEMATICS INTEGRATION (Locked on Closest Target) ---
                x = closest_target.xywh[0][0]
                y = closest_target.xywh[0][1]
                
                # Calculate new motor angles and update global state
                pan, tilt = arm_engine.calculate_motor_angles(int(x), int(y))
                CURRENT_PAN = pan
                CURRENT_TILT = tilt

                # --- NEW: SEND COMMAND TO REAL HARDWARE ---
                if esp32 is not None:
                    try:
                        # Format the command as "pan,tilt\n" and send it as bytes
                        command = f"{pan},{tilt}\n"
                        esp32.write(command.encode('utf-8'))
                    except Exception as e:
                        print(f"[ERROR] Serial connection dropped: {e}")

                # Database Logging
                current_time = time.time()
                if (current_time - last_db_log_time) > COOLDOWN_SECONDS:
                    log_intrusion() 
                    last_db_log_time = current_time
                    
            if (time.time() - LAST_ELEPHANT_SEEN_TIME) > SLEEP_TIMEOUT:
                SYSTEM_AWAKE = False
                # Reset arm to center when sleeping
                CURRENT_PAN = 90
                CURRENT_TILT = 90
                
                # Tell physical hardware to return to center
                if esp32 is not None:
                    try:
                        esp32.write("90,90\n".encode('utf-8'))
                    except:
                        pass
            
            annotated_frame = results[0].plot()
        else:
            annotated_frame = frame.copy()
            cv2.rectangle(annotated_frame, (0,0), (2000, 2000), (0,0,0), -1) 
            cv2.putText(annotated_frame, "SYSTEM ASLEEP - AWAITING SEISMIC DATA", (50, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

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

@app.route('/api/status')
def system_status():
    """Frontend calls this to get the current motor angles"""
    return jsonify({
        "awake": SYSTEM_AWAKE,
        "pan": CURRENT_PAN,
        "tilt": CURRENT_TILT
    })

@app.route('/upload_seismic', methods=['POST'])
def upload_seismic():
    """Receives a spectrogram image, tests it, and wakes the system if it's an elephant"""
    global SYSTEM_AWAKE, LAST_ELEPHANT_SEEN_TIME
    
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})
        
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
            return jsonify({"status": "ALERT", "message": "Elephant Seismic Signature Detected! Waking System."})
        else:
            return jsonify({"status": "SAFE", "message": "Background Noise. Staying asleep."})
            
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)