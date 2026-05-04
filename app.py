from flask import Flask, render_template, Response
import cv2
from ultralytics import YOLO
import time
from core.database import log_intrusion, get_recent_logs

app = Flask(__name__)

print("Loading YOLO AI...")
model = YOLO('yolov8n.pt')

# --- COOLDOWN LOGIC ---
# We don't want to spam the database 30 times a second.
# This variable remembers the last time we logged an elephant.
last_log_time = 0  
COOLDOWN_SECONDS = 60 # Wait 60 seconds before logging another event

def generate_frames():
    global last_log_time
    
    # Connect to DroidCam over WiFi
    cap = cv2.VideoCapture('http://172.17.5.187:4747/video')

    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Run YOLO AI ONLY looking for Elephants (Class ID 20)
            # Change to [0] if you want to test it on yourself right now!
            # 2. Run YOLO Tracking with ByteTrack (Class ID 20 for Elephant)
            results = model.track(frame, classes=[20], persist=True, tracker="bytetrack.yaml", verbose=False)
            
            # --- DATABASE LOGGING LOGIC ---
            # Check if YOLO actually found anything in this frame
            if len(results[0].boxes) > 0:
                current_time = time.time()
                # If it has been more than 60 seconds since the last log...
                if (current_time - last_log_time) > COOLDOWN_SECONDS:
                    log_intrusion() # Write to the database!
                    last_log_time = current_time # Reset the timer

            # Draw the bounding boxes on the frame
            annotated_frame = results[0].plot()

            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- WEB ROUTES ---

@app.route('/')
def index():
    """Serve the dashboard webpage and pass the database logs to the HTML"""
    # Fetch the 5 most recent events from our SQLite database
    recent_events = get_recent_logs(limit=5)
    
    # Pass those events to the webpage
    return render_template('index.html', logs=recent_events)

@app.route('/video_feed')
def video_feed():
    """Stream the live video frames"""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    print("\n--- SERVER STARTING ---")
    print("Dashboard available at: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)