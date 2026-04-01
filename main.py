import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
from core.kinematics import KinematicsEngine
import os

def load_seismic_trigger():
    print("[SYSTEM] Booting Low-Power Seismic AI Core...")
    return tf.keras.models.load_model("core/seismic_elephant_model.keras")

def simulate_seismic_event(model, image_path):
    """Feeds a spectrogram image into our trained CNN to see if it's an elephant"""
    # Load the image exactly how our model expects it (64x64 pixels)
    img = tf.keras.utils.load_img(image_path, target_size=(64, 64))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0) # Create a batch
    
    # Ask the AI what it thinks
    prediction = model.predict(img_array, verbose=0)
    
    # The output is a probability. Alphabetically, folder 0 is 'background', 1 is 'elephant'
    # If the AI is more than 50% sure it's class 1, trigger the alarm.
    if prediction[0][0] > 0.5:
        return True
    return False

def activate_active_deterrence():
    """Wakes up the camera, YOLO, and the Robotic Arm"""
    print("\n=======================================================")
    print(" [ALERT] ELEPHANT SEISMIC SIGNATURE DETECTED!")
    print(" [SYSTEM] Waking up High-Power Vision & Robotics...")
    print("=======================================================\n")
    
    # 1. Load Vision and Math Modules
    vision_model = YOLO('yolov8n.pt')
    kinematics = KinematicsEngine()
    
    # 2. Wake up the cameraq
    cap = cv2.VideoCapture('http://172.17.5.187:4747/video') # 0 for webcam
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: 
            break
        
        # 3. Look for targets
        results = vision_model(frame, classes=[20], verbose=False)
        
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                
                # --- TESTING MODE --- (0 = Person. Change to 20 for Elephant later)
                if class_id == 20: 
                    x, y, w, h = box.xywh[0]
                    
                    # 4. Calculate Arm Movement
                    pan, tilt = kinematics.calculate_motor_angles(int(x), int(y))
                    
                    # 5. Dispatch commands to motors
                    print(f"Target Locked -> Tracking Motors to Pan: {pan}°, Tilt: {tilt}°")
        
        # Show what the system sees
        annotated_frame = results[0].plot()
        cv2.imshow("Active Deterrence System", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print("\n[SYSTEM] Threat mitigated. Returning to low-power sleep mode.")

if __name__ == "__main__":
    # 1. Load the Seismic Trigger AI
    trigger_model = load_seismic_trigger()
    
    # 2. Find a test image to simulate an incoming vibration
    test_folder = "data/spectrograms/seismic/elephant"
    try:
        # Grab the very first image in your dataset to test
        test_file = os.listdir(test_folder)[0]
        test_image_path = os.path.join(test_folder, test_file)
    except Exception as e:
        print("Could not find a test image. Please ensure your data folder has images.")
        exit()
    
    print("\n[SYSTEM] Armed. Operating in micro-power listening mode...")
    
    # 3. Process the vibration
    is_elephant = simulate_seismic_event(trigger_model, test_image_path)
    
    # 4. Execute Workflow
    if is_elephant:
        activate_active_deterrence()
    else:
        print("\n[SAFE] Normal background vibration detected. Staying asleep.")