import cv2 # type: ignore
from ultralytics import YOLO # type: ignore

def start_vision_tracker():
    print("Loading YOLOv8 AI Model...")
    # Load the Nano version of YOLOv8 (fastest for edge devices)
    model = YOLO('yolov8n.pt')

    # video_source = 0 means use the laptop's built-in webcam.
    # Later, we will change this to 'data/elephant.mp4'
    video_source = 0  
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Camera active. Looking for targets...")
    print("Press 'q' on the video window to stop.")

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Run the AI on the current video frame
        # verbose=False keeps our terminal clean
        results = model(frame, verbose=False)

        # Loop through everything the AI found in this frame
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get the Class ID (0 = Person, 20 = Elephant in the COCO dataset)
                class_id = int(box.cls[0])
                
                # --- TESTING MODE ---
                # We are using '0' (Person) so you can test it on yourself right now!
                if class_id == 0: 
                    
                    # Extract the coordinates of the bounding box
                    # x, y = center of the box. w, h = width and height
                    x, y, w, h = box.xywh[0]
                    
                    # Print the exact center coordinates to the terminal
                    # We cast them to integers (int) because pixels can't be decimals
                    print(f"Target Acquired -> Center X: {int(x)}, Center Y: {int(y)}")

        # Draw the bounding boxes on the frame so we can see what the AI sees
        annotated_frame = results[0].plot()
        
        # Show the video window
        cv2.imshow("Team Krushi - Vision Engine Test", annotated_frame)

        # Listen for the 'q' key to quit the program safely
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up and close windows when done
    cap.release()
    cv2.destroyAllWindows()
    print("Vision Engine shut down.")

# This tells Python to run the function if we execute this file directly
if __name__ == "__main__":
    start_vision_tracker()