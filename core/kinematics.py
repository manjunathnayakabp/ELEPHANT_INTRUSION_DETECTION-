class KinematicsEngine:
    def __init__(self, frame_width=640, frame_height=480):
        # Find the dead-center of the camera frame
        self.center_x = frame_width // 2
        self.center_y = frame_height // 2
        
        # Assume our motors start pointing straight ahead at 90 degrees
        self.current_pan_angle = 90
        self.current_tilt_angle = 90
        
        # Deadzone: If the target is within 30 pixels of the center, 
        # don't move the motors. This stops the arm from shaking/jittering.
        self.deadzone = 30

    def calculate_motor_angles(self, target_x, target_y):
        # 1. How far off-center is the target?
        error_x = target_x - self.center_x
        error_y = target_y - self.center_y

        # 2. Adjust Pan (Left/Right)
        if abs(error_x) > self.deadzone:
            if error_x > 0:
                # Target is to the right of center, increase angle
                self.current_pan_angle += 2 
            else:
                # Target is to the left of center, decrease angle
                self.current_pan_angle -= 2 

        # 3. Adjust Tilt (Up/Down)
        if abs(error_y) > self.deadzone:
            if error_y > 0:
                # Target is below center, angle down
                self.current_tilt_angle += 2 
            else:
                # Target is above center, angle up
                self.current_tilt_angle -= 2 

        # 4. Safety Constraints! Don't let the arm break itself.
        # Keep the angles between 0 and 180 degrees.
        self.current_pan_angle = max(0, min(180, self.current_pan_angle))
        self.current_tilt_angle = max(0, min(180, self.current_tilt_angle))

        return self.current_pan_angle, self.current_tilt_angle

# --- TESTING THE ENGINE ---
if __name__ == "__main__":
    print("Initializing Kinematics Engine...")
    engine = KinematicsEngine()
    
    print(f"Starting Motor Position -> Pan: {engine.current_pan_angle}°, Tilt: {engine.current_tilt_angle}°")
    print("Center of screen is at X: 320, Y: 240\n")
    
    # Let's simulate an elephant walking from the Left (X=100) to the Right (X=500)
    simulated_elephant_positions = [
        (100, 240), # Far left
        (100, 240),
        (100, 240),
        (320, 240), # Dead center
        (500, 240), # Far right
        (500, 240)
    ]
    
    for step, (sim_x, sim_y) in enumerate(simulated_elephant_positions):
        print(f"Step {step+1}: Elephant detected at X: {sim_x}, Y: {sim_y}")
        new_pan, new_tilt = engine.calculate_motor_angles(sim_x, sim_y)
        print(f" -> Arm moved to Pan: {new_pan}°, Tilt: {new_tilt}°\n")