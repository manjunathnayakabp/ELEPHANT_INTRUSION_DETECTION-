import time
from core.database import init_db, log_intrusion
from master_node import connect_hardware, send_hardware_command, ESP32_SERIAL_PORT

def run_diagnostic_loop():
    print("=== STARTING CORE INTEGRATION TEST ===")
    
    # 1. Test Database Link
    init_db()
    
    # 2. Establish Hardware Link Interface
    print(f"Connecting to hardware interface on {ESP32_SERIAL_PORT}...")
    if not connect_hardware():
        print("[FAIL] Initial hardware handshakes failed. Check connections.")
        return

    # 3. Stepwise Kinematics Sweep Simulation
    test_coordinates = [
        (45, 90),   # Left scan sweep
        (135, 90),  # Right scan sweep
        (90, 45),   # Lower tilt sweep
        (90, 135),  # Upper tilt sweep
        (90, 90)    # Return home sequence
    ]
    
    print("\nExecuting mechatronic coordinate sweep test...")
    for pan, tilt in test_coordinates:
        print(f"Routing target packet -> Pan: {pan}°, Tilt: {tilt}°")
        
        # Route through the fault-safe handler we wrote in Phase 2
        success = send_hardware_command(pan, tilt)
        if not success:
            print("[CRITICAL] Transmission failed during active test sweep sequence!")
            break
            
        time.sleep(1.5) # Allow physical servos time to complete the transit displacement

    # 4. Trigger Sample Logging Record
    print("\nLogging diagnostic benchmark event to local MongoDB...")
    log_intrusion()
    
    print("\n=== SYSTEM INTEGRATION DIAGNOSTICS COMPLETE ===")

if __name__ == "__main__":
    run_diagnostic_loop()