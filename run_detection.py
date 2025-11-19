"""
Desktop application for real-time drowsiness detection
Uses OpenCV for direct webcam access - Best performance
"""
import cv2
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.application.drowsiness_service import DrowsinessDetectionService


class AudioAlertSystem:
    """Audio alert system using pygame"""
    
    def __init__(self, alert_sound_path: str = "alarm.wav"):
        self.alert_sound_path = alert_sound_path
        self._initialize_audio()
    
    def _initialize_audio(self):
        """Initialize pygame mixer"""
        try:
            import pygame
            pygame.mixer.init()
            self.pygame = pygame
            self.audio_enabled = True
            print("✅ Audio system initialized")
        except Exception as e:
            print(f"⚠️  Audio system unavailable: {e}")
            self.audio_enabled = False
    
    def play_alert(self):
        """Play drowsiness alert sound"""
        if not self.audio_enabled:
            return
        
        try:
            if Path(self.alert_sound_path).exists():
                self.pygame.mixer.music.load(self.alert_sound_path)
                self.pygame.mixer.music.play()
            else:
                print(f"⚠️  Alert sound not found: {self.alert_sound_path}")
        except Exception as e:
            print(f"⚠️  Failed to play alert: {e}")


def main():
    """Main detection loop"""
    print("=" * 60)
    print("🚗 3D Auto System")
    print("=" * 60)
    print("\nInitializing components...")
    
    # Initialize audio system
    audio_system = AudioAlertSystem()
    
    # Initialize detection service
    service = DrowsinessDetectionService(
        threshold_frames=20,
        on_drowsy_detected=audio_system.play_alert
    )
    print("✅ Detection service initialized")
    
    # Initialize webcam
    print("\nOpening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        print("\nTroubleshooting:")
        print("1. Check if webcam is connected")
        print("2. Ensure no other application is using the webcam")
        print("3. Try running with different camera index:")
        print("   - Modify cv2.VideoCapture(0) to cv2.VideoCapture(1)")
        return
    
    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("✅ Webcam opened successfully")
    print("\n" + "=" * 60)
    print("DETECTION STARTED")
    print("=" * 60)
    print("\nInstructions:")
    print("  • Position your face in front of the camera")
    print("  • Keep adequate lighting")
    print("  • Press 'q' or ESC to quit")
    print("  • Press 'r' to reset detection state")
    print("\n" + "=" * 60 + "\n")
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("⚠️  Failed to grab frame")
                break
            
            # Process frame
            processed_frame = service.process_frame(frame)
            
            # Add instructions overlay
            cv2.putText(
                processed_frame,
                "Press 'Q' to quit | 'R' to reset",
                (10, processed_frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            
            # Display frame
            cv2.imshow('3D Auto System - Drowsiness Detection', processed_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # 'q' or ESC
                print("\n🛑 Stopping detection...")
                break
            elif key == ord('r'):  # 'r' for reset
                service.reset()
                print("🔄 Detection state reset")
            
            frame_count += 1
            
            # Print status every 100 frames
            if frame_count % 100 == 0:
                status = "DROWSY" if service.is_drowsy else "ALERT"
                print(f"📊 Frame {frame_count} | Status: {status}")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    
    except Exception as e:
        print(f"\n❌ Error during detection: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        print("\n🧹 Cleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Cleanup complete")
        print("\n" + "=" * 60)
        print("Thank you for using 3D Auto System!")
        print("=" * 60)


if __name__ == "__main__":
    main()
