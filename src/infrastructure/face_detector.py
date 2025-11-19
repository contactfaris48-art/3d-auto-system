"""
Face detection infrastructure - Mediapipe integration
Infrastructure Layer - handles external dependencies
"""
import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Optional


class FaceLandmarkDetector:
    """Wrapper for Mediapipe Face Mesh detection"""
    
    def __init__(self):
        self._mp_face = mp.solutions.face_mesh
        self._face_mesh = self._mp_face.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def detect_landmarks(self, frame: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """
        Detect facial landmarks in frame
        Returns list of (x, y) coordinates or None if no face detected
        """
        # Convert BGR to RGB for Mediapipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        # Extract first face landmarks
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Convert normalized coordinates to pixel coordinates
        landmarks = [
            (int(landmark.x * w), int(landmark.y * h))
            for landmark in face_landmarks.landmark
        ]
        
        return landmarks
    
    def __del__(self):
        """Cleanup resources"""
        if hasattr(self, '_face_mesh'):
            self._face_mesh.close()


class FrameAnnotator:
    """Handles drawing annotations on video frames"""
    
    # Visual styling constants
    DROWSY_COLOR = (0, 0, 255)  # Red
    ACTIVE_COLOR = (0, 255, 0)  # Green
    TEXT_COLOR = (255, 255, 255)  # White
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    
    @staticmethod
    def draw_status(
        frame: np.ndarray,
        is_drowsy: bool,
        ear_value: float,
        frame_count: int
    ) -> np.ndarray:
        """Draw drowsiness status on frame"""
        height, width = frame.shape[:2]
        
        if is_drowsy:
            # Draw prominent drowsy warning
            cv2.rectangle(frame, (0, 0), (width, 100), FrameAnnotator.DROWSY_COLOR, -1)
            cv2.putText(
                frame,
                "DROWSY ALERT!",
                (width // 2 - 200, 60),
                FrameAnnotator.FONT,
                2,
                FrameAnnotator.TEXT_COLOR,
                3
            )
        else:
            # Draw status bar
            status_text = f"EAR: {ear_value:.3f} | Frames: {frame_count}"
            cv2.putText(
                frame,
                status_text,
                (10, 30),
                FrameAnnotator.FONT,
                0.7,
                FrameAnnotator.ACTIVE_COLOR,
                2
            )
            
            # Draw status indicator
            indicator_color = FrameAnnotator.ACTIVE_COLOR if ear_value >= 0.25 else (0, 165, 255)
            cv2.circle(frame, (width - 30, 30), 15, indicator_color, -1)
        
        return frame
    
    @staticmethod
    def draw_no_face_detected(frame: np.ndarray) -> np.ndarray:
        """Draw message when no face is detected"""
        height, width = frame.shape[:2]
        cv2.putText(
            frame,
            "No Face Detected",
            (width // 2 - 150, height // 2),
            FrameAnnotator.FONT,
            1,
            (0, 255, 255),
            2
        )
        return frame
