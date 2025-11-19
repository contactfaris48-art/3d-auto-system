"""
Application Service Layer - Orchestrates business logic
Coordinates between domain and infrastructure layers
"""
import numpy as np
from typing import Optional, Callable
from ..core.detector import (
    EyeAspectRatioCalculator,
    DrowsinessStateManager,
    EyeMetrics
)
from ..infrastructure.face_detector import FaceLandmarkDetector, FrameAnnotator


class DrowsinessDetectionService:
    """
    Main application service for drowsiness detection
    Coordinates all components following the Facade pattern
    """
    
    def __init__(
        self,
        threshold_frames: int = 20,
        on_drowsy_detected: Optional[Callable] = None
    ):
        # Initialize components
        self._face_detector = FaceLandmarkDetector()
        self._ear_calculator = EyeAspectRatioCalculator()
        self._state_manager = DrowsinessStateManager(threshold_frames)
        self._annotator = FrameAnnotator()
        
        # Optional callback for drowsiness alerts
        self._on_drowsy_detected = on_drowsy_detected
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a video frame for drowsiness detection
        Returns annotated frame
        """
        # Detect facial landmarks
        landmarks = self._face_detector.detect_landmarks(frame)
        
        if landmarks is None:
            return self._annotator.draw_no_face_detected(frame)
        
        # Calculate eye metrics
        eye_metrics = self._ear_calculator.calculate(landmarks)
        
        # Update state and check for drowsiness
        should_alert = self._state_manager.update(eye_metrics)
        
        # Trigger callback if drowsiness detected
        if should_alert and self._on_drowsy_detected:
            self._on_drowsy_detected()
        
        # Annotate frame
        annotated_frame = self._annotator.draw_status(
            frame,
            self._state_manager.is_drowsy,
            eye_metrics.average_ear,
            self._state_manager.consecutive_frames
        )
        
        return annotated_frame
    
    @property
    def is_drowsy(self) -> bool:
        """Current drowsiness state"""
        return self._state_manager.is_drowsy
    
    def reset(self):
        """Reset detection state"""
        self._state_manager.reset()
