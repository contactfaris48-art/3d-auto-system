"""
Core drowsiness detection logic - Domain Layer
Follows Single Responsibility Principle
"""
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class EyeMetrics:
    """Value object for eye aspect ratio metrics"""
    left_ear: float
    right_ear: float
    average_ear: float
    
    @property
    def is_drowsy(self) -> bool:
        """Determines if eyes indicate drowsiness"""
        return self.average_ear < 0.25


class EyeAspectRatioCalculator:
    """Calculates Eye Aspect Ratio (EAR) from facial landmarks"""
    
    # Standard facial landmark indices for eyes
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    
    @staticmethod
    def _euclidean_distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance between two points"""
        return np.linalg.norm(np.array(p1) - np.array(p2))
    
    @staticmethod
    def _calculate_single_eye_ear(
        landmarks: List[Tuple[int, int]], 
        eye_indices: List[int]
    ) -> float:
        """Calculate EAR for a single eye"""
        # Vertical eye landmarks
        p1 = landmarks[eye_indices[1]]
        p2 = landmarks[eye_indices[5]]
        p3 = landmarks[eye_indices[2]]
        p4 = landmarks[eye_indices[4]]
        
        # Horizontal eye landmarks
        p5 = landmarks[eye_indices[0]]
        p6 = landmarks[eye_indices[3]]
        
        # Calculate distances
        vertical_1 = EyeAspectRatioCalculator._euclidean_distance(p2, p4)
        vertical_2 = EyeAspectRatioCalculator._euclidean_distance(p3, p5)
        horizontal = EyeAspectRatioCalculator._euclidean_distance(p1, p6)
        
        # Avoid division by zero
        if horizontal == 0:
            return 0.0
        
        # EAR formula
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear
    
    def calculate(self, landmarks: List[Tuple[int, int]]) -> EyeMetrics:
        """Calculate EAR for both eyes"""
        left_ear = self._calculate_single_eye_ear(landmarks, self.LEFT_EYE_INDICES)
        right_ear = self._calculate_single_eye_ear(landmarks, self.RIGHT_EYE_INDICES)
        average_ear = (left_ear + right_ear) / 2.0
        
        return EyeMetrics(left_ear, right_ear, average_ear)


class DrowsinessStateManager:
    """Manages drowsiness detection state with consecutive frame tracking"""
    
    def __init__(self, threshold_frames: int = 20):
        self._threshold_frames = threshold_frames
        self._consecutive_drowsy_frames = 0
        self._is_currently_drowsy = False
    
    def update(self, eye_metrics: EyeMetrics) -> bool:
        """
        Update state based on current eye metrics
        Returns True if drowsiness alert should be triggered
        """
        if eye_metrics.is_drowsy:
            self._consecutive_drowsy_frames += 1
        else:
            self._consecutive_drowsy_frames = 0
            self._is_currently_drowsy = False
        
        # Trigger alert if threshold exceeded
        if self._consecutive_drowsy_frames >= self._threshold_frames:
            was_previously_drowsy = self._is_currently_drowsy
            self._is_currently_drowsy = True
            # Return True only on state change to avoid repeated alerts
            return not was_previously_drowsy
        
        return False
    
    @property
    def is_drowsy(self) -> bool:
        """Current drowsiness state"""
        return self._is_currently_drowsy
    
    @property
    def consecutive_frames(self) -> int:
        """Number of consecutive drowsy frames"""
        return self._consecutive_drowsy_frames
    
    def reset(self):
        """Reset state"""
        self._consecutive_drowsy_frames = 0
        self._is_currently_drowsy = False
