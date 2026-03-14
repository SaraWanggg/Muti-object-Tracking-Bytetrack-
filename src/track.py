"""
Track class for managing individual object tracks.
"""
import numpy as np
from .kalman_filter import create_kalman_filter 


class Track:
    """
    Represents a single tracked object.
    Manages Kalman Filter state, track lifecycle, and metadata.
    """
    
    # Track states
    TENTATIVE = 'tentative'   # New track, not yet confirmed
    CONFIRMED = 'confirmed'   # Stable track
    LOST = 'lost'            # Track lost, waiting for re-detection
    
    def __init__(self, bbox, track_id, frame_id, n_init=3):
        """
        Initialize a new track.
        
        Args:
            bbox: Initial bounding box [x, y, w, h]
            track_id: Unique track identifier
            frame_id: Frame number when track was created
            n_init: Number of consecutive detections needed to confirm track
        """
        self.track_id = track_id #unique ID
        self.kf = create_kalman_filter(bbox) # This is Position Predictor
        
        # Track lifecycle
        self.state = self.TENTATIVE
        self.age = 0                    # Total frames since creation
        self.hits = 1                   # Successful detection matches
        self.time_since_update = 0      # Frames since last update
        self.n_init = n_init           # Frames needed for confirmation
        
        # History
        self.start_frame = frame_id
        self.bbox_history = [bbox]
        
    def predict(self):
        """Predict next state using Kalman Filter."""
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        
    def update(self, bbox):
        """
        Update track with new detection.
        bbox: New bounding box [x, y, w, h]
        """
        self.kf.update(bbox)
        self.hits += 1
        self.time_since_update = 0
        self.bbox_history.append(bbox)
        
        # Confirm track after enough consecutive hits
        if self.state == self.TENTATIVE and self.hits >= self.n_init:
            self.state = self.CONFIRMED
            
    def mark_missed(self):
        """Mark track as having no detection this frame."""
        if self.state == self.TENTATIVE:
            self.state = self.LOST
        elif self.time_since_update > 30:  # Configurable threshold
            self.state = self.LOST
            
    def get_predicted_box(self):
        """Get predicted bounding box from Kalman Filter."""
        return self.kf.get_state()
    
    def get_current_box(self):
        """Get most recent bounding box."""
        return self.kf.xk[:4]
    
    def is_confirmed(self):
        """Check if track is confirmed."""
        return self.state == self.CONFIRMED
    
    def is_tentative(self):
        """Check if track is tentative."""
        return self.state == self.TENTATIVE
    
    def is_lost(self):
        """Check if track is lost."""
        return self.state == self.LOST
    
    def to_dict(self):
        return {
            'track_id': self.track_id,
            'bbox': self.get_current_box().tolist(),
            'state': self.state,
            'age': self.age,
            'hits': self.hits,
            'time_since_update': self.time_since_update
        }
    
    def __repr__(self):
        return (f"Track(id={self.track_id}, state={self.state}, "
                f"age={self.age}, hits={self.hits})")
