"""
ByteTrack multi-object tracker implementation.
"""
import numpy as np
from .track import Track
from .utils import associate_detections_to_tracks


class ByteTracker:
    """
    ByteTrack tracker with two-stage association.
    - High/low confidence detection splitting
    - Two-stage matching for robustness
    """
    
    def __init__(
        self,
        high_thresh=0.6,
        low_thresh=0.1,
        match_thresh=0.8,
        second_match_thresh=0.5,
        max_age=30,
        n_init=3
    ):
        """
        Initialize ByteTracker
        
        Args:
            high_thresh: Confidence threshold for high-confidence detections
            low_thresh: Minimum confidence threshold
            match_thresh: IoU threshold for first association
            second_match_thresh: IoU threshold for second association
            max_age: Maximum frames to keep lost tracks
            n_init: Frames needed to confirm new track
        """
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.second_match_thresh = second_match_thresh
        self.max_age = max_age
        self.n_init = n_init
        
        self.tracks = []
        self.next_id = 0
        self.frame_id = 0
        
    def update(self, detections, scores=None):
        """
        Update tracker with new detections.
        
        Args:
            detections: List of bounding boxes [[x, y, w, h], ...]
            scores: Detection confidence scores (optional, for ByteTrack)
        
        Returns:
            List of active tracks
        """
        self.frame_id += 1
        
        # Convert to numpy arrays
        detections = np.array(detections)
        if scores is not None:
            scores = np.array(scores)
        else:
            scores = np.ones(len(detections))  # All high confidence
        
        # Step 1: Predict all tracks
        for track in self.tracks:
            track.predict()
        
        # ByteTrack two-stage association
        if len(detections) > 0:
            # Split detections by confidence
            high_mask = scores >= self.high_thresh
            high_dets = detections[high_mask]
            high_scores = scores[high_mask]
            
            low_mask = (scores >= self.low_thresh) & (scores < self.high_thresh)
            low_dets = detections[low_mask]
            
            # Stage 1: Match high-confidence detections with all tracks
            confirmed_tracks = [t for t in self.tracks if t.is_confirmed()]
            matches, unmatched_dets, unmatched_tracks = associate_detections_to_tracks(
                high_dets, confirmed_tracks, self.match_thresh
            )
            
            # Update matched tracks
            for det_idx, track_idx in matches:
                confirmed_tracks[track_idx].update(high_dets[det_idx])
            
            # Stage 2: Match low-confidence detections with unmatched tracks
            unmatched_track_objs = [confirmed_tracks[i] for i in unmatched_tracks]
            matches_low, unmatched_dets_low, still_unmatched = associate_detections_to_tracks(
                low_dets, unmatched_track_objs, self.second_match_thresh
            )
            
            # Update tracks matched in second stage
            for det_idx, track_idx in matches_low:
                unmatched_track_objs[track_idx].update(low_dets[det_idx])
            
            # Initialize new tracks for unmatched high-confidence detections
            for det_idx in unmatched_dets:
                self._initiate_track(high_dets[det_idx])
        
        # Mark unmatched tracks as missed
        for track in self.tracks:
            if track.time_since_update > 0:
                track.mark_missed()
        
        # Remove lost tracks
        self.tracks = [
            t for t in self.tracks 
            if not t.is_lost() and t.time_since_update <= self.max_age
        ]
        
        return self.get_active_tracks()
    
    def _initiate_track(self, bbox):
        """Create a new track."""
        track = Track(bbox, self.next_id, self.frame_id, self.n_init)
        self.tracks.append(track)
        self.next_id += 1
        
    def get_active_tracks(self):
        """Get list of confirmed active tracks."""
        return [t for t in self.tracks if t.is_confirmed()]
    
    def get_all_tracks(self):
        """Get all tracks (including tentative)."""
        return self.tracks
    
    def reset(self):
        """Reset tracker state."""
        self.tracks = []
        self.next_id = 0
        self.frame_id = 0


class SimpleTracker(ByteTracker):
    """
    Simplified tracker without confidence scores.
    
    Uses single-stage matching, suitable when you don't have 
    detection confidence scores (like with HOG).
    """
    
    def update(self, detections):
        """
        Update tracker with new detections (no confidence scores).
        
        Args:
            detections: List of bounding boxes [[x, y, w, h], ...]
        
        Returns:
            List of active tracks
        """
        self.frame_id += 1
        detections = np.array(detections)
        
        # Predict all tracks
        for track in self.tracks:
            track.predict()
        
        # Single-stage matching
        if len(detections) > 0:
            matches, unmatched_dets, unmatched_tracks = associate_detections_to_tracks(
                detections, self.tracks, self.match_thresh
            )
            
            # Update matched tracks
            for det_idx, track_idx in matches:
                self.tracks[track_idx].update(detections[det_idx])
            
            # Initialize new tracks
            for det_idx in unmatched_dets:
                self._initiate_track(detections[det_idx])
        
        # Mark unmatched tracks
        for track in self.tracks:
            if track.time_since_update > 0:
                track.mark_missed()
        
        # Remove lost tracks
        self.tracks = [
            t for t in self.tracks 
            if not t.is_lost() and t.time_since_update <= self.max_age
        ]
        
        return self.get_active_tracks()
