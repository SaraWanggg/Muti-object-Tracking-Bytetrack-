"""
Quick test to verify the tracker implementation.
"""
import numpy as np
from src.tracker import SimpleTracker


def test_tracker():
    """Test basic tracker functionality."""
    print("Testing tracker implementation...")
    
    # Initialize tracker
    tracker = SimpleTracker(
        match_thresh=0.3,
        max_age=10,
        n_init=2
    )
    
    # Simulate detections for 10 frames
    # Object 1: moves from (50, 50) to (60, 50)
    # Object 2: appears at frame 3 at (100, 100)
    
    print("\n--- Frame 1 ---")
    detections = [[50, 50, 30, 60]]
    tracks = tracker.update(detections)
    print(f"Detections: {len(detections)}, Active tracks: {len(tracks)}")
    for t in tracker.get_all_tracks():
        print(f"  {t}")
    
    print("\n--- Frame 2 ---")
    detections = [[51, 50, 30, 60]]
    tracks = tracker.update(detections)
    print(f"Detections: {len(detections)}, Active tracks: {len(tracks)}")
    for t in tracker.get_all_tracks():
        print(f"  {t}")
    
    print("\n--- Frame 3 ---")
    detections = [[52, 50, 30, 60], [100, 100, 30, 60]]
    tracks = tracker.update(detections)
    print(f"Detections: {len(detections)}, Active tracks: {len(tracks)}")
    for t in tracker.get_all_tracks():
        print(f"  {t}")
    
    print("\n--- Frame 4 ---")
    detections = [[53, 50, 30, 60], [101, 100, 30, 60]]
    tracks = tracker.update(detections)
    print(f"Detections: {len(detections)}, Active tracks: {len(tracks)}")
    for t in tracker.get_all_tracks():
        print(f"  {t}")
    
    print("\n--- Frame 5 (object 1 missing) ---")
    detections = [[102, 100, 30, 60]]
    tracks = tracker.update(detections)
    print(f"Detections: {len(detections)}, Active tracks: {len(tracks)}")
    for t in tracker.get_all_tracks():
        print(f"  {t}")
    
    print("\n--- Final Summary ---")
    print(f"Total tracks created: {tracker.next_id}")
    print(f"Active tracks: {len(tracker.get_active_tracks())}")
    print(f"All tracks (including lost): {len(tracker.get_all_tracks())}")
    
    print("\n✅ Test completed successfully!")
    return tracker


if __name__ == '__main__':
    tracker = test_tracker()
