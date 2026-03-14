"""
Main script to run multi-object tracking on video.
"""
import cv2
import numpy as np
from src.tracker import SimpleTracker
import argparse


def run_tracking(input_video, output_video, display=False):
    """
    Run tracking on input video and save results.
    
    Args:
        input_video: Path to input video
        output_video: Path to save output video
        display: Whether to display results in real-time
    """
    # Initialize HOG detector
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    
    # Initialize tracker
    tracker = SimpleTracker(
        match_thresh=0.3,
        max_age=30,
        n_init=3
    )
    
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print(f"Error: Could not open video {input_video}")
        return
    

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    print(f"Processing {total_frames} frames...")
    print(f"Output will be saved to: {output_video}")
    
    frame_count = 0
    
    # Define colors for different tracks
    np.random.seed(42)
    colors = {}
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect pedestrians
        (regions, _) = hog.detectMultiScale(
            frame,
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05
        )
        
        # Convert detections to list format
        detections = []
        for (x, y, w, h) in regions:
            detections.append([x, y, w, h])
        
        # Update tracker
        active_tracks = tracker.update(detections)
        
        # Draw tracks
        for track in active_tracks:
            bbox = track.get_current_box()
            x, y, w, h = map(int, bbox)
            

            if track.track_id not in colors:
                colors[track.track_id] = tuple(np.random.randint(0, 255, 3).tolist())
            color = colors[track.track_id]
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            
            label = f"ID: {track.track_id}"
            cv2.putText(
                frame, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
        
        info_text = f"Frame: {frame_count} | Tracks: {len(active_tracks)}"
        cv2.putText(
            frame, info_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        
        # Write frame
        out.write(frame)
        
        # Display if requested
        if display:
            cv2.imshow('Tracking', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        frame_count += 1
        if frame_count % 50 == 0:
            print(f"Processed {frame_count}/{total_frames} frames...")
    
    cap.release()
    out.release()
    if display:
        cv2.destroyAllWindows()
    
    print(f"\nFinished! Created: {output_video}")
    print(f"Total unique tracks: {tracker.next_id}")


def main():
    parser = argparse.ArgumentParser(description='Multi-object tracking')
    parser.add_argument(
        '--input',
        type=str,
        default='data/videos/vid.mp4',
        help='Input video path'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='output/tracked_video.mp4',
        help='Output video path'
    )
    parser.add_argument(
        '--display',
        action='store_true',
        help='Display tracking results in real-time'
    )
    
    args = parser.parse_args()
    run_tracking(args.input, args.output, args.display)


if __name__ == '__main__':
    main()
