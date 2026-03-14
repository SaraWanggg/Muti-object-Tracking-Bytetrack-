"""
Run tracking on MOT17 dataset sequences.
This script processes MOT17 sequences, runs tracking, and evaluates results.
"""
import cv2
import numpy as np
import argparse
from pathlib import Path
from src.tracker import SimpleTracker
import json


def load_mot_detections(det_file):
    """
    Load detections from MOT format file.
    
    MOT format: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>, <y>, <z>
    Returns:
        Dictionary mapping frame_id to list of detections [x, y, w, h, conf]
    """
    detections_by_frame = {}
    
    with open(det_file, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            frame_id = int(parts[0])
            x, y, w, h = map(float, parts[2:6])
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            
            if frame_id not in detections_by_frame:
                detections_by_frame[frame_id] = []
            
            detections_by_frame[frame_id].append([x, y, w, h, conf])
    
    return detections_by_frame


def save_mot_results(tracks, frame_id, output_file):
    """
    Save tracking results in MOT format.
    
    MOT format: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>, <y>, <z>
    """
    with open(output_file, 'a') as f:
        for track in tracks:
            bbox = track.get_current_box()
            x, y, w, h = map(int, bbox)
            f.write(f"{frame_id},{track.track_id},{x},{y},{w},{h},1,-1,-1,-1\n")


def run_mot_tracking(sequence_path, output_dir, use_detections=True):
    """
    Run tracking on a MOT sequence.
    
        sequence_path: Path to MOT sequence directory 
        output_dir: Directory to save results
        use_detections: If True, use provided detections; if False, use HOG
    """
    sequence_path = Path(sequence_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Read sequence info
    seqinfo_path = sequence_path / "seqinfo.ini"
    img_dir = sequence_path / "img1"
    
    # Parse seqinfo
    seqinfo = {}
    if seqinfo_path.exists():
        with open(seqinfo_path, 'r') as f:
            for line in f:
                if '=' in line:
                    key, value = line.strip().split('=')
                    seqinfo[key] = value
    
    # Get image files
    image_files = sorted(list(img_dir.glob("*.jpg")))
    if not image_files:
        print(f"Error: No images found in {img_dir}")
        return
    
    print(f"\nProcessing sequence: {sequence_path.name}")
    print(f"Total frames: {len(image_files)}")
    print(f"Image size: {seqinfo.get('imWidth', 'unknown')}x{seqinfo.get('imHeight', 'unknown')}")
    
    # Load detections if available
    detections_by_frame = None
    if use_detections:
        det_file = sequence_path / "det" / "det.txt"
        if det_file.exists():
            print(f"Loading detections from: {det_file}")
            detections_by_frame = load_mot_detections(det_file)
        else:
            print("Warning: Detection file not found, using HOG detector")
            use_detections = False
    
    # Initialize HOG if needed
    hog = None
    if not use_detections:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    
    # Initialize tracker (Expriment here)
    tracker = SimpleTracker(
        match_thresh= 0.3, # IoU threshold (lower = more lenient)
        max_age= 30, # Keep lost tracks for 30 frames
        n_init= 4 # Confirm after 4 detections
    )
    
    # Prepare output video
    first_img = cv2.imread(str(image_files[0]))
    height, width = first_img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(
        str(output_dir / f"{sequence_path.name}_tracked.mp4"),
        fourcc, 25, (width, height)
    )
    
    # Prepare results file
    results_file = output_dir / f"{sequence_path.name}.txt"
    if results_file.exists():
        results_file.unlink()
    
    # Define colors
    np.random.seed(42)
    colors = {}
    
    for frame_id, img_path in enumerate(image_files, start=1):
        frame = cv2.imread(str(img_path))
        
        if use_detections and frame_id in detections_by_frame:
            detections = [[x, y, w, h] for x, y, w, h, conf in detections_by_frame[frame_id]]
        else:
            (regions, _) = hog.detectMultiScale(
                frame, winStride=(8, 8), padding=(4, 4), scale=1.05
            )
            detections = [[x, y, w, h] for x, y, w, h in regions]
        
        active_tracks = tracker.update(detections)
        

        save_mot_results(active_tracks, frame_id, results_file)
        

        for track in active_tracks:
            bbox = track.get_current_box()
            x, y, w, h = map(int, bbox)
            
            if track.track_id not in colors:
                colors[track.track_id] = tuple(np.random.randint(0, 255, 3).tolist())
            color = colors[track.track_id]
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"ID: {track.track_id}"
            cv2.putText(frame, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        info = f"Frame: {frame_id}/{len(image_files)} | Tracks: {len(active_tracks)}"
        cv2.putText(frame, info, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        out_video.write(frame)
        
        if frame_id % 100 == 0:
            print(f"Processed {frame_id}/{len(image_files)} frames...")
    
    out_video.release()
    
    print(f"\n Tracking complete!")
    print(f"Results saved to: {results_file}")
    print(f"Video saved to: {output_dir / f'{sequence_path.name}_tracked.mp4'}")
    print(f"Total unique tracks: {tracker.next_id}")
    
    gt_file = sequence_path / "gt" / "gt.txt"
    if gt_file.exists():
        print(f"\nGround truth found. Run evaluation with:")
        print(f"python evaluate_mot.py --gt {gt_file} --results {results_file}")


def main():
    parser = argparse.ArgumentParser(description='Run tracking on MOT17 sequences')
    parser.add_argument(
        '--sequence',
        type=str,
        required=True,
        help='Sequence name (e.g., MOT17-02-SDP) or path to sequence directory'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/MOT17/train',
        help='Path to MOT17 data directory'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/MOT17',
        help='Directory to save results'
    )
    parser.add_argument(
        '--use-hog',
        action='store_true',
        help='Use HOG detector instead of provided detections'
    )
    
    args = parser.parse_args()
    
    if Path(args.sequence).exists():
        sequence_path = Path(args.sequence)
    else:
        sequence_path = Path(args.data_dir) / args.sequence
    
    if not sequence_path.exists():
        print(f"Error: Sequence not found at {sequence_path}")
        print("\nAvailable sequences should be in:")
        print(f"  {args.data_dir}/")
        return
    
    run_mot_tracking(sequence_path, args.output_dir, use_detections=not args.use_hog)


if __name__ == '__main__':
    main()
