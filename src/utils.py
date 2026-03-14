"""
Utility functions for multi-object tracking.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def bb_intersection_over_union(boxA, boxB):
    """
    Calculate IoU between two bounding boxes.
    
    Args:
        boxA, boxB: Bounding boxes in format [x, y, w, h]
    
    Returns:
        IoU score (0 to 1)
    """
    # Convert from [x, y, w, h] to [x1, y1, x2, y2]
    boxA_xyxy = [boxA[0], boxA[1], boxA[0] + boxA[2], boxA[1] + boxA[3]]
    boxB_xyxy = [boxB[0], boxB[1], boxB[0] + boxB[2], boxB[1] + boxB[3]]
    
    # Determine intersection coordinates
    xA = max(boxA_xyxy[0], boxB_xyxy[0])
    yA = max(boxA_xyxy[1], boxB_xyxy[1])
    xB = min(boxA_xyxy[2], boxB_xyxy[2])
    yB = min(boxA_xyxy[3], boxB_xyxy[3])
    
    # Compute intersection area
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    
    # Compute areas of both boxes
    boxAArea = (boxA_xyxy[2] - boxA_xyxy[0] + 1) * (boxA_xyxy[3] - boxA_xyxy[1] + 1)
    boxBArea = (boxB_xyxy[2] - boxB_xyxy[0] + 1) * (boxB_xyxy[3] - boxB_xyxy[1] + 1)
    
    # Compute IoU
    iou = interArea / float(boxAArea + boxBArea - interArea)
    
    return iou


def compute_iou_matrix(detections, tracks):
    """
    Compute IoU matrix between detections and tracks.
    
    Args:
        detections: List of detection boxes [[x, y, w, h], ...]
        tracks: List of Track objects
    
    Returns:
        IoU matrix of shape (len(detections), len(tracks))
    """
    iou_matrix = np.zeros((len(detections), len(tracks)))
    
    for d, det in enumerate(detections):
        for t, track in enumerate(tracks):
            predicted_box = track.get_predicted_box()
            iou_matrix[d, t] = bb_intersection_over_union(det, predicted_box)
    
    return iou_matrix


def associate_detections_to_tracks(detections, tracks, iou_threshold=0.3):
    """
    Assign detections to tracked objects using Hungarian algorithm.
    
    Args:
        detections: List of detection boxes [[x, y, w, h], ...]
        tracks: List of Track objects
        iou_threshold: Minimum IoU for a valid match
    
    Returns:
        matches: List of (detection_idx, track_idx) pairs
        unmatched_detections: List of detection indices
        unmatched_tracks: List of track indices
    """
    if len(tracks) == 0:
        return [], list(range(len(detections))), []
    
    if len(detections) == 0:
        return [], [], list(range(len(tracks)))
    
    # Compute IoU cost matrix
    iou_matrix = compute_iou_matrix(detections, tracks)
    
    # Hungarian algorithm (maximize IoU = minimize -IoU)
    det_indices, track_indices = linear_sum_assignment(-iou_matrix)
    
    # Filter matches by threshold
    matches = []
    unmatched_detections = list(range(len(detections)))
    unmatched_tracks = list(range(len(tracks)))
    
    for det_idx, track_idx in zip(det_indices, track_indices):
        if iou_matrix[det_idx, track_idx] >= iou_threshold:
            matches.append((det_idx, track_idx))
            unmatched_detections.remove(det_idx)
            unmatched_tracks.remove(track_idx)
    
    return matches, unmatched_detections, unmatched_tracks


def xywh_to_xyxy(bbox):
    """Convert [x, y, w, h] to [x1, y1, x2, y2]."""
    return [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]


def xyxy_to_xywh(bbox):
    """Convert [x1, y1, x2, y2] to [x, y, w, h]."""
    return [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]]
