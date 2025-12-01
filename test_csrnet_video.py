import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from collections import defaultdict


# -----------------------------------------------------------
# 1. SIMPLE OBJECT TRACKER (IOU-based tracking)
# -----------------------------------------------------------

class PersonTracker:
    """
    Tracks unique people across video frames using density map peaks.
    Uses IoU (Intersection over Union) for tracking consistency.
    """
    def __init__(self, iou_threshold=0.3, max_frames_to_skip=30):
        self.next_id = 1
        self.active_tracks = {}  # track_id -> {bbox, frames_since_seen, total_frames}
        self.iou_threshold = iou_threshold
        self.max_frames_to_skip = max_frames_to_skip
        self.unique_people_ids = set()
        
    def compute_iou(self, box1, box2):
        """Calculate Intersection over Union between two bounding boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def update(self, detections):
        """
        Update tracker with new detections
        detections: list of bounding boxes [(x1, y1, x2, y2), ...]
        Returns: list of track_ids for each detection
        """
        if len(detections) == 0:
            # Increment frames_since_seen for all tracks
            for track_id in list(self.active_tracks.keys()):
                self.active_tracks[track_id]['frames_since_seen'] += 1
                if self.active_tracks[track_id]['frames_since_seen'] > self.max_frames_to_skip:
                    del self.active_tracks[track_id]
            return []
        
        # Match detections to existing tracks using Hungarian algorithm
        track_ids = list(self.active_tracks.keys())
        
        if len(track_ids) > 0:
            # Create cost matrix (1 - IoU)
            cost_matrix = np.zeros((len(detections), len(track_ids)))
            for i, det in enumerate(detections):
                for j, track_id in enumerate(track_ids):
                    iou = self.compute_iou(det, self.active_tracks[track_id]['bbox'])
                    cost_matrix[i, j] = 1 - iou
            
            # Hungarian assignment
            det_indices, track_indices = linear_sum_assignment(cost_matrix)
            
            matched_detections = set()
            matched_tracks = set()
            assigned_ids = [None] * len(detections)
            
            # Process matches
            for det_idx, track_idx in zip(det_indices, track_indices):
                if cost_matrix[det_idx, track_idx] < (1 - self.iou_threshold):
                    track_id = track_ids[track_idx]
                    matched_detections.add(det_idx)
                    matched_tracks.add(track_id)
                    assigned_ids[det_idx] = track_id
                    
                    # Update track
                    self.active_tracks[track_id]['bbox'] = detections[det_idx]
                    self.active_tracks[track_id]['frames_since_seen'] = 0
                    self.active_tracks[track_id]['total_frames'] += 1
            
            # Remove old unmatched tracks
            for track_id in track_ids:
                if track_id not in matched_tracks:
                    self.active_tracks[track_id]['frames_since_seen'] += 1
                    if self.active_tracks[track_id]['frames_since_seen'] > self.max_frames_to_skip:
                        del self.active_tracks[track_id]
            
            # Create new tracks for unmatched detections
            for det_idx in range(len(detections)):
                if det_idx not in matched_detections:
                    new_id = self.next_id
                    self.next_id += 1
                    self.active_tracks[new_id] = {
                        'bbox': detections[det_idx],
                        'frames_since_seen': 0,
                        'total_frames': 1
                    }
                    self.unique_people_ids.add(new_id)
                    assigned_ids[det_idx] = new_id
        else:
            # No existing tracks, create new ones for all detections
            assigned_ids = []
            for det in detections:
                new_id = self.next_id
                self.next_id += 1
                self.active_tracks[new_id] = {
                    'bbox': det,
                    'frames_since_seen': 0,
                    'total_frames': 1
                }
                self.unique_people_ids.add(new_id)
                assigned_ids.append(new_id)
        
        return assigned_ids
    
    def get_unique_count(self):
        """Get total number of unique people tracked"""
        return len(self.unique_people_ids)


# -----------------------------------------------------------
# 2. LOAD CSRNet MODEL
# -----------------------------------------------------------

class CSRNet(nn.Module):
    def __init__(self):
        super(CSRNet, self).__init__()
        from torchvision import models

        frontend_layers = list(models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES).features.children())
        self.frontend = nn.Sequential(*frontend_layers[:23])

        def make_layers(cfg):
            layers = []
            in_channels = 512
            for v in cfg:
                if v == 'M':
                    layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
                else:
                    conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                    layers += [conv2d, nn.ReLU(inplace=True)]
                    in_channels = v
            layers.append(nn.Conv2d(512, 1, kernel_size=1))
            return nn.Sequential(*layers)

        self.backend = make_layers([512, 512, 512, 256, 128, 64])

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        return x


def load_model(model_path="csrnet.pt"):
    print("Loading CSRNet model...")
    
    try:
        model = torch.jit.load(model_path, map_location="cpu")
        print("Model loaded as TorchScript!")
    except Exception as e:
        print(f"TorchScript loading failed: {e}")
        print("Trying to load as state_dict...")
        model = CSRNet()
        state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        print("Model loaded as state_dict!")
    
    model.eval()
    return model


# -----------------------------------------------------------
# 3. PREPROCESS IMAGE
# -----------------------------------------------------------

def preprocess(img):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img_rgb).unsqueeze(0)
    return img_tensor


# -----------------------------------------------------------
# 4. EXTRACT PERSON LOCATIONS FROM DENSITY MAP
# -----------------------------------------------------------

def extract_person_locations(density_map, threshold_percentile=90, min_distance=20):
    """
    Extract approximate person locations from density map using peak detection
    
    Args:
        density_map: 2D numpy array of density values
        threshold_percentile: Only consider peaks above this percentile
        min_distance: Minimum distance between detected peaks
    
    Returns:
        List of bounding boxes [(x1, y1, x2, y2), ...]
    """
    from scipy.ndimage import maximum_filter
    
    # Threshold the density map
    threshold = np.percentile(density_map, threshold_percentile)
    binary_map = density_map > threshold
    
    # Find local maxima
    local_max = maximum_filter(density_map, size=min_distance) == density_map
    peaks = binary_map & local_max
    
    # Get coordinates of peaks
    y_coords, x_coords = np.where(peaks)
    
    # Create bounding boxes around each peak
    bbox_size = min_distance
    bboxes = []
    
    for x, y in zip(x_coords, y_coords):
        x1 = max(0, x - bbox_size // 2)
        y1 = max(0, y - bbox_size // 2)
        x2 = min(density_map.shape[1], x + bbox_size // 2)
        y2 = min(density_map.shape[0], y + bbox_size // 2)
        bboxes.append((x1, y1, x2, y2))
    
    return bboxes


# -----------------------------------------------------------
# 5. PROCESS VIDEO WITH TRACKING
# -----------------------------------------------------------

def process_video_with_tracking(model, video_path, output_path="output_tracked.mp4", 
                                show_preview=True, resize_factor=1.0):
    """
    Process video and track unique people across frames
    """
    print(f"\nProcessing video with person tracking: {video_path}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("ERROR: Could not open video file.")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info: {width}x{height} @ {fps}fps, Total frames: {total_frames}")
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize tracker
    tracker = PersonTracker(iou_threshold=0.3, max_frames_to_skip=30)
    
    # Storage
    frame_counts = []
    unique_counts = []
    frame_number = 0
    
    print("\nProcessing frames with tracking...")
    print("This will take time for accurate results - please be patient!")
    print("-" * 60)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_number += 1
        
        # Resize if needed
        if resize_factor != 1.0:
            process_frame = cv2.resize(frame, None, fx=resize_factor, fy=resize_factor)
            scale_x = width / process_frame.shape[1]
            scale_y = height / process_frame.shape[0]
        else:
            process_frame = frame
            scale_x = scale_y = 1.0
        
        # Run CSRNet inference
        with torch.no_grad():
            img_tensor = preprocess(process_frame)
            density_map = model(img_tensor)
            density = density_map.squeeze().cpu().numpy()
        
        # Extract person locations from density map
        detections = extract_person_locations(density, threshold_percentile=85, min_distance=15)
        
        # Scale detections back to original frame size
        scaled_detections = [
            (int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y))
            for x1, y1, x2, y2 in detections
        ]
        
        # Update tracker
        track_ids = tracker.update(scaled_detections)
        
        # Get counts
        frame_count = len(scaled_detections)
        unique_count = tracker.get_unique_count()
        
        frame_counts.append(frame_count)
        unique_counts.append(unique_count)
        
        # Create overlay
        overlay_frame = frame.copy()
        
        # Draw bounding boxes with track IDs and unique colors
        for bbox, track_id in zip(scaled_detections, track_ids):
            if track_id is not None:
                x1, y1, x2, y2 = bbox
                # Generate unique, vibrant color for each track_id using HSV
                # This ensures distinct colors that are easy to distinguish
                hue = (track_id * 37) % 180  # Spread colors across spectrum
                saturation = 255
                value = 255
                # Convert HSV to BGR for OpenCV
                hsv_color = np.uint8([[[hue, saturation, value]]])
                bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
                color = (int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2]))
                
                # Draw thicker, more visible bounding box
                cv2.rectangle(overlay_frame, (x1, y1), (x2, y2), color, 3)
                
                # Add semi-transparent filled rectangle for ID label background
                label = f"ID:{track_id}"
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                
                # Draw label background
                cv2.rectangle(overlay_frame, 
                            (x1, y1 - label_height - 10), 
                            (x1 + label_width + 10, y1), 
                            color, -1)
                
                # Draw label text in white for contrast
                cv2.putText(overlay_frame, label, (x1 + 5, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add statistics overlay
        stats_text = [
            f"Frame: {frame_number}/{total_frames}",
            f"Current Count: {frame_count}",
            f"UNIQUE PEOPLE: {unique_count}",
            f"Active Tracks: {len(tracker.active_tracks)}"
        ]
        
        y_offset = 30
        for i, text in enumerate(stats_text):
            color = (0, 255, 0) if i != 2 else (0, 255, 255)  # Highlight unique count
            thickness = 2 if i != 2 else 3
            cv2.putText(overlay_frame, text, (15, y_offset + i * 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, thickness)
        
        # Write frame
        out.write(overlay_frame)
        
        # Show preview
        if show_preview:
            preview = cv2.resize(overlay_frame, (1280, 720))
            cv2.imshow('Person Tracking', preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nStopped by user")
                break
        
        # Progress
        if frame_number % 10 == 0 or frame_number == total_frames:
            percent = (frame_number / total_frames) * 100
            print(f"[{percent:5.1f}%] Frame {frame_number:3d}/{total_frames} | "
                  f"Current: {frame_count:2d} | Unique: {unique_count:3d}")
    
    # Cleanup
    cap.release()
    out.release()
    if show_preview:
        cv2.destroyAllWindows()
    
    # Final statistics
    print("\n" + "=" * 60)
    print("VIDEO ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Output saved to: {output_path}")
    print(f"Total frames processed: {frame_number}")
    print(f"Average people per frame: {np.mean(frame_counts):.1f}")
    print(f"Max people in single frame: {int(np.max(frame_counts))}")
    print(f"\n*** TOTAL UNIQUE PEOPLE DETECTED: {unique_count} ***")
    print("=" * 60)
    
    # Plot results (don't show, just save)
    plot_tracking_results(frame_counts, unique_counts, fps, show_plot=False)
    
    print("\nAll processing complete. Exiting...")
    
    return {
        'unique_count': unique_count,
        'frame_counts': frame_counts,
        'unique_counts_over_time': unique_counts
    }


def plot_tracking_results(frame_counts, unique_counts, fps, show_plot=False):
    """Plot tracking statistics"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    frames = list(range(len(frame_counts)))
    time_seconds = [f / fps for f in frames]
    
    # Plot 1: People per frame vs Unique people
    ax1.plot(time_seconds, frame_counts, label='People in Frame', color='blue', alpha=0.7, linewidth=1.5)
    ax1.plot(time_seconds, unique_counts, label='Cumulative Unique People', color='red', linewidth=2.5)
    ax1.set_xlabel('Time (seconds)', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Person Tracking Over Time', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Unique people accumulation
    ax2.plot(time_seconds, unique_counts, color='green', linewidth=2.5)
    ax2.fill_between(time_seconds, unique_counts, alpha=0.3, color='green')
    ax2.set_xlabel('Time (seconds)', fontsize=12)
    ax2.set_ylabel('Unique People Count', fontsize=12)
    ax2.set_title(f'Total Unique People: {unique_counts[-1]}', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tracking_results.png', dpi=150, bbox_inches='tight')
    print("\nTracking plot saved as 'tracking_results.png'")
    
    if show_plot:
        plt.show()
    else:
        plt.close(fig)  # Close figure without showing


# -----------------------------------------------------------
# 6. MAIN
# -----------------------------------------------------------

if __name__ == "__main__":
    MODEL_PATH = "csrnet.pt"
    VIDEO_PATH = "Shopping.mp4"
    OUTPUT_PATH = "output_tracked_unique.mp4"
    
    # Load model
    model = load_model(MODEL_PATH)
    
    # Process video with tracking for UNIQUE people count
    # resize_factor: 1.0 = full resolution (most accurate)
    #                0.5 = half resolution (faster, still good accuracy)
    results = process_video_with_tracking(
        model,
        VIDEO_PATH,
        output_path=OUTPUT_PATH,
        show_preview=True,
        resize_factor=1.0  # Use 1.0 for maximum accuracy
    )
    
    print(f"\n✓ Final Answer: {results['unique_count']} unique people in the video")
    print("\nScript finished. Exiting now.")
    
    # Exit the script cleanly
    import sys
    sys.exit(0)