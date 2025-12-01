# CSRNet Crowd Counting & People Tracking

A complete implementation of CSRNet (Congested Scene Recognition Network) for crowd counting and people tracking in images and videos. This project provides tools for density map estimation, real-time video processing, and unique person tracking across video frames.

## 🎯 Features

- **Image Crowd Counting**: Estimate crowd density and count people in static images
- **Video Processing**: Process videos frame-by-frame with crowd counting
- **Person Tracking**: Track unique individuals across video frames using IoU-based tracking
- **Density Map Visualization**: Generate heat maps showing crowd distribution
- **Model Conversion**: Convert PyTorch models to ONNX and TFLite for mobile deployment
- **Real-time Preview**: Live preview during video processing

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- OpenCV
- NumPy
- Matplotlib
- SciPy
- TensorFlow (for model conversion)

See `requirements.txt` for complete dependencies.

## 🚀 Installation

1. **Clone or download this repository**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download pre-trained model**
   - Place your CSRNet model file as `csrnet.pt` in the project root
   - Alternatively, use `partBmodel_best.pth.tar` for the Part B dataset model

## 📖 Usage

### 1. Image Crowd Counting

Process a single image to estimate crowd count:

```bash
python test_csrnet.py
```

**Configuration** (edit in script):
- `MODEL_PATH`: Path to your model file (default: `csrnet.pt`)
- `IMAGE_PATH`: Path to input image (default: `gettyimages-79378066-612x612.jpg`)

**Output**:
- Displays input image and density map side-by-side
- Prints estimated crowd count
- Shows visualization with matplotlib

### 2. Video Crowd Counting with Person Tracking

Process videos to count and track unique people:

```bash
python test_csrnet_video.py
```

**Configuration** (edit in script):
- `MODEL_PATH`: Path to model (default: `csrnet.pt`)
- `VIDEO_PATH`: Input video path (default: `Shopping.mp4`)
- `OUTPUT_PATH`: Output video path (default: `output_tracked_unique.mp4`)
- `resize_factor`: Processing resolution (1.0 = full, 0.5 = half for faster processing)

**Features**:
- **Real-time tracking**: Each person gets a unique ID and color-coded bounding box
- **Unique count**: Tracks total unique individuals throughout the video
- **Statistics overlay**: Shows frame number, current count, and unique people count
- **Progress tracking**: Displays processing progress in terminal
- **Results visualization**: Generates `tracking_results.png` with statistics

**Controls**:
- Press `q` during preview to stop processing early

**Output**:
- Processed video with bounding boxes and IDs
- Statistics printed to console
- `tracking_results.png`: Graph showing counts over time

### 3. Model Conversion

Convert PyTorch models to other formats for deployment:

```bash
python convert.py
```

**Supported conversions**:
- PyTorch → ONNX (for cross-platform deployment)
- PyTorch → TFLite (for mobile/embedded devices)

**Methods available**:
1. **AI Edge Torch** (Google's official converter)
2. **Nobuco** (Alternative converter)
3. **Online converter** (via convertmodel.com)
4. **ONNX → TensorFlow → TFLite** (manual pipeline)

**For TFLite conversion via SavedModel**:
```bash
# First convert ONNX to TensorFlow SavedModel
onnx2tf -i csrnet.onnx -o csrnet_tf_model

# Then convert to TFLite
python savedmodel_to_tflite.py
```

## 🏗️ Project Structure

```
.
├── test_csrnet.py              # Single image crowd counting
├── test_csrnet_video.py        # Video processing with tracking
├── convert.py                  # Model format conversion
├── savedmodel_to_tflite.py     # TensorFlow SavedModel to TFLite
├── csrnet.pt                   # Pre-trained CSRNet model
├── partBmodel_best.pth.tar     # Alternative model checkpoint
├── csrnet.onnx                 # ONNX exported model
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── Shopping.mp4                # Sample video (if available)
└── output/                     # Generated outputs
    ├── output_tracked_unique.mp4
    ├── tracking_results.png
    └── crowd_count_plot.png
```

## 🔬 How It Works

### CSRNet Architecture

CSRNet uses a **VGG-16 frontend** with dilated convolutions in the backend to generate density maps:

1. **Frontend**: First 10 layers of VGG-16 (pre-trained on ImageNet)
2. **Backend**: Dilated convolutional layers with increasing receptive fields
3. **Output**: Single-channel density map where pixel intensity represents local crowd density

### Person Tracking Algorithm

The video tracker uses **IoU-based tracking** with Hungarian algorithm for assignment:

1. **Detection**: Extract person locations from density map peaks
2. **Matching**: Match detections to existing tracks using IoU (Intersection over Union)
3. **Assignment**: Hungarian algorithm for optimal detection-track pairing
4. **Track Management**: Create new tracks for unmatched detections, remove stale tracks
5. **Unique Counting**: Maintain set of all track IDs seen throughout video

**Key Parameters**:
- `iou_threshold=0.3`: Minimum IoU for matching detection to track
- `max_frames_to_skip=30`: Maximum frames before track is considered lost
- `threshold_percentile=85`: Density threshold for person detection
- `min_distance=15`: Minimum distance between detected peaks

## 🎨 Output Examples

### Image Processing
- Original image alongside density heatmap
- Estimated count displayed on visualization

### Video Processing
- Bounding boxes with unique IDs for each person
- Color-coded tracks (consistent colors per person)
- Overlay statistics:
  - Frame number
  - Current people count
  - Total unique people
  - Active tracks

### Tracking Graphs
- Line plot: People per frame vs cumulative unique count
- Area plot: Unique people accumulation over time

## ⚙️ Model Details

### Input
- RGB images
- Normalized with ImageNet mean/std:
  - Mean: `[0.485, 0.456, 0.406]`
  - Std: `[0.229, 0.224, 0.225]`

### Output
- Density map (1-channel)
- Crowd count = sum of all density map values

### Supported Models
- **TorchScript** (`.pt`, `.pth`)
- **State Dict** (`.pth.tar`)
- **ONNX** (`.onnx`)
- **TFLite** (`.tflite`) - via conversion

## 🔧 Customization

### Adjust Tracking Sensitivity

In `test_csrnet_video.py`, modify:

```python
tracker = PersonTracker(
    iou_threshold=0.3,        # Lower = stricter matching (fewer false positives)
    max_frames_to_skip=30     # Higher = tracks persist longer during occlusions
)

detections = extract_person_locations(
    density,
    threshold_percentile=85,  # Higher = fewer detections (stricter)
    min_distance=15           # Minimum pixels between detected people
)
```

### Change Processing Speed

```python
results = process_video_with_tracking(
    model,
    VIDEO_PATH,
    resize_factor=0.5  # 0.5 = 2x faster, 0.25 = 4x faster (lower accuracy)
)
```

### Disable Live Preview

```python
results = process_video_with_tracking(
    model,
    VIDEO_PATH,
    show_preview=False  # No OpenCV window, faster processing
)
```

## 📊 Performance Tips

1. **Faster Processing**: Use `resize_factor=0.5` (processes at half resolution)
2. **Better Accuracy**: Use `resize_factor=1.0` (full resolution, slower)
3. **GPU Acceleration**: Ensure CUDA is installed and model is on GPU:
   ```python
   model = load_model(MODEL_PATH)
   model = model.cuda()  # Move to GPU
   img_tensor = img_tensor.cuda()
   ```
4. **Batch Processing**: For multiple images, process in batches

## 🐛 Troubleshooting

### Model Loading Issues
```
Error: Can't load model
```
- Ensure model file exists
- Check model format (TorchScript vs state_dict)
- Try loading with `weights_only=False`

### Memory Issues
```
CUDA out of memory
```
- Reduce `resize_factor` to 0.5 or 0.25
- Process fewer frames at once
- Close other GPU applications

### Poor Tracking Results
- Increase `threshold_percentile` (85-95) for stricter detection
- Adjust `iou_threshold` (0.2-0.5) for matching sensitivity
- Tune `min_distance` based on expected crowd density

### Video Output Issues
```
Can't write video
```
- Check write permissions
- Try different codec: `cv2.VideoWriter_fourcc(*'XVID')`
- Ensure output directory exists

## 📚 References

- **CSRNet Paper**: [Li et al. - "CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes"](https://arxiv.org/abs/1802.10062)
- **Original Implementation**: [leeyeehoo/CSRNet-pytorch](https://github.com/leeyeehoo/CSRNet-pytorch)
- **VGG-16**: Pre-trained on ImageNet for feature extraction

## 📝 License

This project is provided as-is for educational and research purposes. Please cite the original CSRNet paper if used in academic work.

## 🤝 Contributing

Improvements and bug fixes are welcome! Consider contributing:
- Better tracking algorithms (SORT, DeepSORT)
- GPU optimization
- Additional model formats
- UI improvements

## 📧 Support

For issues and questions:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure model files are present and valid

## 🎯 Future Enhancements

- [ ] Real-time webcam processing
- [ ] Multi-GPU support for faster video processing
- [ ] REST API for cloud deployment
- [ ] Mobile app integration (TFLite)
- [ ] Advanced tracking (DeepSORT, ByteTrack)
- [ ] Crowd behavior analysis
- [ ] Export to JSON/CSV for further analysis

---

**Made with ❤️ for crowd analysis and computer vision research**
