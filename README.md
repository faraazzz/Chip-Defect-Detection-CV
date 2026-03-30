# Detecting and Classifying Defects in Chips with Computer Vision

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00BFFF?style=for-the-badge&logo=github&logoColor=white)](https://ultralytics.com)
[![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![AWS S3](https://img.shields.io/badge/AWS_S3-FF9900?style=for-the-badge&logo=amazon-aws&logoColor=white)](https://aws.amazon.com/s3/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)

> A production-ready web application that detects PCB manufacturing defects using **YOLOv8** object detection and classifies semiconductor wafer failure patterns using a **custom CNN** — accessible through a Flask web interface with AWS S3 cloud integration.

---

## 📸 Screenshots

### Main Dashboard
![Main Page GUI](Images/Main%20Page%20GUI.png)

### System Architecture
![System Architecture](Images/System%20Architectute.png)

### User Data Flow
![User Data Flow](Images/User%20Data%20Flow.png)

### PCB Defect Detection Output
![PCB Defect GUI](Images/PCB%20Defect%20GUI.png)

### Wafer Defect Classification Output
![Wafer Defect GUI](Images/Wafer%20Defect%20GUI.png)

### Data Info Dashboard
![Data Info GUI](Images/Data%20Info%20GUI.png)

---

## 🎯 What This Project Does

This system tackles **semiconductor quality control** using two complementary computer vision models:

| Module | Input | Model | Output |
|---|---|---|---|
| **PCB Defect Detection** | PCB image (.jpg/.png) | YOLOv8s (custom trained) | Bounding boxes around defects |
| **Wafer Defect Classification** | Wafer map (.csv) | Custom CNN (PyTorch) | 9-class probability chart + heatmap |

Both modules are deployed through a Flask web app with AWS S3 cloud storage, user feedback collection, and an image transformation pipeline.

---

## 🔍 Defect Classes

### PCB Defects — YOLOv8 (6 classes)

| Class | Description |
|---|---|
| `mouse_bite` | Small notches on PCB edges |
| `spur` | Thin copper protrusions |
| `short` | Unintended copper connections |
| `spurious_copper` | Unwanted copper deposits |
| `open_circuit` | Missing copper connections |
| `missing_hole` | Absent drill holes |

### Wafer Failure Patterns — CNN (9 classes)

| Class | Pattern |
|---|---|
| `Center` | Defects clustered at center |
| `Donut` | Ring-shaped defect pattern |
| `Edge-Loc` | Localized edge defects |
| `Edge-Ring` | Full edge ring defects |
| `Loc` | Localized random defects |
| `Near-full` | Almost full wafer failure |
| `Random` | Randomly distributed defects |
| `Scratch` | Linear scratch patterns |
| `None` | No defects detected |

---

## 🧠 Model Architecture

### CNN — Wafer Defect Classifier (PyTorch)

```python
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)           # → 32 x 16 x 16
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)           # → 64 x 8 x 8
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)           # → 128 x 4 x 4
        )
        self.fc1 = nn.Linear(4 * 4 * 128, 625)   # Kaiming init
        self.fc2 = nn.Linear(625, 9)              # 9 defect classes

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
```

### YOLOv8 — PCB Defect Detection

```python
from ultralytics import YOLO

model = YOLO('Models/best.pt')  # custom-trained YOLOv8s

results = model.predict(
    source=image_path,
    conf=0.25,       # confidence threshold
    save=True,
    project='runs/detect',
    name='predict'
)

for result in results:
    for box in result.boxes:
        class_id   = int(box.cls[0])
        confidence = float(box.conf[0])
        defect     = model.names[class_id]
        print(f"Detected: {defect} ({confidence:.2%})")
```

### Wafer Heatmap — Custom Color Mapping

```python
def visualize_wafer(wafer_map):
    # Purple = background | Green = silicon | Yellow = defect
    color_map = {
        0: [0.4, 0.0, 0.6],   # Purple
        1: [0.0, 0.7, 0.0],   # Green
        2: [1.0, 1.0, 0.0],   # Yellow
    }
    rgb = np.zeros((*wafer_map.shape, 3))
    for val, color in color_map.items():
        rgb[wafer_map == val] = color

    plt.figure(figsize=(6, 6))
    plt.imshow(rgb, interpolation='nearest')
    plt.axis('off')
    plt.savefig('static/results/wafer_heatmap.png', dpi=150)
```

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────┐
│             Flask Web Application            │
│                   app.py                     │
└──────┬───────────────┬───────────────┬───────┘
       │               │               │
   ┌───▼────┐      ┌───▼────┐    ┌────▼──────┐
   │  M1f   │      │  M2f   │    │ Data_infof│
   │  PCB   │      │ Wafer  │    │  S3 Mgmt  │
   └───┬────┘      └───┬────┘    └────┬──────┘
       │               │              │
   ┌───▼────┐      ┌───▼────┐         │
   │YOLOv8s │      │  CNN   │         │
   │best.pt │      │ .pth   │         │
   └───┬────┘      └───┬────┘         │
       │               │              │
       └───────────────┴──────────────┘
                       │
               ┌───────▼────────┐
               │    AWS S3      │
               │  pcbdataset1   │
               │  waferdataset2 │
               └────────────────┘
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- AWS account with S3 access
- CUDA GPU (optional — falls back to CPU automatically)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/faraazzz/Chip-Defect-Detection-CV.git
cd Chip-Defect-Detection-CV

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install flask torch torchvision ultralytics boto3 \
            pandas numpy matplotlib pillow scikit-learn openpyxl
```

### Configure AWS Credentials

Create a `.env` file in the root (do **not** commit this):

```env
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1
```

Load before running:

```bash
# Linux/Mac
export $(cat .env | xargs)

# Windows PowerShell
Get-Content .env | ForEach-Object {
    $k, $v = $_ -split '=', 2
    [System.Environment]::SetEnvironmentVariable($k, $v)
}
```

### Run the App

```bash
cd Codes
python app.py
# Visit: http://localhost:5001
```

---

## 📁 Project Structure

```
Chip-Defect-Detection-CV/
│
├── 📄 README.md
│
├── 🌐 Codes/
│   ├── app.py                   # Flask entry point & Blueprint registration
│   ├── M1f.py                   # PCB detection — YOLO + S3 upload
│   ├── M2f.py                   # Wafer classification — CNN + S3 upload
│   ├── Data_infof.py            # S3 bucket dashboard & file stats
│   ├── feedback_counter.py      # User feedback tracking → S3
│   ├── CNN2.py                  # CNN model class definition
│   ├── matplotlib_config.py     # Matplotlib non-interactive backend
│   │
│   ├── main.ipynb               # End-to-end workflow notebook
│   ├── CNN.ipynb                # CNN training & EDA
│   ├── YOLO.ipynb               # YOLOv8 training notebook
│   ├── EDA_data1.ipynb          # PCB dataset analysis
│   └── EDA_data2.ipynb          # Wafer dataset analysis
│
├── 🤖 Models/
│   ├── best.pt                  # YOLOv8s trained on PCB defects (21.5 MB)
│   └── cnn_model.pth            # CNN trained on wafer maps (5.3 MB)
│
├── 🖼️ Images/                   # GUI screenshots for documentation
│
├── 🌐 templates/
│   ├── index.html               # Landing page
│   ├── index2.html              # PCB detection page
│   ├── index3.html              # Wafer classification page
│   └── data_info.html           # S3 data dashboard
│
├── 📦 static/
│   ├── uploads/                 # User uploaded files
│   ├── outputs/                 # YOLO bounding box outputs
│   ├── results/                 # Wafer heatmaps & probability charts
│   └── transforms/              # PCB image transformations
│
└── 🔄 Transform_Data/           # Augmented dataset samples
    ├── original/
    ├── rotate/
    ├── crop/
    ├── color_space/
    ├── cutout/
    └── labels/                  # YOLO annotation files (.txt)
```

---

## 🌐 Flask Routes

| Route | File | Description |
|---|---|---|
| `GET /` | `app.py` | Landing page |
| `GET /pcb/` | `M1f.py` | PCB upload page |
| `POST /pcb/upload` | `M1f.py` | Process PCB image → YOLO detection |
| `POST /pcb/feedback` | `M1f.py` | Submit prediction feedback |
| `GET /wafer/` | `M2f.py` | Wafer upload page |
| `POST /wafer/upload` | `M2f.py` | Process wafer CSV → CNN classification |
| `GET /data_info/` | `Data_infof.py` | S3 bucket stats dashboard |

---

## 🔄 Image Transformation Pipeline (PCB)

For each uploaded PCB image, 4 augmentations are generated and saved to S3:

```
Uploaded Image
    │
    ├──► Original         (saved as-is)
    ├──► Rotate 45°       (imgaug rotation)
    ├──► Crop             (50–300px region extraction)
    ├──► Cutout           (internal region masking)
    └──► Grayscale        (color space conversion)
```

---

## ☁️ AWS S3 Layout

```
pcbdataset1/
├── User_Transform_Data/     # Augmented PCB images per session
│   ├── original/
│   ├── rotate/
│   ├── crop/
│   ├── color_space/
│   └── cutout/
└── User_data/               # Raw uploaded PCB images

waferdataset2/
├── User_data/plots/         # Generated wafer heatmaps
└── Feedback/
    ├── feedback_counts.json
    └── feedback_report_YYYYMMDD.md
```

---

## 📊 Datasets

| Dataset | Format | Volume | Notes |
|---|---|---|---|
| PCB Images | JPEG + YOLO `.txt` labels | ~1000s images | 3-fold cross-validation |
| Wafer Maps | LSWMD.pkl (pickle) | 811,457 records | WM-811K public dataset |

**Wafer data structure:**

```python
# Each record in LSWMD.pkl
{
    'waferIndex':      int,        # Unique wafer ID
    'waferMap':        np.array,   # 2D defect map (27×25 typical)
    'failureType':     str,        # One of 9 defect classes
    'trianTestLabel':  bool        # True = train, False = test
}
```

---

## ⚠️ Security

- AWS credentials must be set via **environment variables**, not hardcoded in source
- Add `.env` to `.gitignore` before committing
- For production on AWS EC2, use **IAM roles** instead of access keys entirely

---

## 🚀 Production Deployment (AWS EC2)

```bash
# Install dependencies
sudo apt update && sudo apt install python3-pip -y
pip3 install flask torch torchvision ultralytics boto3 \
             pandas numpy matplotlib pillow scikit-learn

# Sync app from S3
aws s3 sync s3://your-bucket/app/ /home/ubuntu/app/

# Run with Gunicorn
cd /home/ubuntu/app/Codes
gunicorn -w 4 -b 0.0.0.0:5001 "app:app"
```

---

## 📄 License

MIT License — for educational and research purposes.

---

**Author:** Syed Faraaz Ahmed &nbsp;·&nbsp;
**GitHub:** [faraazzz](https://github.com/faraazzz) &nbsp;·&nbsp;
**Contact:** [syedfaraaz.ahmd@gmail.com](mailto:syedfaraaz.ahmd@gmail.com)
