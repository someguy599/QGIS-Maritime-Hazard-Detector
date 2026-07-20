# Maritime Hazard Detection & Risk Assessment System for QGIS

An end-to-end computer vision and geospatial risk analysis system that ingests high-resolution raster maritime charts (`.tif`), detects navigational hazards using a fine-tuned **YOLO11 Small** model, and outputs georeferenced vector layers with compounded risk overlays directly inside **QGIS**.

---

## 🌟 Key Capabilities

* **High-Accuracy Object Detection:** Detects six specialized maritime hazard categories with a peak **$91.5\%$ mAP50** score:
  * `rock_covers_uncovers`, `wreck`, `obstruction`, `mast`, `underwater_rock`, and `wreck_awash`.
* **Universal ONNX Model Deployment:** Operates via a self-contained `.onnx` model format, running at high speed without requiring PyTorch or GPU hardware inside QGIS.
* **QGIS Desktop Plugin Integration:**
  * Multi-raster selection support (with a "Select All" checkbox toggle).
  * Automatic Layer Tree placement: Inserts each generated hazard vector layer **directly above its corresponding raster map node** so overlapping charts layer naturally.
  * Native QGIS vector styling with both **Point Marker** and **Polygon Bounding Box** modes.
* **Quantitative Risk Scoring Engine:**
  * Computes risk threat scores based on **Base Hazard Severity** and **Spatial Cluster Density** (within a 300-pixel radius).
  * Renders dynamic, see-through safety orange circles with `Multiply` layer blending to visually compound density hotspots into darker hues while keeping depth soundings $100\%$ legible.

---

## 📁 Repository Structure

```text
QGIS_Final/
├── hazard_detector_plugin/    # Complete self-contained QGIS plugin
│   ├── metadata.txt           # QGIS plugin manifest & version configuration
│   ├── __init__.py            # QGIS plugin entry point
│   ├── plugin.py              # PyQt GUI, layer tree positioning, & PyQGIS database logic
│   ├── detector.py            # OpenCV DNN inference engine & risk scoring math
│   ├── best.onnx              # Exported ONNX model weights (9.4M parameters)
│   └── icon.png               # QGIS toolbar icon
├── src/                       # Standalone machine learning & inference scripts
│   ├── train.py               # YOLO11s model training script
│   ├── export_onnx.py         # PyTorch (.pt) to ONNX (.onnx) exporter
│   ├── inference.py           # Sliced sliding-window full-map inference script
│   ├── draw_circles_heatmap.py# Risk calculation & offline visualization renderer
│   ├── inspect_tiff.py        # TIFF metadata and dimension inspector
│   ├── draw_errors.py         # Model evaluation & error visualization tool
│   └── draw_ground_truth.py   # Ground-truth annotation renderer
├── models/                    # Model weight artifacts
│   ├── best.onnx              # Universal ONNX weights for deployment
│   └── yolo11s.pt             # Pretrained PyTorch base weights
├── requirements.txt           # Python dependencies
└── .gitignore                 # Protection rules ignoring raw maps, datasets, & caches
```

---

## 📊 Hazard Classification & Risk Scoring

Threat scores are calculated using the following formula:

$$\text{Total Risk Score} = \text{Base Severity} + \text{min}(50, \text{Neighbors} \times 10)$$

Where **Neighbors** are any other hazard centroids located within a **300-pixel radius**.

| Hazard Class | Base Severity | Circle Alpha Opacity | Navigational Risk Description |
| :--- | :---: | :---: | :--- |
| **`underwater_rock`** | **50** | $60$ ($23.5\%$) | Submerged, invisible rock dangerous to surface navigation. |
| **`wreck_awash`** | **50** | $60$ ($23.5\%$) | Wreck exposed or flush with water level at sea surface. |
| **`rock_covers_uncovers`** | **40** | $48$ ($18.8\%$) | Intertidal rock exposed at low tide, submerged at high tide. |
| **`mast`** | **35** | $42$ ($16.5\%$) | Daymark / mast projecting above water level; hull depth unknown. |
| **`wreck`** | **20** | $24$ ($9.4\%$) | Submerged deep vessel wreck. |
| **`obstruction`** | **20** | $24$ ($9.4\%$) | Miscellaneous submerged foul area or obstruction. |

---

## 🛠️ QGIS Plugin Installation

### 1. Copy Plugin Directory
Copy the **`hazard_detector_plugin`** directory into your active QGIS Python plugins directory:

* **macOS:** `~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/`
* **Windows:** `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\`

### 2. Install Required Python Packages inside QGIS
The plugin requires `numpy` and `opencv-python` inside QGIS's Python environment:

* **Windows:** Open **OSGeo4W Shell** (from Start Menu) and run:
  ```cmd
  python -m pip install --user numpy opencv-python
  ```
* **macOS:** Open Terminal and run:
  ```bash
  pip3 install numpy opencv-python
  ```

### 3. Activate Plugin in QGIS
1. Launch QGIS.
2. Navigate to **Plugins ➔ Manage and Install Plugins... ➔ Installed**.
3. Check the box next to **Maritime Hazard Detector**.
4. The plugin button will appear on your toolbar and in the **Raster** menu.

---

## 🚀 Usage Guide

1. Load your GeoTIFF charts (`.tif`) into QGIS.
2. Click the **Maritime Hazard Detector** toolbar icon.
3. Select one or more active raster charts (or toggle **Select All Active Raster Maps**).
4. Choose the output geometry: **Point (Marker)** or **Polygon (Bounding Box)**.
5. Set the confidence threshold (default: `0.25`) and ensure **Draw Risk Overlay** is checked.
6. Click **Run Detection**. The plugin will generate dedicated vector layers for each map, position them directly above their matching raster charts in the Layer Tree, and style the compounded orange risk circles.

---

## 📄 License & Confidentiality Notice
This repository contains standalone code, inference scripts, model weights, and plugin implementations. Raw proprietary maritime chart `.tif` files and annotation datasets are excluded per confidentiality requirements.
