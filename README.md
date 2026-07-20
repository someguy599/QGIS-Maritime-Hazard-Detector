# Maritime Hazard Detection & Geospatial Risk Assessment System for QGIS

An end-to-end computer vision and geospatial risk analysis system that ingests high-resolution raster maritime charts (`.tif`), detects navigational hazards using a fine-tuned **YOLO11 Small** model, and outputs georeferenced vector layers with compounded risk overlays directly inside **QGIS**.

---

## Executive Summary & Problem Statement

Navigating shallow coastal waters requires fast, accurate identification of subtle, visually dense chart symbols (such as intertidal rocks, submerged wrecks, and obstructions). Manual inspection of high-resolution nautical charts is time-consuming and prone to human oversight.

This project delivers an automated machine learning and geospatial solution:
1. **Automated Detection:** A YOLO11 Small model fine-tuned on maritime cartographic symbols to detect and classify 6 hazard types.
2. **Spatial Risk Engine:** A quantitative algorithm that evaluates hazard severity and spatial cluster density (within a 300-pixel radius).
3. **QGIS Desktop Integration:** A native QGIS plugin that ingests multi-raster charts, creates dedicated map group folders, and renders see-through safety orange risk overlays using GPU `Multiply` layer blending.

---

## Machine Learning Model & Performance

The detection core utilizes **YOLO11 Small** (9.4 million parameters) exported to the universal **ONNX (`best.onnx`)** format. Running via ONNX Runtime / OpenCV DNN inside QGIS allows high-speed execution without requiring PyTorch or GPU hardware on user machines.

### Validation Benchmark Metrics (100 Epochs)

| Metric | Score | Description |
| :--- | :---: | :--- |
| **mAP50** | **91.5%** | Peak Mean Average Precision at $50\%$ IoU threshold |
| **Precision** | **90.9%** | Accuracy of hazard predictions (low false positive rate) |
| **Recall** | **87.1%** | Percentage of total actual chart hazards successfully detected |
| **mAP50-95** | **45.7%** | Precision averaged across IoU thresholds from $50\%$ to $95\%$ |

---

## Quantitative Risk Scoring Engine

Threat scores are calculated for every detected hazard using the formula:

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

## QGIS Plugin Architecture & Features

* **Multi-Raster Layer Selection:** Batch selection of active maps with a master "Select All Active Raster Maps" checkbox toggle.
* **Automatic Map Group Folders (`📁 Map <Name>`):** Automatically groups each raster chart and its hazard overlay together in the QGIS Layer Tree. Reordering or toggling map groups moves the raster and vector layers together seamlessly.
* **Dual Symbology Modes:** Supports **Point (Marker)** mode (category dot + risk halo) and **Polygon (Bounding Box)** mode (hollow outline + centroid risk halo).
* **Compounded Risk Heatmaps:** Uses data-defined opacity ($\text{Opacity} = \text{base\_sev} \times 1.2$) and `Multiply` layer blending. Overlapping risk circles compound into darker orange hues in dense reef clusters while keeping chart depth soundings $100\%$ legible.

---

## Repository Structure

```text
QGIS_Final/
├── hazard_detector_plugin/    # Self-contained QGIS plugin package
│   ├── metadata.txt           # QGIS manifest & version configuration
│   ├── __init__.py            # Plugin entry point
│   ├── plugin.py              # PyQt GUI, layer tree positioning, & PyQGIS database logic
│   ├── detector.py            # OpenCV DNN inference engine & risk scoring math
│   ├── best.onnx              # Exported ONNX model weights (9.4M parameters)
│   └── icon.png               # QGIS toolbar icon
├── src/                       # Standalone machine learning & evaluation scripts
│   ├── train.py               # YOLO11s training execution script
│   ├── export_onnx.py         # PyTorch (.pt) to ONNX (.onnx) converter
│   ├── inference.py           # Sliced sliding-window full-map inference script
│   ├── draw_circles_heatmap.py# Risk calculation & offline visualization renderer
│   ├── inspect_tiff.py        # TIFF metadata & dimension inspector
│   ├── draw_errors.py         # Model evaluation & error visualization tool
│   └── draw_ground_truth.py   # Ground-truth annotation renderer
├── models/                    # Trained model weights
│   ├── best.onnx              # Universal ONNX weights for deployment
│   └── yolo11s.pt             # Pretrained PyTorch base weights
├── requirements.txt           # Python dependencies
└── .gitignore                 # Protection rules ignoring raw maps, datasets, & caches
```

---

## How to Use the Plugin

1. **Load Charts into QGIS:** Drag and drop your GeoTIFF charts (`.tif`) into QGIS.
2. **Open the Tool:** Click the **Maritime Hazard Detector** icon on the QGIS toolbar (or navigate to **Raster ➔ Maritime Hazard Detector**).
3. **Select Map Layers:** 
   * Check the boxes next to the raster maps you want to analyze.
   * Or check **"Select All Active Raster Maps"** to process all loaded maps at once.
4. **Configure Parameters:**
   * **Output Geometry:** Select **Point (Marker)** or **Polygon (Bounding Box)**.
   * **Confidence Threshold:** Adjust the detection confidence spinner (default: `0.25`).
   * **Risk Overlay:** Ensure **Draw Risk Overlay (Compounded Circles)** is checked.
5. **Run Detection & Inspect:**
   * Click **Run Detection**. The plugin creates dedicated Map Group Folders (`📁 Map <Name>`) for each chart, locking the hazard vector overlay directly above its matching raster map.
   * Use the QGIS **Identify (ℹ️)** tool to click any box or point and view its saved `base_sev` and `risk_score` values in the attribute panel.
6. **Export Vector Files:** Right-click a hazard layer to export it as a permanent GeoPackage (`.gpkg`) or Shapefile (`.shp`), and save the visual style as a QGIS Style File (`.qml`).

---

## License & Confidentiality Notice
This repository contains standalone code, inference scripts, model weights, and plugin implementations. Raw proprietary maritime chart `.tif` files and annotation datasets are excluded per confidentiality requirements.
