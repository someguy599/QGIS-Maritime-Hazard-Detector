import os

# Import PyQt modules through qgis.PyQt for seamless PyQt5 / PyQt6 cross-version compatibility
try:
    from qgis.PyQt.QtCore import QVariant, Qt
    from qgis.PyQt.QtGui import QIcon, QColor, QPainter
    from qgis.PyQt.QtWidgets import (
        QAction, QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
        QComboBox, QDoubleSpinBox, QPushButton, QMessageBox,
        QCheckBox, QListWidget, QListWidgetItem, QAbstractItemView
    )
except ImportError:
    from PyQt5.QtCore import QVariant, Qt
    from PyQt5.QtGui import QIcon, QColor, QPainter
    from PyQt5.QtWidgets import (
        QAction, QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
        QComboBox, QDoubleSpinBox, QPushButton, QMessageBox,
        QCheckBox, QListWidget, QListWidgetItem, QAbstractItemView
    )

from qgis.core import (
    QgsProject, QgsMapLayerType, QgsVectorLayer, QgsField, 
    QgsFeature, QgsGeometry, QgsPointXY, QgsRectangle,
    QgsCategorizedSymbolRenderer, QgsRendererCategory, QgsSymbol,
    QgsSimpleMarkerSymbolLayer, QgsMarkerSymbol, QgsSimpleFillSymbolLayer, QgsFillSymbol,
    QgsCentroidFillSymbolLayer
)

# Import our detection logic
from .detector import detect_hazards_in_raster

class HazardDetectorPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.dlg = None

    def initGui(self):
        """
        Creates the toolbar icon and menu entry when QGIS loads the plugin.
        """
        icon_path = os.path.join(os.path.dirname(__file__), 'icon.png')
        if not os.path.exists(icon_path):
            icon = QIcon()
        else:
            icon = QIcon(icon_path)

        self.action = QAction(
            icon, 
            "Maritime Hazard Detector", 
            self.iface.mainWindow()
        )
        self.action.triggered.connect(self.run)

        self.iface.addRasterToolBarIcon(self.action)
        self.iface.addPluginToRasterMenu("Maritime Hazard Detector", self.action)

    def unload(self):
        """
        Cleans up and removes GUI components when the plugin is disabled.
        """
        self.iface.removeRasterToolBarIcon(self.action)
        self.iface.removePluginToRasterMenu("Maritime Hazard Detector", self.action)

    def run(self):
        """
        Main execution function called when the toolbar action is clicked.
        """
        self.dlg = QDialog(self.iface.mainWindow())
        self.dlg.setWindowTitle("Maritime Hazard Detector")
        self.dlg.setMinimumWidth(420)
        
        layout = QVBoxLayout(self.dlg)

        # 1. Multi-Select Raster Layers Section
        layout.addWidget(QLabel("Select Input Raster Map Layer(s):"))
        
        # Master "Select All" Checkbox
        self.select_all_cb = QCheckBox("Select All Active Raster Maps")
        self.select_all_cb.setChecked(True)
        self.select_all_cb.stateChanged.connect(self.toggle_select_all)
        layout.addWidget(self.select_all_cb)
        
        # Scrollable list box with checkboxes
        self.raster_list = QListWidget()
        self.raster_list.setSelectionMode(QAbstractItemView.NoSelection)
        
        layers = QgsProject.instance().mapLayers().values()
        raster_layers = [l for l in layers if l.type() == QgsMapLayerType.RasterLayer]
        
        # Helper for PyQt5 vs PyQt6 item flags and checked states
        checked_state = getattr(Qt.CheckState, 'Checked', getattr(Qt, 'Checked', 2))
        item_checkable = getattr(Qt.ItemFlag, 'ItemIsUserCheckable', getattr(Qt, 'ItemIsUserCheckable', 16))
        item_enabled = getattr(Qt.ItemFlag, 'ItemIsEnabled', getattr(Qt, 'ItemIsEnabled', 1))

        for l in raster_layers:
            item = QListWidgetItem(l.name())
            item.setData(getattr(Qt.ItemDataRole, 'UserRole', getattr(Qt, 'UserRole', 32)), l)
            item.setFlags(item.flags() | item_checkable | item_enabled)
            item.setCheckState(checked_state)
            self.raster_list.addItem(item)
            
        if not raster_layers:
            no_item = QListWidgetItem("No active raster layers found!")
            self.raster_list.addItem(no_item)
            self.raster_list.setEnabled(False)
            self.select_all_cb.setEnabled(False)
            
        layout.addWidget(self.raster_list)

        # 2. Output Geometry Type Selector
        layout.addWidget(QLabel("Output Vector Geometry Type:"))
        self.geom_combo = QComboBox()
        self.geom_combo.addItems(["Point (Marker)", "Polygon (Bounding Box)"])
        layout.addWidget(self.geom_combo)

        # 3. Confidence Threshold Spinner
        layout.addWidget(QLabel("Confidence Threshold (0.01 - 1.00):"))
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.00)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        layout.addWidget(self.conf_spin)
        
        # 4. Risk Overlay Toggle Checkbox
        self.risk_checkbox = QCheckBox("Draw Risk Overlay (Compounded Circles)")
        self.risk_checkbox.setChecked(True)
        layout.addWidget(self.risk_checkbox)

        # Buttons layout
        btn_layout = QHBoxLayout()
        self.btn_run = QPushButton("Run Detection")
        self.btn_run.clicked.connect(self.execute_detection)
        
        if not raster_layers:
            self.btn_run.setEnabled(False)
            
        self.btn_close = QPushButton("Cancel")
        self.btn_close.clicked.connect(self.dlg.reject)
        
        btn_layout.addWidget(self.btn_run)
        btn_layout.addWidget(self.btn_close)
        layout.addLayout(btn_layout)

        self.dlg.exec_()

    def toggle_select_all(self, state):
        """
        Toggles check state of all items in the raster list widget.
        """
        checked_state = getattr(Qt.CheckState, 'Checked', getattr(Qt, 'Checked', 2))
        unchecked_state = getattr(Qt.CheckState, 'Unchecked', getattr(Qt, 'Unchecked', 0))
        target_state = checked_state if state else unchecked_state
        
        for i in range(self.raster_list.count()):
            item = self.raster_list.item(i)
            item.setCheckState(target_state)

    def execute_detection(self):
        """
        Executes ML detection on selected layers and places each vector layer inside a dedicated Map Group Folder.
        """
        user_role = getattr(Qt.ItemDataRole, 'UserRole', getattr(Qt, 'UserRole', 32))
        checked_state = getattr(Qt.CheckState, 'Checked', getattr(Qt, 'Checked', 2))

        selected_layers = []
        for i in range(self.raster_list.count()):
            item = self.raster_list.item(i)
            if item.checkState() == checked_state:
                l = item.data(user_role)
                if l:
                    selected_layers.append(l)

        if not selected_layers:
            QMessageBox.warning(self.dlg, "Warning", "Please select at least one active raster layer to run detection.")
            return

        self.btn_run.setEnabled(False)
        self.btn_run.setText("Processing...")
        self.dlg.repaint()

        model_path = os.path.join(os.path.dirname(__file__), 'best.onnx')
        if not os.path.exists(model_path):
            QMessageBox.critical(self.dlg, "Error", f"Model file 'best.onnx' not found in plugin directory. Expected at: {model_path}")
            self.btn_run.setEnabled(True)
            self.btn_run.setText("Run Detection")
            return

        conf_val = self.conf_spin.value()
        geom_type = "Point" if self.geom_combo.currentText() == "Point (Marker)" else "Polygon"
        draw_risk = self.risk_checkbox.isChecked()

        processed_count = 0
        total_hazards = 0

        try:
            root = QgsProject.instance().layerTreeRoot()

            for layer in selected_layers:
                image_path = layer.source()
                if not os.path.exists(image_path):
                    image_path = layer.dataProvider().dataSourceUri()

                extent = layer.extent()
                x_origin = extent.xMinimum()
                y_origin = extent.yMaximum()
                pixel_width = layer.rasterUnitsPerPixelX()
                pixel_height = layer.rasterUnitsPerPixelY()
                crs = layer.crs()

                print(f"Running detection on: {layer.name()} ({image_path})")
                detections = detect_hazards_in_raster(
                    image_path=image_path,
                    model_path=model_path,
                    x_origin=x_origin,
                    y_origin=y_origin,
                    pixel_width=pixel_width,
                    pixel_height=pixel_height,
                    conf_threshold=conf_val
                )

                if not detections:
                    print(f"No hazards detected on {layer.name()}.")
                    continue

                total_hazards += len(detections)
                processed_count += 1

                # Construct memory vector layer specifically for this raster map
                layer_name = f"{layer.name()} Hazards ({geom_type})"
                uri = f"{geom_type}?crs={crs.authid()}&index=yes"
                v_layer = QgsVectorLayer(uri, layer_name, "memory")
                provider = v_layer.dataProvider()

                provider.addAttributes([
                    QgsField("class_id", QVariant.Int),
                    QgsField("class_name", QVariant.String),
                    QgsField("confidence", QVariant.Double),
                    QgsField("base_sev", QVariant.Int),
                    QgsField("risk_score", QVariant.Int)
                ])
                v_layer.updateFields()

                features = []
                for det in detections:
                    feat = QgsFeature(v_layer.fields())
                    if geom_type == "Point":
                        feat.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(det['x_geo'], det['y_geo'])))
                    else:
                        x1_g, y1_g, x2_g, y2_g = det['geo_box']
                        rect = QgsRectangle(x1_g, y2_g, x2_g, y1_g)
                        feat.setGeometry(QgsGeometry.fromRect(rect))

                    feat.setAttribute("class_id", det['class_id'])
                    feat.setAttribute("class_name", det['class_name'])
                    feat.setAttribute("confidence", round(det['confidence'], 2))
                    feat.setAttribute("base_sev", det['base_sev'])
                    feat.setAttribute("risk_score", det['risk_score'])
                    features.append(feat)

                provider.addFeatures(features)
                v_layer.updateExtents()

                self.apply_symbology(v_layer, draw_risk)

                if draw_risk:
                    v_layer.setBlendMode(QPainter.CompositionMode_Multiply)

                # --- LAYER GROUP FOLDER MANAGEMENT ---
                group_name = f"Map {layer.name()}"
                group_node = root.findGroup(group_name)
                
                # Find current tree node of the raster map
                raster_node = root.findLayer(layer.id())

                if not group_node:
                    if raster_node:
                        # Insert group node exactly where the raster layer currently sits
                        parent = raster_node.parent()
                        idx = parent.children().index(raster_node)
                        group_node = parent.addGroup(group_name)
                        # Move raster node into group node
                        raster_clone = raster_node.clone()
                        group_node.addChildNode(raster_clone)
                        parent.removeChildNode(raster_node)
                    else:
                        group_node = root.addGroup(group_name)

                # Register vector layer with project without auto-dumping to root
                QgsProject.instance().addMapLayer(v_layer, False)
                # Insert vector layer at top slot (index 0) of the Map Group Folder
                group_node.insertLayer(0, v_layer)

            if processed_count == 0:
                QMessageBox.information(self.dlg, "Info", "No hazards detected on any of the selected maps with current threshold.")
            else:
                QMessageBox.information(
                    self.dlg, 
                    "Success", 
                    f"Detection completed across {processed_count} map(s)!\nCreated group folder(s) with {total_hazards} total hazards."
                )
            self.dlg.accept()

        except Exception as e:
            QMessageBox.critical(self.dlg, "Error", f"An error occurred during detection:\n{str(e)}")
            self.btn_run.setEnabled(True)
            self.btn_run.setText("Run Detection")

    def apply_symbology(self, v_layer, draw_risk=True):
        """
        Applies categorized hollow polygon styling or point styling to the vector layer.
        """
        colors = {
            "rock_covers_uncovers": QColor(239, 68, 68),
            "wreck": QColor(59, 130, 246),
            "obstruction": QColor(217, 70, 239),
            "mast": QColor(16, 185, 129),
            "underwater_rock": QColor(251, 191, 36),
            "wreck_awash": QColor(6, 182, 212)
        }
        
        base_severities = {
            "rock_covers_uncovers": 40,
            "wreck": 20,
            "obstruction": 20,
            "mast": 35,
            "underwater_rock": 50,
            "wreck_awash": 50
        }
        
        categories = []
        geom_type = v_layer.geometryType()
        
        no_pen_style = getattr(Qt.PenStyle, 'NoPen', getattr(Qt, 'NoPen', 0))

        for class_name, qcolor in colors.items():
            base_sev = base_severities.get(class_name, 20)
            alpha_val = int(base_sev * 1.2)
            
            if geom_type == 0: # Point Layer
                if draw_risk:
                    circle_layer = QgsSimpleMarkerSymbolLayer()
                    circle_layer.setShape(QgsSimpleMarkerSymbolLayer.Circle)
                    circle_layer.setSize(15.0)
                    circle_layer.setFillColor(QColor(255, 120, 0, alpha_val))
                    circle_layer.setStrokeColor(QColor(0, 0, 0, 0))
                    circle_layer.setStrokeStyle(no_pen_style)
                    
                    dot_layer = QgsSimpleMarkerSymbolLayer()
                    dot_layer.setShape(QgsSimpleMarkerSymbolLayer.Circle)
                    dot_layer.setSize(4.0)
                    dot_layer.setFillColor(qcolor)
                    dot_layer.setStrokeColor(QColor(255, 255, 255))
                    dot_layer.setStrokeWidth(0.5)
                    
                    symbol = QgsMarkerSymbol([circle_layer, dot_layer])
                else:
                    dot_layer = QgsSimpleMarkerSymbolLayer()
                    dot_layer.setShape(QgsSimpleMarkerSymbolLayer.Circle)
                    dot_layer.setSize(4.0)
                    dot_layer.setFillColor(qcolor)
                    dot_layer.setStrokeColor(QColor(255, 255, 255))
                    dot_layer.setStrokeWidth(0.5)
                    symbol = QgsMarkerSymbol([dot_layer])
            else: # Polygon Layer (Bounding Boxes)
                if draw_risk:
                    outline_layer = QgsSimpleFillSymbolLayer()
                    outline_layer.setFillColor(QColor(0, 0, 0, 0))
                    outline_layer.setStrokeColor(qcolor)
                    outline_layer.setStrokeWidth(0.8)
                    
                    circle_layer = QgsSimpleMarkerSymbolLayer()
                    circle_layer.setShape(QgsSimpleMarkerSymbolLayer.Circle)
                    circle_layer.setSize(15.0)
                    circle_layer.setFillColor(QColor(255, 120, 0, alpha_val))
                    circle_layer.setStrokeColor(QColor(0, 0, 0, 0))
                    circle_layer.setStrokeStyle(no_pen_style)
                    
                    circle_marker = QgsMarkerSymbol([circle_layer])
                    
                    centroid_layer = QgsCentroidFillSymbolLayer()
                    centroid_layer.setSubSymbol(circle_marker)
                    centroid_layer.setPointOnSurface(True)
                    
                    symbol = QgsFillSymbol([outline_layer, centroid_layer])
                else:
                    outline_layer = QgsSimpleFillSymbolLayer()
                    outline_layer.setFillColor(QColor(0, 0, 0, 0))
                    outline_layer.setStrokeColor(qcolor)
                    outline_layer.setStrokeWidth(0.8)
                    symbol = QgsFillSymbol([outline_layer])
                
            category = QgsRendererCategory(class_name, symbol, class_name)
            categories.append(category)
            
        renderer = QgsCategorizedSymbolRenderer("class_name", categories)
        v_layer.setRenderer(renderer)
        v_layer.triggerRepaint()
