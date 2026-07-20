# QGIS Plugin Entry Point

def classFactory(iface):
    """
    QGIS looks for this function to load the plugin class.
    """
    from .plugin import HazardDetectorPlugin
    return HazardDetectorPlugin(iface)
