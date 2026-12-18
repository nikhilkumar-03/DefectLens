
import cv2
import xml.etree.ElementTree as ET
from pathlib import Path


def read_image(image_path):
    """Read an image and convert it to grayscale."""
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


def extract_defect_regions(image_path, annotation_path, size=(128, 128)):
    """
    Extract all annotated defect regions from an image
    using Pascal VOC bounding-box coordinates.
    """
    image = read_image(image_path)

    root = ET.parse(annotation_path).getroot()
    defect_regions = []

    for obj in root.findall("object"):
        label = obj.findtext("name")
        box = obj.find("bndbox")

        xmin = int(box.findtext("xmin"))
        ymin = int(box.findtext("ymin"))
        xmax = int(box.findtext("xmax"))
        ymax = int(box.findtext("ymax"))

        # Keep coordinates within image boundaries
        height, width = image.shape
        xmin = max(0, min(xmin, width))
        xmax = max(0, min(xmax, width))
        ymin = max(0, min(ymin, height))
        ymax = max(0, min(ymax, height))

        if xmin >= xmax or ymin >= ymax:
            continue

        # Crop the annotated defect region
        crop = image[ymin:ymax, xmin:xmax]

        # Resize to a standard size
        resized = cv2.resize(crop, size)

        defect_regions.append({
            "label": label,
            "region": resized
        })

    return defect_regions
