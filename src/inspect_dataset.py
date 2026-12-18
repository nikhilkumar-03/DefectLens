
import os
import xml.etree.ElementTree as ET

BASE_DIR = "dataset/NEU-DET"

for split in ["train", "validation"]:
    annotation_dir = os.path.join(BASE_DIR, split, "annotations")
    image_dir = os.path.join(BASE_DIR, split, "images")

    total = 0
    missing = 0
    invalid_boxes = 0
    total_boxes = 0

    for filename in os.listdir(annotation_dir):
        if not filename.endswith(".xml"):
            continue

        root = ET.parse(os.path.join(annotation_dir, filename)).getroot()
        image_name = root.findtext("filename")

        if not os.path.splitext(image_name)[1]:
            image_name += ".jpg"

        image_path = None

        for class_name in os.listdir(image_dir):
            candidate = os.path.join(image_dir, class_name, image_name)
            if os.path.exists(candidate):
                image_path = candidate
                break

        if image_path is None:
            missing += 1
            continue

        total += 1

        for obj in root.findall("object"):
            total_boxes += 1
            box = obj.find("bndbox")

            xmin = int(box.findtext("xmin"))
            ymin = int(box.findtext("ymin"))
            xmax = int(box.findtext("xmax"))
            ymax = int(box.findtext("ymax"))

            if xmin >= xmax or ymin >= ymax:
                invalid_boxes += 1

    print(f"\n{split.upper()}")
    print("Matched image-annotation pairs:", total)
    print("Missing images:", missing)
    print("Total defect bounding boxes:", total_boxes)
    print("Invalid bounding boxes:", invalid_boxes)
