
from preprocessing import extract_defect_regions
from feature_extraction import extract_combined_features

image_path = "dataset/NEU-DET/train/images/patches/patches_104.jpg"
annotation_path = "dataset/NEU-DET/train/annotations/patches_104.xml"

regions = extract_defect_regions(image_path, annotation_path)

for i, item in enumerate(regions):
    features = extract_combined_features(item["region"])

    print(f"Region {i + 1}")
    print("Label:", item["label"])
    print("Feature vector shape:", features.shape)
