#This code was created with the assistance of OpenAI’s ChatGPT.

import os
import cv2
import numpy as np
import rasterio
import shapely.geometry
import fiona
import rasterio.features
import sys

# Add local SAM module to path
sys.path.append(r"path/to/segment-anything")

import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# === File paths ===
model_path = "path/to/sam_vit_h_4b8939.pth"
image_path = "path/to/your_image.tif"
shapefile_path = "path/to/output/segmented_masks_zero_shot.shp"

# === Load and prepare image ===
with rasterio.open(image_path) as src:
    img_stack = np.stack([src.read(4), src.read(3), src.read(2)], axis=-1)  # RGB
    transform = src.transform
    crs = src.crs

def stretch_contrast_percentile(image, low=1, high=99):
    stretched = np.zeros_like(image, dtype=np.uint8)
    for i in range(3):
        band = image[..., i].astype(np.float32)
        p_low = np.percentile(band, low)
        p_high = np.percentile(band, high)
        if p_high - p_low < 1:
            stretched[..., i] = np.clip(band, 0, 255).astype(np.uint8)
        else:
            norm = (band - p_low) / (p_high - p_low)
            norm = np.clip(norm, 0, 1)
            stretched[..., i] = (norm * 255).astype(np.uint8)
    return stretched

def adjust_gamma(image, gamma=1.1):
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

# === Apply contrast and gamma correction ===
image_rgb = stretch_contrast_percentile(img_stack)
image_rgb = adjust_gamma(image_rgb, gamma=1.1)

# === Load SAM model ===
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
print("📦 Loading SAM model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
sam = sam_model_registry["vit_h"](checkpoint=model_path).to(device)

# === Parameters for automatic segmentation ===
mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=32,
    pred_iou_thresh=0.925,
    stability_score_thresh=0.95,
    stability_score_offset=1.0,
    min_mask_region_area=800,
    box_nms_thresh=0.7,
    crop_n_layers=1,
    crop_overlap_ratio=0.5,
    crop_nms_thresh=0.6,
    output_mode="binary_mask"
)

# === Generate masks ===
print("🔍 Starting automatic segmentation...")
masks = mask_generator.generate(image_rgb)
print(f"✅ {len(masks)} masks generated.")

# === Convert mask to polygon ===
def mask_to_polygons(mask, transform):
    shapes = rasterio.features.shapes(mask.astype(np.uint8), transform=transform)
    return [shapely.geometry.shape(s) for s, v in shapes if v == 1]

# === Save shapefile ===
schema = {'geometry': 'Polygon', 'properties': {'id': 'int'}}

with fiona.open(shapefile_path, 'w', driver='ESRI Shapefile', crs=crs, schema=schema) as shp:
    for i, m in enumerate(masks):
        polygons = mask_to_polygons(m["segmentation"], transform)
        for poly in polygons:
            shp.write({
                'geometry': shapely.geometry.mapping(poly),
                'properties': {'id': i}
            })

print(f"📦 Shapefile saved at: {shapefile_path}")
