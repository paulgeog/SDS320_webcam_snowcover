# SAM2 code
The code in this markdown was created by CLaude (Anthropic).  

This markdown file contains the code of the file which created the snow mask in the SAM2 repository (https://github.com/facebookresearch/sam2.git).  
The content of the block below must be copied into a new file in the SAM2 repository, the files like the snow-mask need to be uploaded into the data folder of that repository first. Possible relative paths need to be corrected:

```python
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"   # must be set before importing torch

import json
import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# --- Model ---
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
checkpoint = "./checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint, device=device))

# --- Inputs ---
image_path = "data/7050-890711_20260225_1110UTC.jpg"
image = np.array(Image.open(image_path).convert("RGB"))
sky = np.array(Image.open("data/Tschuggen_sky_mask_clean.png")) > 127
assert sky.shape == image.shape[:2], "Sky mask and image sizes differ"

with open("data/points_20260225_1110.json") as f:
    points = json.load(f)
assert points["image"] == os.path.basename(image_path), "Points belong to a different image"

pos, neg = points["pos"], points["neg"]
point_coords = np.array(pos + neg)
point_labels = np.array([1] * len(pos) + [0] * len(neg))

# --- Prompt SAM2 ---
with torch.inference_mode():
    predictor.set_image(image)
    masks, scores, logits = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=False,
    )

snow_mask = masks[0].astype(bool) & ~sky
print("score:", scores[0], "| snow fraction of non-sky:", snow_mask.sum() / (~sky).sum())

# --- Save mask and overlay ---
Image.fromarray(snow_mask.astype(np.uint8) * 255).save("data/snow_mask_20260225_1110.png")

overlay = image.astype(float)
overlay[snow_mask] = 0.5 * overlay[snow_mask] + 0.5 * np.array([0, 120, 255])
Image.fromarray(overlay.astype(np.uint8)).save("data/overlay_20260225_1110.png")
```