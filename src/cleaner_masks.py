import numpy as np
from PIL import Image

file_path = '/Volumes/T7 Paul/Downloads/Tschuggen/7050-890711_20260225_1110UTC_far_mountains_cropped_sky_raw.jpg'
output_path = '/Volumes/T7 Paul/Downloads/Tschuggen/7050-890711_20260225_1110UTC_far_mountains_cropped_sky_clean.png'

output = np.array(Image.open(file_path).convert("L")) > 127
Image.fromarray(output.astype(np.uint8) * 255, mode="L").save(output_path)
print("done")