import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import geoai

root = "/Volumes/T7 Paul/Webcam_training/dataset_v1"
geoai.train_segmentation_model(
    images_dir=f"{root}/tiles/train/images",
    labels_dir=f"{root}/tiles/train/labels",
    output_dir=f"{root}/models/crash_test",
    num_channels=3, num_classes=4, ignore_index=0,
    batch_size=4, num_epochs=1, val_split=0.15,
)