# SDS320_webcam_snowcover
A project about detecting snow cover in webcam imagery.

## Contents

## 1. Setup
### 1.1. Handling webcam imagery
Due to a licensing agreement, webcam imagery from Roundshot cannot be uploaded to github. Therefore, this repository works with the webcam images stored locally. To make access to these images more easy, the following workflow is used:
1. Locate the parent folder on your local storage where the images are stored. Copy the path to that folder.
2. Paste this path to the `.env` file. A template for how this should look like is found in `.env.example`.
3. There is a file called `config.py` which creates variables containing the path from `.env`. Additionally this file also defines two functions:
    a)  `webcam_path`: you can refer to any webcam image using this function if you pass the image name (it already contains all the information needed to get the path). Example usage: `img = Image.open(webcam_path("7050-890711_20260225_1110UTC.jpg"))`  

    b)  `output_path`: creates a path to the `data/outputs` folder within this repository. Example usage: `mask.save(output_path("7050-890711_20260225_1110UTC_mask.png"))`

## 2. Image Classifier
The first part of this project concerned itself with a simple image classification: fog, clouds, sunny or night. This labelling could then be used later as a means to decide what to do with each image or how to treat it (e.g. amend model parameters based on the weather or leave an image out of evaluation entirely due to fog).  

If this script is used to retrain the model, plese not that you should delete `cache/` and `manifest_split.csv` whenever you change `STEP_MIN`, the image size, `CLASSES`, or the split.

`weather_classifier.ipynb`contains the entire script with which the image recognition classifier was trained. The data used to train it was stored locally and accessed through the config.py pipeline described above.  

The trained model checkpoints are stored in `data/outputs/weather_classifier/models`