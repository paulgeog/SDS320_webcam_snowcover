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
### 1.2 Environment
With this notebook's proprietary environment, all deendencies are taken care of:
1. **Create and activate the environment**:

   ```bash
   conda env create -f environment.yml
   conda activate <env-name>
   ```

   If you already have the environment, update it instead:

   ```bash
   conda env update -f environment.yml --prune
   ```
2. **activate the environment**:
   ```bash
   git activate <env-name>
   ```
### 1.2 Nbstripout
This repository only stores notebooks **without outputs**. Outputs are removed automatically at commit time by [nbstripout](https://github.com/kynan/nbstripout); your local notebooks keep their outputs. The rule itself is defined in `.gitattributes`, but each clone has to activate it once.

#### Setup (once per clone)

1. **Create and activate the environment** (this installs nbstripout):

   ```bash
   conda env create -f environment.yml
   conda activate <env-name>
   ```

   If you already have the environment, update it instead:

   ```bash
   conda env update -f environment.yml --prune
   ```

2. **Activate the filter** from the root of the repository:

   ```bash
   nbstripout --install
   ```

   This registers the filter in your local `.git/config`. That file is not pushed, so this step is required in every clone.

3. **Check that the filter is active:**

   ```bash
   nbstripout --status
   ```

   The output should say that nbstripout is installed in the repository.

### Working with notebooks

- Run and save notebooks as usual. `git diff` and your commits will not include outputs or execution counts.
- If you committed notebooks *before* activating the filter, re-stage them so the outputs are removed:

  ```bash
  git add --renormalize .
  git commit -m "Remove notebook outputs"
  ```

## 2. Image Classifier
The first part of this project concerned itself with a simple image classification: fog, clouds, sunny or night. This labelling could then be used later as a means to decide what to do with each image or how to treat it (e.g. amend model parameters based on the weather or leave an image out of evaluation entirely due to fog).  

If this script is used to retrain the model, plese not that you should delete `cache/` and `manifest_split.csv` whenever you change `STEP_MIN`, the image size, `CLASSES`, or the split.

`weather_classifier.ipynb`contains the entire script with which the image recognition classifier was trained. The data used to train it was stored locally and accessed through the config.py pipeline described above.  

The trained model checkpoints are stored in `data/outputs/weather_classifier/models`

## 3. Workflow
1. Weather classifier: A weather classifier was trained on manually labelled webcam images to differentiate between clouds, sunny, fog and night (`weather_classifier.ipynb`).
2. Labelling exploration: using PCA and threshold methods, some webcam images were used to tinker around with the algorithms (`labelling.ipynb`)
3. Label creation: Labels were semi-automatically created (`label_creation2.ipynb`).
4. Manual label correction: Labels were manually corrected, if during label creation, a misclassification has been detected (`label_editing.ipynb`).