# TerraScan
Deep-learning-based land-cover segmentation of satellite and aerial images, with a FastAPI backend, visual predictions, and Docker deployment.


# TerraScan: Satellite Image Land-Cover Segmentation

**Turning satellite imagery into understandable land-cover maps.**

TerraScan is a machine-learning project aimed at automatically identifying and visualizing land-cover categories in satellite and aerial images. The goal is to reduce the need for manually inspecting and labeling large images by building a system that can identify different types of terrain at the pixel level.

The project is currently in its **initial development and experimentation phase**. We are establishing the data pipeline, evaluating suitable segmentation approaches, and designing a system that can eventually provide predictions through an application interface.

## 1. Problem Statement

Satellite and aerial imagery contains valuable information about the Earth's surface, including vegetation, water bodies, roads, buildings, and other land-cover types.

Extracting this information manually is time-consuming, particularly when working with large geographical areas. TerraScan aims to automate this process using semantic segmentation, a computer vision technique that assigns a category to each pixel in an image.

The intended outcome is a land-cover map that makes the spatial distribution of different categories easier to interpret.

## 2. Project Objectives

TerraScan aims to:

- Explore suitable satellite or aerial image datasets and their corresponding annotations.
- Develop an image preprocessing pipeline suitable for semantic segmentation.
- Experiment with appropriate deep learning models for pixel-level land-cover classification.
- Evaluate predictions using metrics such as Intersection over Union (IoU) and mean Intersection over Union (mIoU), where applicable.
- Generate segmentation masks and visual overlays for interpreting model predictions.
- Visualize the distribution of predicted land-cover categories.
- Develop an API and user-facing interface for interacting with the model, subject to the final implementation requirements.

## 3. How the System Is Intended to Work

The planned workflow is:

1. **Input:** Provide a satellite or aerial image.
2. **Preprocessing:** Prepare the image in the format and dimensions required by the selected model.
3. **Segmentation:** Predict a land-cover category for each pixel.
4. **Postprocessing:** Convert model predictions into a segmentation mask.
5. **Visualization:** Overlay the predicted mask on the original image and display the predicted category distribution.
6. **Evaluation:** Compare predictions against reference annotations when labeled data is available.

The expected output is a color-coded segmentation map that helps users inspect which land-cover categories the model identifies.

> The workflow describes the intended system. Its individual components will be implemented and validated as development progresses.

## 4. Planned Land-Cover Categories

Potential categories include:

| Category | Description |
|---|---|
| Vegetation | Areas covered by vegetation |
| Water | Rivers, lakes, and other water bodies |
| Buildings | Built-up structures |
| Roads | Road surfaces and transport routes |
| Background / Other | Pixels belonging to other or undefined categories, depending on the dataset |

**Note:** These are illustrative categories, not a finalized class definition. The actual categories, class IDs, and label colors will be determined by the selected dataset and its annotation scheme.

## 5. Technical Approach

The implementation will be developed incrementally, with design choices informed by experiments and dataset requirements.

| Component | Planned approach |
|---|---|
| Programming language | Python |
| Image exploration and preprocessing | NumPy and suitable image-processing or geospatial libraries |
| Segmentation model | Evaluate architectures such as U-Net and other suitable segmentation models |
| Model evaluation | Pixel-level metrics, including per-class IoU and mIoU where appropriate |
| Visualization | Predicted masks, overlays, and category-distribution summaries |
| API | FastAPI, if retained in the final application design |
| Packaging | Docker, if required for deployment |

The final dataset, model architecture, class definitions, preprocessing strategy, and training configuration have not yet been finalized.

## 6. Repository Structure

```text
TerraScan/
├── app/                     # Application and API layer
│   └── routes/              # API endpoint definitions
├── artifacts/               # Generated model artifacts
├── configs/                 # Experiment and model configuration
├── data/
│   ├── raw/                 # Original dataset files
│   ├── processed/           # Prepared data
│   └── sample/              # Small examples for development
├── docs/                    # Technical documentation
├── notebooks/               # Dataset exploration and experiments
├── scripts/                 # Helper scripts
├── src/
│   └── terrascan/           # Reusable ML and image-processing code
├── tests/                   # Automated tests
├── training/                # Model training workflow
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

The structure separates model development, training, application logic, testing, and documentation. This makes it easier for multiple contributors to work on different parts of the project without mixing responsibilities.

Some directories and components are currently scaffolding; their implementations will be added as the corresponding work begins.

## 7. Development Roadmap

- [ ] **Dataset selection:** Identify a suitable dataset, annotation format, license, and land-cover class definitions.
- [ ] **Dataset exploration:** Inspect image dimensions, pixel values, labels, class distribution, and sample annotations.
- [ ] **Preprocessing pipeline:** Implement and test image loading, normalization, patch extraction if necessary, and mask preparation.
- [ ] **Baseline model:** Establish a simple, reproducible segmentation baseline.
- [ ] **Training and evaluation:** Train and validate the selected model using appropriate metrics.
- [ ] **Prediction and visualization:** Generate segmentation masks, overlays, and class-distribution summaries.
- [ ] **Application integration:** Connect working prediction functions to an API and interface if included in the final scope.
- [ ] **Testing and documentation:** Validate the complete workflow and document reproducible setup and usage instructions.
- [ ] **Deployment:** Package and deploy the application if required.

## 8. Data and Reproducibility

The dataset has not yet been finalized.

Before integrating a dataset, we will document its source, license, annotation format, class definitions, and preprocessing requirements. Original data should remain unchanged; generated or transformed data should be stored separately.

Large datasets and trained model weights will generally be kept outside Git unless their size, licensing, and repository requirements make committing them appropriate.

Experiments should record the relevant configuration, data split, model settings, and evaluation results so that results can be reproduced and compared fairly.

## 9. Evaluation Strategy

Once a labeled dataset and baseline model are available, evaluation may include:

- **Pixel accuracy:** The proportion of evaluated pixels classified correctly.
- **Intersection over Union (IoU):** Measures the overlap between predicted and reference regions for a category.
- **Mean IoU (mIoU):** The average IoU across the evaluated categories.
- **Qualitative inspection:** Visual comparison of input images, reference masks, and predictions.

Results will be reported only after running the corresponding experiments. Evaluation should use held-out data, and class-wise results should be included to reveal weaknesses that a single overall score might hide.

## 10. Current Status

TerraScan is at the project-setup and early experimentation stage.

**Current focus:**
- Establishing a clear repository structure.
- Preparing the development workflow.
- Identifying the dataset and annotation format.
- Planning the first end-to-end segmentation experiment.

No final model performance, training results, or deployment claims are being reported at this stage.

## 11. Contributing

Team members can contribute by working on clearly separated areas such as dataset exploration, preprocessing, model experiments, evaluation, visualization, and application development.

Before introducing major dependencies or changing shared data, document the reason for the change and communicate it with the team. Keep experiments reproducible, avoid committing large generated files unnecessarily, and update the documentation as implementation decisions are finalized.

## Project Goal

TerraScan aims to provide a reproducible and understandable workflow for converting satellite imagery into pixel-level land-cover predictions and visual summaries, progressing from dataset exploration to a validated segmentation pipeline and, eventually, an accessible application.

