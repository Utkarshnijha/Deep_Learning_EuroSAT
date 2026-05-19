# Deep_Learning_EuroSat

**STEP 1 — Dataset Download**
- [Download dataset here](https://zenodo.org/records/7711810#.ZAm3k-zMKEA)
- Organize images by class
- Verify image integrity

Expected Output:

Clean dataset directory
Number of images per class

**STEP 2 — Dataset Analysis**
Understand:

- class distribution
- image dimensions
- dataset balance
- sample visualization

**STEP 3 — Data Preprocessing**

Resize Images

Recommended: 128x128

Normalize Pixel Values
**Train / Validation / Test Split**

Recommended:

70% train
15% validation
15% test

**STEP 4 — Data Augmentation**

Required Augmentations
- Random rotation
- Horizontal flip
- Random crop

**STEP 5 — Task Definition**

Task 1 — Multi-Class Classification

Predict one of the 10 land use categories.

Examples:

Forest,
Highway,
River,
Residential

Task 2 — Binary Classification

Convert labels into:

Natural vs Human-made

OR

Vegetation vs Non-vegetation

This fulfills the “two tasks on same dataset” requirement.

**STEP 6 — Model 1 (From Scratch CNN)**

Objective

Implement CNN fully from scratch.

Recommended Architecture
- Conv2D
- ReLU
- MaxPooling
 --------------
- Conv2D
- ReLU
- MaxPooling
---------------
- Flatten
- Dense
- Dropout
- Output Layer


Important Design Decisions

The report MUST justify:

Why CNN for image classification?

Why ReLU activation?

Why MaxPooling?

Why Adam optimizer?

Why CrossEntropyLoss?


**STEP 7 — Train Model 1**
Track Metrics

Training accuracy

Validation accuracy

Loss

F1-score

Save Results

Accuracy curves

Loss curves

Best model weights

**STEP 8 — Model 2 (Transfer Learning)**

Recommended Models

- ResNet18
- EfficientNet-B0

Objective

Compare pretrained learning vs custom CNN.

**Transfer Learning Workflow**

Steps
1. Load pretrained model
2. Freeze base layers
3. Replace final classification layer
4. Train classifier head
5. Fine-tune selected layers
6. Important Comparison Points

Compare:

Accuracy,
Training time,
Overfitting,
Generalization,
Computational efficiency

This comparison section is critical.

**STEP 9 — Experiments & Hyperparameter Tuning**

Required Experiments
- Learning Rate
- Batch Size
- Dropout

Important

Do NOT only show final accuracy.

Explain:

- What improved performance
- What caused overfitting
- What reduced loss faster

This demonstrates independent experimentation.

**STEP 10 — Evaluation**

Required Metrics
Accuracy,
Precision,
Recall,
F1-score,
Required Visualizations,
Confusion matrix,
Accuracy graph,
Loss graph,
Prediction examples

**STEP 11 — Final Comparison**

This section should clearly answer:





**STEP 12 — Report Writing**

Recommended Report Structure
1. Introduction

Problem statement

Importance of satellite image classification

2. Dataset Description

EuroSAT overview

Class examples

Dataset statistics

3. Methodology

Model 1

CNN architecture

Model 2

Transfer learning architecture

4. Experiments

Hyperparameters

Training setup

Hardware used

5. Results

Tables

Graphs

Metrics

6. Comparison


Critical analysis of both models.

7. Limitations

Mention:

limited compute

dataset similarity between classes

possible overfitting

8. Conclusion

Summarize findings.