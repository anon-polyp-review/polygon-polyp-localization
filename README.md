\# Polygon-Based Polyp Localization: A Parameter-Efficient Intermediate Representation



This repository contains the code accompanying an anonymous submission to ICVGIP 2026.



\## Overview



This repository implements a post-hoc polygon-based localization framework for colorectal polyp detection in colonoscopy images. Polygons are derived from a lightweight YOLOv8n-seg segmentation backbone via contour extraction and Ramer-Douglas-Peucker (RDP) simplification, without requiring polygon-specific annotations or a dedicated polygon-prediction architecture.



The repository also includes a multi-instance-aware Polygon-IoU evaluation metric, which unions all substantial predicted contours rather than retaining only the single largest one.



\## Repository Structure



scripts/               Kvasir-SEG pipeline (5-fold cross-validation, ablations, figures)

scripts\_cvc/            CVC-ClinicDB pipeline (mirrors scripts/, dataset-specific paths)

scripts\_fixedsplit/     Literature-matched fixed train/test split evaluation (multi-seed)



\### scripts/ and scripts\_cvc/



01\_prepare\_labels.py - Convert dataset masks into bounding-box and segmentation training labels

02\_make\_kfold\_splits.py - Generate stratified 5-fold cross-validation splits

03\_train\_bbox.py - Train the bounding-box detection model

03\_train\_seg.py - Train the segmentation model

04\_evaluate.py - Evaluate BBox, Segmentation Mask, and Polygon representations across folds

05\_vertex\_tradeoff.py - Evaluate the effect of the RDP simplification factor on vertex count and accuracy

06\_morphology\_stratify.py - Stratify results by polyp morphology (solidity-based simple/moderate/complex classes)

07\_backbone\_ablation.py - Evaluate segmentation backbone size (Nano/Small/Medium) ablation

08\_significance\_extra.py - Additional statistical significance testing

09\_vertex\_tradeoff\_allfolds.py - Vertex-accuracy trade-off aggregated across all folds

10\_inference\_speed.py - Measure inference throughput (FPS) of the full pipeline

11\_qualitative\_figure.py - Generate qualitative comparison figures (GT / BBox / Polygon overlays)

12\_failure\_case\_analysis.py - Identify and analyze failure cases

13\_diagnose\_worst\_cases.py - Diagnose the lowest-performing predictions

14\_generate\_paper\_figures.py - Generate all summary figures used in the paper

utils\_metrics.py - Shared metric implementations: IoU, Dice, HD95, polygon extraction, polygon rasterization, solidity classification



\### scripts\_fixedsplit/



01\_make\_fixed\_split.py - Build a fixed-size train/test split matching the commonly reported literature protocol

02\_train\_fixed.py - Train bounding-box and segmentation models on the fixed split

03\_evaluate\_fixed.py - Evaluate the fixed-split models

04\_aggregate\_seeds.py - Aggregate results across multiple random seeds

utils\_metrics.py - Shared metric implementations (identical to the modules above)



\## Datasets



This code is designed for use with:

\- Kvasir-SEG: 1,000 colonoscopy images with expert-annotated polyp masks

\- CVC-ClinicDB: 612 images extracted from 25 colonoscopy sequences



Both datasets are publicly available from their original sources. Dataset files are not included in this repository; scripts expect a local directory structure (images, masks, and generated labels) which can be built from the raw datasets using 01\_prepare\_labels.py.



\## Requirements



\- Python 3.9+

\- ultralytics (YOLOv8)

\- opencv-python

\- numpy

\- pandas

\- matplotlib

\- scipy



\## Notes



\- All file paths in these scripts are relative and dataset-directory-driven; update the root data directory variables at the top of each script to match your local environment.

\- This repository is provided for reviewer reference alongside the corresponding paper submission and will be de-anonymized upon acceptance.

