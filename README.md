# DefectLens 🔍

**Steel Surface Defect Classification using Computer Vision and Machine Learning**

DefectLens is an ML-based application that classifies steel surface defects using handcrafted image features and traditional machine learning algorithms.

### Features
- Image preprocessing using OpenCV.
- HOG and LBP feature extraction.
- SVM and Random Forest model comparison.
- Hyperparameter tuning using GridSearchCV.
- Interactive Streamlit application for defect classification.
- Model evaluation dashboard.

### Tech Stack
Python · OpenCV · Scikit-learn · NumPy · Pandas · Streamlit · Plotly

### Dataset
NEU-DET Steel Surface Defect Dataset

Six defect classes:
- Crazing
- Inclusion
- Patches
- Pitted Surface
- Rolled-in Scale
- Scratches

### Results

**Best Model:** LBP + Tuned SVM

| Metric | Score |
|---|---:|
| Accuracy | 89.34% |
| Macro Precision | 89.41% |
| Macro Recall | 89.33% |
| Macro F1-score | 89.29% |

### Run Locally

```bash
git clone https://github.com/nikhilkumar-03/DefectLens.git
cd DefectLens
pip install -r requirements.txt
streamlit run app.py
```

Add the NEU-DET dataset separately before training or running the application.

### Author
**Nikhil Kumar** · [GitHub](https://github.com/nikhilkumar-03)
