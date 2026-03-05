# animal-image-classification-5-classes

Image classification project using machine learning on a 5-class animal subset. The pipeline uses PCA for dimensionality reduction and compares three classifiers: **Naive Bayes**, **Decision Tree**, and **MLP (Neural Network)**.

## Dataset

- **Source:** [Image Classification – 64 Classes (Animal)](https://www.kaggle.com/datasets/anthonytherrien/image-classification-64-classes-animal) on Kaggle  
- **Subset:** 5 animal classes — **Bear**, **Bee**, **Butterfly**, **Cheetah**, **Cow**

Place images in a folder structure:

```
data/
  bear/
  bee/
  butterfly/
  cheetah/
  cow/
```

## Requirements

- Python 3.x  
- OpenCV (`opencv-python`)  
- NumPy  
- scikit-learn  
- Matplotlib  
- Seaborn  

Install:

```bash
pip install opencv-python numpy scikit-learn matplotlib seaborn
```

## Usage

1. Set `DATA_DIR` in `Project2.py` to the path of your dataset folder (e.g. `data/` or `C:/path/to/your/data`).
2. Run:

```bash
python Project2.py
```

The script will:

- Load and resize images to 64×64 (grayscale)  
- Split data (80% train, 20% test)  
- Apply PCA (100 components) and plot explained variance  
- Train and evaluate Naive Bayes, Decision Tree, and MLP  
- Show confusion matrices and a decision tree visualization (first 2 levels)  
- Print accuracy summary for all three models  

## Models

| Model          | Description                          |
|----------------|--------------------------------------|
| **Naive Bayes** | Gaussian NB on PCA-reduced features |
| **Decision Tree** | max_depth=15, fit on PCA features  |
| **MLP**        | 2 hidden layers (128, 64), ReLU, 500 max iterations |

## Outputs

- PCA explained variance plot  
- Confusion matrix (heatmap) for each model  
- Decision tree plot (first 2 levels)  
- Console: classification reports and final accuracy comparison  


