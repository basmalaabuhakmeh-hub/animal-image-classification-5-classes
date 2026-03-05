import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

IMAGE_SIZE = (64, 64)
DATA_DIR = r"C:/Users/Asus/Downloads/test"  

def load_images(data_dir, image_size):
    X = []
    y = []
    class_names = sorted(os.listdir(data_dir))
    label_map = {cls_name: idx for idx, cls_name in enumerate(class_names)}

    for cls_name in class_names:
        cls_path = os.path.join(data_dir, cls_name)
        if not os.path.isdir(cls_path):
            continue
        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)
            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, image_size)
                X.append(img.flatten())
                y.append(label_map[cls_name])
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
    return np.array(X), np.array(y), class_names

def evaluate_model(name, y_true, y_pred, class_names):
    print(f"\n{name} Results:")
    acc = accuracy_score(y_true, y_pred)
    print("Accuracy:", acc)
    print("Classification Report:\n", classification_report(y_true, y_pred, target_names=class_names))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.title(f'{name} Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()
    return acc

# Load dataset
X, y, class_names = load_images(DATA_DIR, IMAGE_SIZE)

print(f"\nTotal number of images: {len(y)}")
for idx, class_name in enumerate(class_names):
    print(f"{class_name}: {(y == idx).sum()} images")

# Normalize pixel values
X = X.astype('float32') / 255.0

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# PCA for dimensionality reduction
pca = PCA(n_components=100)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# PCA explained variance plot
plt.figure(figsize=(8, 4))
plt.plot(np.cumsum(pca.explained_variance_ratio_)[:100])
plt.xlabel('Number of PCA Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA Explained Variance')
plt.grid(True)
plt.show()

# ========== Model 1: Naive Bayes ==========
nb_model = GaussianNB()
nb_model.fit(X_train_pca, y_train)
y_pred_nb = nb_model.predict(X_test_pca)
acc_nb = evaluate_model("Naive Bayes", y_test, y_pred_nb, class_names)

# ========== Model 2: Decision Tree ==========
dt_model = DecisionTreeClassifier(max_depth=15, random_state=42)
dt_model.fit(X_train_pca, y_train)
y_pred_dt = dt_model.predict(X_test_pca)
acc_dt = evaluate_model("Decision Tree", y_test, y_pred_dt, class_names)

# Decision Tree Visualization (first 2 levels)
plt.figure(figsize=(12, 6))
plot_tree(dt_model, feature_names=None, class_names=class_names, filled=True, max_depth=2)
plt.title("Decision Tree Visualization (First 2 Levels)")
plt.show()

# ========== Model 3: MLP Classifier ==========
mlp_model = MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu',
                          learning_rate_init=0.001, max_iter=500, random_state=42)
mlp_model.fit(X_train_pca, y_train)
y_pred_mlp = mlp_model.predict(X_test_pca)
acc_mlp = evaluate_model("MLP Classifier", y_test, y_pred_mlp, class_names)

# Final accuracy comparison table
models_summary = {
    "Naive Bayes": acc_nb,
    "Decision Tree": acc_dt,
    "MLP Classifier": acc_mlp
}
print("\nModel Accuracy Summary:")
for model, acc in models_summary.items():
    print(f"{model}: {acc:.4f}")
