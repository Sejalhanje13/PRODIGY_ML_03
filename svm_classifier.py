"""
Cats vs Dogs Image Classification using SVM
Prodigy Infotech ML Internship - Task 03
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


# -----------------------------
# Image Parameters
# -----------------------------

IMG_SIZE = 64


# -----------------------------
# Project Paths (AUTO-DETECT)
# -----------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

train_path = os.path.join(BASE_DIR, "data", "dataset", "training_set")
test_path = os.path.join(BASE_DIR, "data", "dataset", "test_set")
output_path = os.path.join(BASE_DIR, "outputs")

os.makedirs(output_path, exist_ok=True)


# -----------------------------
# Feature Extraction using HOG
# -----------------------------

def extract_features(image):

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# -----------------------------
# Load Dataset
# -----------------------------

def load_dataset(path):

    data = []
    labels = []

    categories = ["cats", "dogs"]

    for label, category in enumerate(categories):

        folder = os.path.join(path, category)

        for img in os.listdir(folder):

            img_path = os.path.join(folder, img)

            try:

                image = cv2.imread(img_path)

                if image is None:
                    continue

                features = extract_features(image)

                data.append(features)
                labels.append(label)

            except:
                pass

    return np.array(data), np.array(labels)


# -----------------------------
# Load Data
# -----------------------------

print("Loading training data...")
X_train, y_train = load_dataset(train_path)

print("Loading test data...")
X_test, y_test = load_dataset(test_path)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# -----------------------------
# Train SVM Model
# -----------------------------

print("Training SVM model...")

model = SVC(kernel="linear")

model.fit(X_train, y_train)


# -----------------------------
# Model Prediction
# -----------------------------

y_pred = model.predict(X_test)


# -----------------------------
# Evaluation
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))


# -----------------------------
# Confusion Matrix
# -----------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Cat", "Dog"])
disp.plot()

plt.title("Confusion Matrix")

plt.savefig(os.path.join(output_path, "confusion_matrix.png"))

plt.show()


# -----------------------------
# Prediction Visualization
# -----------------------------

def show_predictions():

    categories = ["Cat", "Dog"]

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))

    axes = axes.ravel()

    test_images = []

    for category in ["cats", "dogs"]:

        folder = os.path.join(test_path, category)

        for img in os.listdir(folder)[:3]:

            test_images.append(os.path.join(folder, img))

    for i, img_path in enumerate(test_images):

        image = cv2.imread(img_path)

        features = extract_features(image).reshape(1, -1)

        prediction = model.predict(features)[0]

        axes[i].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[i].set_title(categories[prediction])
        axes[i].axis("off")

    plt.tight_layout()

    plt.savefig(os.path.join(output_path, "predictions.png"))

    plt.show()


show_predictions()