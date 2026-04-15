# Cats vs Dogs Image Classification using SVM

This project implements an **Image Classification model** using **Support Vector Machine (SVM)** to distinguish between images of **cats and dogs**.  
It was developed as part of **Task-03 of the Prodigy Infotech Machine Learning Internship**.

## 📌 Project Overview

The goal of this project is to build a machine learning model that can automatically classify images as either **Cat** or **Dog**.

The workflow includes:
1. Loading the dataset
2. Image preprocessing
3. Feature extraction using **Histogram of Oriented Gradients (HOG)**
4. Training an **SVM classifier**
5. Evaluating the model using accuracy and a confusion matrix
6. Visualizing prediction results

## 🧠 Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Scikit-image

## ⚙️ Methodology

### 1️⃣ Image Preprocessing
- Images are resized to **64 × 64**
- Converted to **grayscale** for feature extraction

### 2️⃣ Feature Extraction
- **HOG (Histogram of Oriented Gradients)** is used to extract important image features.

### 3️⃣ Model Training
- A **Support Vector Machine (SVM)** classifier with a **linear kernel** is used to train the model.

### 4️⃣ Evaluation
The model is evaluated using:
- Accuracy Score
- Classification Report
- Confusion Matrix

## 📊 Results

The model successfully classifies images of cats and dogs using extracted HOG features and an SVM classifier.

The project also generates:
- **Confusion Matrix Visualization**
- **Sample Predictions on Test Images**

## 📂 Project Structure
