# Plant-Disease-Detection-using-PyTorch-CNN
A deep learning project that classifies plant leaf diseases across 15 categories using a custom Convolutional Neural Network (CNN) built from scratch in PyTorch. The pipeline includes automated dataset downloading, data augmentation, early stopping, learning rate scheduling, evaluation metrics, and Grad-CAM visual explanations.


 ## Features

• Automated Data Pipeline: Downloads the PlantVillage dataset directly via kagglehub and splits it into training (70%), validation (15%), and test (15%) sets.

• Custom CNN Architecture: A 4-block convolutional neural network with Batch Normalization, ReLU activations, MaxPooling, and Dropout layers for regularization.

• Smart Training Loop: Includes ReduceLROnPlateau learning rate scheduling, EarlyStopping to prevent overfitting, automatic checkpointing (best_model.pth), and training logs (training_log.txt).

• Comprehensive Evaluation: Generates interactive training curves (Plotly), a classification report (precision, recall, F1-score), and a confusion matrix heatmap (Seaborn).

• Model Interpretability (Grad-CAM): Visualizes which parts of a leaf the model focuses on when making predictions.

 ## Tech Stack

• Deep Learning: PyTorch, Torchvision

• Data Processing & Metrics: NumPy, Scikit-learn, Pillow (PIL), OpenCV

• Visualization: Matplotlib, Seaborn, Plotly

• Dataset Management: KaggleHub

 ## Dataset

This project uses the PlantVillage Dataset (emmarex/plantdisease on Kaggle), which contains labeled images of healthy and diseased crop leaves (such as tomato, potato, and bell pepper).

• Image Resolution: Resized to 128x128 pixels

• Augmentations (Training): Random horizontal flips, random rotations (± 10°), color jittering, and standard normalization.

 ## Model Architecture

The CNNClassifier consists of:
1. Convolutional Backbone: 4 sequential blocks (Conv2d → ReLU → BatchNorm2d → MaxPool2d) expanding channels from 3 → 32 → 64 → 128 → 256.
2. Classifier Head: Flattened feature maps passed through Dropout(0.5) → Linear(16384, 512) → ReLU → Dropout(0.5) → Linear(512, num_classes).

 ## Getting Started


1.Prerequisites:
 
 Install the required Python libraries:
 bash
 pip install torch torchvision kagglehub scikit-learn matplotlib seaborn plotly opencv-   python pillow numpy
 Use code with caution.

2.Run the Training & Evaluation Pipeline:

 Execute the main script to download the data, train the model for up to 50 epochs, and   generate evaluation plots:
 bash
 python main.py
 Use code with caution.

3.Output Files:

 After running, the script will generate:
 • best_model.pth: Model weights saved at the highest validation accuracy.
 • final_model.pth: Model weights saved at the end of training.
 • training_log.txt: Epoch-by-epoch training and validation metrics.

 4.Inference & Grad-CAM Visualization:

 To test the trained model on a single leaf image and view its Grad-CAM heatmap, update   sample_image_path in main() with your target image path:
 python
 sample_image_path = "path/to/your/leaf_image.jpg"
 predicted_class, confidence = predict_disease(sample_image_path, 'best_model.pth'
