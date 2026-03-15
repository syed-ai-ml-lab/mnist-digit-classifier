# MNIST Digit Classifier

This project implements a simple neural network for classifying handwritten digits from the **MNIST dataset** using **TensorFlow / Keras**.

## Features

* Fully connected neural network using **Dense layers**
* Includes a **validation split** during training
* Plots **training and validation accuracy & loss**
* Saves the trained model (`mnist_model.h5`)
* Predicts digits for sample test images

## Dataset

The model uses the MNIST dataset, which contains:

* **60,000 training images**
* **10,000 test images**
* **28×28 grayscale images** of handwritten digits (0–9)

## Project Structure

```
mnist-digit-classifier/
│
├── mnist_classifier.py
├── README.md

```

## Installation

Install the required libraries:

```bash
pip install tensorflow matplotlib scikit-learn numpy
```

## How to Run

Run the training script:

```bash
python mnist_classifier.py
```

The script will:

* Train the neural network
* Display **training & validation accuracy and loss graphs**
* Evaluate performance on the test dataset
* Show predictions for the first 5 test images

## Model Architecture

```
Input: 28×28 image
Flatten Layer
Dense (128 neurons, ReLU)
Dense (64 neurons, ReLU)
Dense (10 neurons, Softmax)
```

## Results

Typical performance:

* **Test Accuracy:** ~97–98%

## Author

**Syed Razviuddin**
