# CatDog-CNN-Classifier

A deep learning image classifier that distinguishes between cats and dogs using Convolutional Neural Networks (CNN) built with TensorFlow/Keras.

## Overview

This project implements a binary image classifier using a custom CNN architecture to classify images of cats and dogs. The model achieves ~80% training accuracy and ~77% validation accuracy.

## Features

- Custom CNN architecture with regularization techniques
- Image preprocessing and normalization
- Training/validation visualization
- GPU-accelerated training support (Google Colab)

## Dataset

The project uses the [Dogs vs Cats dataset](https://www.kaggle.com/datasets/salader/dogs-vs-cats) from Kaggle:
- **Training images**: ~20,000 (balanced between cats and dogs)
- **Test images**: ~5,000

## Model Architecture

```
Sequential CNN:
├── Conv2D (32 filters, 3x3) + BatchNorm + MaxPool + Dropout
├── Conv2D (64 filters, 3x3) + BatchNorm + MaxPool + Dropout
├── Conv2D (128 filters, 3x3) + BatchNorm + MaxPool + Dropout
├── Flatten
├── Dense (128 neurons) + BatchNorm + Dropout
├── Dense (64 neurons) + BatchNorm + Dropout
└── Dense (1 neuron, Sigmoid activation)
```

**Total Parameters**: ~14.8M

## Technologies Used

- **TensorFlow/Keras** - Deep learning framework
- **OpenCV** - Image processing
- **Matplotlib** - Visualization
- **NumPy** - Numerical computations
- **Python 3.x**

## Getting Started

### Prerequisites

```bash
pip install tensorflow opencv-python matplotlib numpy
```

### Setup Kaggle API (for dataset download)

1. Create a Kaggle account and generate an API key
2. Place `kaggle.json` in `~/.kaggle/`
3. Download the dataset:
```bash
kaggle datasets download -d salader/dogs-vs-cats
```

### Running the Notebook

1. Open `Cat_Vs_Dog_Image_Classifier.ipynb` in Jupyter or Google Colab
2. Follow the cells sequentially to:
   - Download and extract the dataset
   - Preprocess images
   - Build and train the model
   - Visualize training results

## Project Structure

```
dogs_vs_cats/
├── Cat_Vs_Dog_Image_Classifier.ipynb  # Main training notebook
├── train/                              # Training dataset
│   ├── cats/                           # Cat images
│   └── dogs/                           # Dog images
├── test/                               # Test dataset
│   ├── cats/                           # Cat images
│   └── dogs/                           # Dog images
├── README.md                           # Project documentation
└── .gitignore                          # Git ignore file
```

## Results

| Metric | Training | Validation |
|--------|----------|------------|
| Accuracy | ~80% | ~77% |
| Epochs | 10 | - |

## Future Improvements

- [ ] Implement data augmentation for better generalization
- [ ] Try transfer learning with pre-trained models (VGG16, ResNet)
- [ ] Add model checkpointing and early stopping
- [ ] Create a web interface for predictions
- [ ] Optimize for mobile deployment

## License

This project is open source and available for educational purposes.

## Author

Muhammad Awais

## Acknowledgments

- Dataset provided by Kaggle
- Developed using Google Colab with GPU support
