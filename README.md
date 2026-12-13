# Image Classification with PyTorch

**Author:** Halima Mahdi Mohammed (ID 670315), USIU-Africa

A 10-class image classifier built with PyTorch using transfer learning and Optuna hyper-parameter search.

## Files
- `Image_Classification_Halima_670315.ipynb`: full notebook with code, outputs and written description
- `Test_predictions.csv`: predictions for the 46,000 test images (columns: `id`, `label`)

## Data
- `Train.csv`: 4,000 labelled images (400 per class)
- `Test.csv`: 46,000 images to predict
- Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Approach
- **Data loader:** custom `ImageDataset` subclassing `torch.utils.data.Dataset`, loading images lazily.
- **Augmentation (training only):** random resized crop, horizontal flip, rotation, colour jitter, random erasing.
- **Model:** ImageNet-pretrained ResNet50 or EfficientNet-B0 with the head replaced by Dropout + Linear(10).
- **Hyper-parameter selection:** Optuna (TPE sampler, median pruner), 12 trials of 4 epochs. Searched backbone, optimizer, learning rate, weight decay, batch size, dropout and label smoothing.
- **Final model:** retrained on all 4,000 labelled images with the best settings, then predicted the test set using flip test-time augmentation.

## Results
- Best settings: ResNet50, SGD (nesterov), lr 0.0085, weight decay 4e-6, batch size 32, dropout 0.039, label smoothing 0.059
- Validation accuracy: **94.5%** (12 epochs, 20% stratified hold-out)

## How to run
1. Open the notebook in Google Colab and set Runtime to T4 GPU.
2. Run all cells and upload the dataset zip(s) when prompted.
3. `Test_predictions.csv` is created and downloaded at the end.
