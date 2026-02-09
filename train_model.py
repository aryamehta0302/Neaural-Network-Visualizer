"""
MNIST CNN Model Training Script - Enhanced for Maximum Accuracy

This script trains the CNN neural network on the MNIST handwritten digit dataset.
The MNIST dataset contains 60,000 training images and 10,000 test images of 
handwritten digits (0-9), each 28x28 pixels in grayscale.

Key Improvements over basic MLP:
1. CNN architecture achieves 99%+ accuracy
2. 15 epochs of training (vs 5)
3. Data augmentation for better generalization
4. Learning rate scheduler for optimal convergence
5. Dropout for regularization

Run this script once before using the visualization app:
    python train_model.py
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import MNISTClassifier


def train_model():
    """
    Train the MNIST CNN classifier and save the trained weights.
    """
    print("=" * 60)
    print("MNIST Neural Network Training - CNN Edition")
    print("=" * 60)
    
    # =========================================================================
    # STEP 1: Set up the device (CPU only as per requirements)
    # =========================================================================
    device = torch.device('cpu')
    print(f"\nUsing device: {device}")
    
    # =========================================================================
    # STEP 2: Define data transformations with augmentation
    # =========================================================================
    # Training transforms include augmentation for better generalization
    train_transform = transforms.Compose([
        transforms.RandomRotation(10),  # Slight rotation to handle user variance
        transforms.RandomAffine(
            degrees=0, 
            translate=(0.1, 0.1),  # Small translation
            scale=(0.9, 1.1)  # Slight scaling
        ),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
    ])
    
    # Test transforms (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # =========================================================================
    # STEP 3: Load the MNIST dataset
    # =========================================================================
    print("\nLoading MNIST dataset...")
    
    # Training data: 60,000 images for learning
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=train_transform
    )
    
    # Test data: 10,000 images for evaluation
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=test_transform
    )
    
    # DataLoaders batch the data and shuffle it for training
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # =========================================================================
    # STEP 4: Create the CNN model
    # =========================================================================
    model = MNISTClassifier().to(device)
    print(f"\nModel architecture:")
    print(model)
    
    # Count the number of trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal trainable parameters: {total_params:,}")
    
    # =========================================================================
    # STEP 5: Set up training components
    # =========================================================================
    
    # Loss function: Cross-Entropy Loss
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer: Adam with slightly higher learning rate
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Learning rate scheduler: reduce LR when plateau
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    # =========================================================================
    # STEP 6: Training loop - 15 epochs for better accuracy
    # =========================================================================
    num_epochs = 15
    best_accuracy = 0.0
    
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60)
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Iterate through batches
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Zero the gradients from previous iteration
            optimizer.zero_grad()
            
            # Forward pass: get predictions
            outputs = model(images)
            
            # Calculate loss
            loss = criterion(outputs, labels)
            
            # Backward pass: calculate gradients
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            # Track statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Print progress every 300 batches
            if (batch_idx + 1) % 300 == 0:
                print(f"  Epoch {epoch+1}/{num_epochs}, "
                      f"Batch {batch_idx+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}")
        
        # Calculate epoch statistics
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        # Evaluate on test set after each epoch
        test_accuracy = evaluate(model, test_loader, device)
        
        print(f"\nEpoch {epoch+1} Complete:")
        print(f"  Average Loss: {epoch_loss:.4f}")
        print(f"  Training Accuracy: {epoch_acc:.2f}%")
        print(f"  Test Accuracy: {test_accuracy:.2f}%")
        print("-" * 40)
        
        # Update learning rate based on loss
        scheduler.step(epoch_loss)
        
        # Save best model
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            save_model(model, 'models/mnist_cnn.pth')
            print(f"  *** New best model saved! ({best_accuracy:.2f}%)")
    
    # =========================================================================
    # STEP 7: Final evaluation
    # =========================================================================
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set...")
    print("=" * 60)
    
    # Load best model
    model.load_state_dict(torch.load('models/mnist_cnn.pth', map_location='cpu', weights_only=True))
    final_accuracy = evaluate(model, test_loader, device)
    
    print(f"\nFinal Test Accuracy: {final_accuracy:.2f}%")
    print(f"Best Accuracy Achieved: {best_accuracy:.2f}%")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print("\nYou can now run the visualization app:")
    print("  python app.py")
    
    return model


def evaluate(model, test_loader, device):
    """Evaluate model accuracy on test set."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return 100. * correct / total


def save_model(model, path):
    """Save model weights to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


if __name__ == '__main__':
    train_model()
