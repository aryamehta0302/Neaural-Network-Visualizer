"""
Neural Network Model Definition for MNIST Digit Classification

This module defines a Convolutional Neural Network (CNN) architecture
for classifying handwritten digits (0-9) from the MNIST dataset.

CNN Architecture (achieves 99%+ accuracy):
    Conv Layer 1: 1 -> 32 filters, 3x3 kernel, ReLU, MaxPool 2x2
    Conv Layer 2: 32 -> 64 filters, 3x3 kernel, ReLU, MaxPool 2x2
    Dropout: 25% (prevents overfitting)
    Fully Connected 1: 3136 -> 128 neurons, ReLU
    Dropout: 50%
    Output Layer: 128 -> 10 neurons (one for each digit 0-9)

Why CNN instead of MLP?
- CNNs recognize spatial patterns (edges, curves, shapes)
- Translation invariant - works even if digit is slightly off-center
- Much higher accuracy (99%+ vs 97% for MLP)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTClassifier(nn.Module):
    """
    A Convolutional Neural Network for MNIST digit classification.
    
    CNNs are much more accurate than MLPs for image recognition because
    they can learn spatial hierarchies of features (edges -> shapes -> digits).
    """
    
    def __init__(self):
        """
        Initialize the CNN layers.
        
        Architecture:
        - 2 convolutional layers with ReLU and max pooling
        - Dropout for regularization
        - 2 fully connected layers
        """
        super(MNISTClassifier, self).__init__()
        
        # First convolutional layer: 1 input channel -> 32 output channels
        # Kernel size 3x3, with padding to maintain size
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        
        # Second convolutional layer: 32 -> 64 channels
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # Dropout layers to prevent overfitting
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)
        
        # Fully connected layers
        # After 2 max pools: 28x28 -> 14x14 -> 7x7
        # 64 channels * 7 * 7 = 3136 features
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        """
        Forward pass: how data flows through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)
            
        Returns:
            Output tensor of shape (batch_size, 10) - raw scores for each class
        """
        # Ensure input has correct shape
        if x.dim() == 2:
            # If flattened (batch_size, 784), reshape to (batch_size, 1, 28, 28)
            x = x.view(-1, 1, 28, 28)
        elif x.dim() == 3:
            # If (batch_size, 28, 28), add channel dimension
            x = x.unsqueeze(1)
        
        # Conv layer 1: conv -> ReLU -> max pool
        x = self.conv1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        
        # Conv layer 2: conv -> ReLU -> max pool -> dropout
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        
        # Flatten for fully connected layers
        x = x.view(-1, 64 * 7 * 7)
        
        # FC layers with dropout
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        
        return x
    
    def forward_with_activations(self, x):
        """
        Forward pass that also returns intermediate activations.
        
        This is useful for visualization - we can see how each layer
        transforms the input and which neurons are "firing" (activated).
        
        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)
            
        Returns:
            tuple: (output, dict of layer activations)
        """
        activations = {}
        
        # Ensure input has correct shape
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Store input (flattened for visualization)
        activations['input'] = x.view(-1, 784).detach().clone()
        
        # Conv layer 1
        x = self.conv1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        # Sample some channels for visualization
        activations['hidden1'] = x.view(x.size(0), -1)[:, :128].detach().clone()
        
        # Conv layer 2
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        # Sample for visualization
        activations['hidden2'] = x.view(x.size(0), -1)[:, :64].detach().clone()
        
        # FC layers
        x = x.view(-1, 64 * 7 * 7)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        
        activations['output'] = x.detach().clone()
        
        return x, activations
    
    def get_weights(self):
        """
        Get layer weights for visualization.
        
        Returns:
            dict: Dictionary containing weight matrices for each layer
        """
        return {
            'fc1': self.fc1.weight.detach().clone(),
            'fc2': self.fc2.weight.detach().clone(),
            'conv1': self.conv1.weight.detach().clone(),
            'conv2': self.conv2.weight.detach().clone()
        }


def load_model(model_path='models/mnist_cnn.pth'):
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to the saved model weights
        
    Returns:
        MNISTClassifier: The loaded model in evaluation mode
    """
    model = MNISTClassifier()
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()  # Set to evaluation mode (disables dropout, etc.)
    return model
