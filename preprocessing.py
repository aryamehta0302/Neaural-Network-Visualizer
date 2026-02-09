"""
Image Preprocessing Module - Enhanced for Maximum Accuracy

This module handles the conversion of user drawings into a format
that the neural network can understand, with advanced preprocessing
to match MNIST format as closely as possible.

Key Improvements:
1. Digit centering - shifts the digit to the center of mass
2. Binarization - cleans up grayscale values for sharper input
3. Proper padding - ensures digit doesn't touch edges
4. Aspect ratio preservation - maintains digit proportions

This preprocessing is crucial - the network was trained on MNIST images,
so user input must be transformed to match that format exactly.
"""

import numpy as np
from PIL import Image
import torch
from scipy import ndimage


def get_bounding_box(img_array):
    """
    Find the bounding box of non-zero pixels in the image.
    
    Args:
        img_array: 2D numpy array (grayscale image)
        
    Returns:
        tuple: (top, bottom, left, right) coordinates, or None if empty
    """
    # Find rows and columns with non-zero pixels
    rows = np.any(img_array > 10, axis=1)  # threshold to ignore noise
    cols = np.any(img_array > 10, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        return None
    
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    return (rmin, rmax, cmin, cmax)


def center_digit(img_array, target_size=20):
    """
    Center the digit in a 28x28 frame with proper padding.
    
    MNIST digits are centered by their center of mass and have
    approximately 4 pixels of padding on each side.
    
    Args:
        img_array: 2D numpy array (grayscale image)
        target_size: size of the digit within the 28x28 frame (default 20)
        
    Returns:
        numpy.ndarray: 28x28 centered image
    """
    # Get bounding box
    bbox = get_bounding_box(img_array)
    if bbox is None:
        return np.zeros((28, 28), dtype=np.float32)
    
    top, bottom, left, right = bbox
    
    # Crop to bounding box with small margin
    margin = 2
    top = max(0, top - margin)
    bottom = min(img_array.shape[0], bottom + margin + 1)
    left = max(0, left - margin)
    right = min(img_array.shape[1], right + margin + 1)
    
    cropped = img_array[top:bottom, left:right]
    
    # Calculate aspect ratio preserving resize
    h, w = cropped.shape
    if h == 0 or w == 0:
        return np.zeros((28, 28), dtype=np.float32)
    
    # Scale to fit within target_size while preserving aspect ratio
    scale = target_size / max(h, w)
    new_h = int(h * scale)
    new_w = int(w * scale)
    
    # Ensure minimum size
    new_h = max(1, new_h)
    new_w = max(1, new_w)
    
    # Resize cropped digit
    cropped_pil = Image.fromarray(cropped.astype(np.uint8))
    resized = cropped_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized_array = np.array(resized).astype(np.float32)
    
    # Create 28x28 canvas and paste centered digit
    result = np.zeros((28, 28), dtype=np.float32)
    
    # Calculate position to center the digit
    start_y = (28 - new_h) // 2
    start_x = (28 - new_w) // 2
    
    # Paste the resized digit
    result[start_y:start_y + new_h, start_x:start_x + new_w] = resized_array
    
    # Shift to center of mass (like MNIST preprocessing)
    cy, cx = ndimage.center_of_mass(result)
    if not np.isnan(cy) and not np.isnan(cx):
        shift_y = 14 - cy  # 14 is center of 28x28
        shift_x = 14 - cx
        result = ndimage.shift(result, [shift_y, shift_x], mode='constant', cval=0)
    
    return result


def apply_binarization(img_array, threshold=50):
    """
    Apply soft binarization to clean up the image.
    
    This helps because MNIST digits have relatively clean strokes,
    while user drawings may have grayscale antialiasing.
    
    Args:
        img_array: 2D numpy array (0-255 range)
        threshold: minimum value to keep (default 50)
        
    Returns:
        numpy.ndarray: cleaned image
    """
    result = img_array.copy()
    # Zero out noise below threshold
    result[result < threshold] = 0
    # Enhance contrast for values above threshold
    result = np.clip(result * 1.2, 0, 255)
    return result


def preprocess_canvas(canvas_data):
    """
    Convert canvas drawing data to a format suitable for the neural network.
    
    Enhanced preprocessing pipeline:
    1. Convert to grayscale
    2. Apply binarization to clean up noise
    3. Center the digit in the frame (like MNIST)
    4. Normalize using MNIST statistics
    5. Convert to PyTorch tensor
    
    Args:
        canvas_data: numpy array from canvas
                    Shape: (height, width, 4) - RGBA format
                    
    Returns:
        torch.Tensor: Preprocessed image tensor of shape (1, 1, 28, 28)
                     Ready to be fed into the CNN
    """
    if canvas_data is None:
        return None
    
    # =========================================================================
    # Step 1: Convert to grayscale
    # =========================================================================
    image = Image.fromarray(canvas_data.astype('uint8'), 'RGBA')
    image = image.convert('L')
    img_array = np.array(image)
    
    # =========================================================================
    # Step 2: Apply binarization to clean up the image
    # =========================================================================
    img_array = apply_binarization(img_array, threshold=40)
    
    # =========================================================================
    # Step 3: Center the digit in 28x28 frame
    # =========================================================================
    # This is CRITICAL - MNIST digits are centered by center of mass
    img_array = center_digit(img_array, target_size=20)
    
    # =========================================================================
    # Step 4: Normalize pixel values
    # =========================================================================
    # Scale to [0, 1] then apply MNIST normalization
    img_array = img_array.astype(np.float32) / 255.0
    img_array = (img_array - 0.1307) / 0.3081
    
    # =========================================================================
    # Step 5: Convert to PyTorch tensor for CNN
    # =========================================================================
    # Shape: (1, 1, 28, 28) - (batch, channels, height, width)
    tensor = torch.from_numpy(img_array).float()
    tensor = tensor.view(1, 1, 28, 28)
    
    return tensor


def get_pixel_grid(canvas_data):
    """
    Get the 28x28 pixel grid from canvas data for visualization.
    
    This shows what the neural network "sees" as input.
    Uses the same centering logic as preprocessing.
    
    Args:
        canvas_data: numpy array from canvas
        
    Returns:
        numpy.ndarray: 28x28 grayscale image (values 0-255)
    """
    if canvas_data is None:
        return np.zeros((28, 28), dtype=np.uint8)
    
    # Convert to PIL Image
    image = Image.fromarray(canvas_data.astype('uint8'), 'RGBA')
    
    # Convert to grayscale
    image = image.convert('L')
    img_array = np.array(image)
    
    # Apply binarization
    img_array = apply_binarization(img_array, threshold=40)
    
    # Center the digit (same as preprocessing)
    img_array = center_digit(img_array, target_size=20)
    
    return img_array.astype(np.uint8)


def is_canvas_empty(canvas_data):
    """
    Check if the canvas is empty (nothing drawn).
    
    Args:
        canvas_data: numpy array from streamlit-drawable-canvas
        
    Returns:
        bool: True if canvas is empty or nearly empty
    """
    if canvas_data is None:
        return True
    
    # Check if there's any significant drawing
    # Sum all alpha channel values - if very low, canvas is empty
    if len(canvas_data.shape) == 3 and canvas_data.shape[2] == 4:
        # RGBA - check alpha channel
        alpha = canvas_data[:, :, 3]
        return np.sum(alpha) < 1000  # Threshold for "empty"
    
    return np.sum(canvas_data) < 1000
