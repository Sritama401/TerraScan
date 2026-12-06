
import torch
import numpy as np
from PIL import Image

from terrascan.model import load_model


# ImageNet normalization values used during training
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image):
    """
    Prepare an uploaded image for model prediction.
    """

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize to the training image size
    image = image.resize((512, 512))

    # Convert image into a NumPy array
    image_array = np.array(image, dtype=np.float32) / 255.0

    # Apply ImageNet normalization
    image_array = (image_array - MEAN) / STD

    # Convert HWC format to CHW format
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor


def predict_image(model, image):
    """
    Predict the land-cover class of every pixel.
    """

    input_tensor = preprocess_image(image)

    with torch.no_grad():
        output = model(input_tensor)

        # Select the class with the highest score per pixel
        prediction = torch.argmax(output, dim=1)

    return prediction.squeeze(0).numpy()
