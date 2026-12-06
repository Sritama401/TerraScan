
import numpy as np
from PIL import Image


# Each class ID is mapped to an RGB colour
CLASS_COLORS = {
    0: (0, 0, 0),        # Background - Black
    1: (255, 0, 0),      # Building - Red
    2: (0, 255, 0),      # Woodland - Green
    3: (0, 0, 255),      # Water - Blue
    4: (255, 255, 0)     # Road - Yellow
}


def create_color_mask(prediction):
    """
    Convert a class-ID prediction mask into an RGB colour image.
    """

    height, width = prediction.shape

    # Create an empty RGB image
    color_mask = np.zeros((height, width, 3), dtype=np.uint8)

    # Assign a colour to every predicted class
    for class_id, color in CLASS_COLORS.items():
        color_mask[prediction == class_id] = color

    return Image.fromarray(color_mask, mode="RGB")


def create_comparison(original_image, prediction):
    """
    Display the original satellite image beside its predicted mask.
    """

    from matplotlib import pyplot as plt

    color_mask = create_color_mask(prediction)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(original_image)
    axes[0].set_title("Original Satellite Image")
    axes[0].axis("off")

    axes[1].imshow(color_mask)
    axes[1].set_title("TerraScan Prediction")
    axes[1].axis("off")

    plt.tight_layout()
    return fig

CLASS_NAMES = {
    0: "Background",
    1: "Building",
    2: "Woodland",
    3: "Water",
    4: "Road"
}


def calculate_class_percentages(prediction):
    """
    Calculate the percentage of pixels belonging to each class.
    """

    total_pixels = prediction.size
    percentages = {}

    for class_id, class_name in CLASS_NAMES.items():
        pixel_count = np.sum(prediction == class_id)

        percentage = (pixel_count / total_pixels) * 100

        percentages[class_name] = round(float(percentage), 2)

    return percentages
