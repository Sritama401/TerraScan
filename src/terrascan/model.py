
import torch
import segmentation_models_pytorch as smp


def build_model():
    """
    Create the TerraScan U-Net model.

    Architecture:
    - Encoder: ResNet34
    - Input channels: 3 (RGB)
    - Output classes: 5
    """

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=5
    )

    return model


def load_model(checkpoint_path, device="cpu"):
    """
    Load the trained TerraScan model from a checkpoint.
    """

    model = build_model()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    return model
