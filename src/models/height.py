"""Path A models: single image -> height above ground (m), one channel at input resolution.

  unet               U-Net with an ImageNet encoder (segmentation_models_pytorch); default, as before
  dav2_s/dav2_b/dav2_l  Depth Anything V2 (Small/Base/Large, HuggingFace transformers) fine-tuned to
                     metric AGL. Inputs are reflect-padded to multiples of 14 (ViT patch) and cropped back.

Checkpoints store their args; old ones without "arch" are U-Nets.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DAV2_HF = {"s": "depth-anything/Depth-Anything-V2-Small-hf",
           "b": "depth-anything/Depth-Anything-V2-Base-hf",
           "l": "depth-anything/Depth-Anything-V2-Large-hf"}


class DAv2Height(nn.Module):
    def __init__(self, size="b", pretrained=True):
        super().__init__()
        from transformers import AutoConfig, DepthAnythingForDepthEstimation
        name = DAV2_HF[size]
        if pretrained:
            self.net = DepthAnythingForDepthEstimation.from_pretrained(name)
        else:   # weights come from our checkpoint; only the architecture is needed
            self.net = DepthAnythingForDepthEstimation(AutoConfig.from_pretrained(name))

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % 14, (-w) % 14
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        y = self.net(pixel_values=x).predicted_depth[:, None]
        if y.shape[-2:] != x.shape[-2:]:
            y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return y[..., :h, :w]

    def param_groups(self, lr, backbone_mult=0.1):
        """Pretrained ViT encoder learns slower than the DPT neck/head (standard DAv2 fine-tuning)."""
        bb = [p for n, p in self.net.named_parameters() if n.startswith("backbone.")]
        rest = [p for n, p in self.net.named_parameters() if not n.startswith("backbone.")]
        return [{"params": bb, "lr": lr * backbone_mult}, {"params": rest, "lr": lr}]


def build_height_model(args, pretrained=True):
    """args: dict (checkpoint args or vars(argparse))."""
    arch = args.get("arch", "unet")
    if arch == "unet":
        import segmentation_models_pytorch as smp
        weights = "imagenet" if pretrained and not args.get("no_pretrained") else None
        return smp.Unet(args.get("encoder", "resnet34"), encoder_weights=weights, in_channels=3, classes=1)
    if arch.startswith("dav2_") and arch[-1] in DAV2_HF:
        return DAv2Height(arch[-1], pretrained=pretrained and not args.get("no_pretrained"))
    raise ValueError(f"unknown height architecture {arch}")
