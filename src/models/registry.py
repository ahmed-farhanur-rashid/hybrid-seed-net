"""Verified timm encoder IDs. Resolution lists are the supported protocol surface."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Encoder:
    weights: str
    features: int
    sizes: tuple[int, ...] = (64, 224, 384)
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)
    cam: str | None = None


ENCODERS = {
    "convnext_dino": Encoder("convnext_base.dinov3_lvd1689m", 1024, (224, 384, 512)),
    "convnext_v2": Encoder("convnextv2_base.fcmae_ft_in22k_in1k_384", 1024, (224, 384, 512)),
    "swinv2_base": Encoder("swinv2_base_window12to24_192to384.ms_in22k_ft_in1k", 1024, (384,)),
    "maxvit_base": Encoder("maxvit_base_tf_384.in21k_ft_in1k", 768, (384,), (0.5,) * 3, (0.5,) * 3),
    "resnet18": Encoder("resnet18.a1_in1k", 512, cam="layer4"),
    "mobilenetv2_100": Encoder("mobilenetv2_100.ra_in1k", 1280, cam="conv_head"),
    "mobilenetv3_large_100": Encoder("mobilenetv3_large_100.ra_in1k", 1280),
    "tf_efficientnetv2_s": Encoder(
        "tf_efficientnetv2_s.in21k_ft_in1k", 1280, (224, 300, 384), (0.5,) * 3, (0.5,) * 3
    ),
    "convnext_tiny": Encoder("convnext_tiny.in12k_ft_in1k", 768, cam="stages.3"),
    "deit_small_patch16_224": Encoder("deit_small_patch16_224.fb_in1k", 384, (224,)),
    "swin_tiny_patch4_window7_224": Encoder("swin_tiny_patch4_window7_224.ms_in1k", 768, (224,)),
    "mobilevit_s": Encoder("mobilevit_s.cvnets_in1k", 640, (224, 256, 384), (0.0,) * 3, (1.0,) * 3),
    "maxvit_tiny_tf_224": Encoder("maxvit_tiny_tf_224.in1k", 512, (224,)),
}
