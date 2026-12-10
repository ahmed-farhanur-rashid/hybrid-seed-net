# Encoders and task interface

The active package uses standard timm 1.0.30 encoders and newly implemented pooling-output adapters, heads and objectives. Registry entries specify the upstream initialized-weight identifier, output dimension, supported square sizes, RGB normalization and supported CNN attribution layer. All Phase 1 tests used random initialization.

| CLI model name | Pooled width | Supported sizes |
|---|---:|---|
| resnet18 | 512 | 64, 224, 384 |
| mobilenetv2_100 | 1280 | 64, 224, 384 |
| mobilenetv3_large_100 | 1280 | 64, 224, 384 |
| tf_efficientnetv2_s | 1280 | 224, 300, 384 |
| convnext_tiny | 768 | 64, 224, 384 |
| deit_small_patch16_224 | 384 | 224 |
| swin_tiny_patch4_window7_224 | 768 | 224 |
| mobilevit_s | 640 | 224, 256, 384 |
| maxvit_tiny_tf_224 | 512 | 224 |

The encoder returns a pooled batch × feature matrix. The head dictionary returns `joint` logits and/or named binary logits for the selected attributes. Future implementation can register an approved encoder and expose these same named logits to the existing objective, trainer and evaluator. A network with task-conditioned branches can implement the same output contract. Phase 1 establishes no new seed architecture.

## Historical source at a5e7675

V1 used torchvision MobileNetV2 features with a 1280 × 7 × 7 final map at 224 input, optional channel and spatial CBAM, global average pooling and a 1280 → 512 → 256 → class-count classifier with batch normalization, dropout and Mish. The default froze the first ten feature blocks.

V2 tapped MobileNetV2 blocks 13 (96 × 14 × 14) and 18 (1280 × 7 × 7). Only the shallow tap received residual refinement. Both the 256-D texture descriptor and 128-D global context vector were computed from the deep map. Texture combined global per-channel means and standard deviations with learned local statistics. The texture vector also passed through a projection and spatial expansion to join the map fusion. Bilinear alignment brought the shallow map down to 7 × 7. The aligned streams passed through 1 × 1 projections to 256 channels. A common spatial/channel-valued sigmoid gate acted on every aligned stream before summation. The merged result passed through another channel gate, then optional CBAM. Pooling the fused map and concatenating texture and global context yielded 256 + 256 + 128 = 640 head features. The default native head summed logits from two separately parameterized classifiers. The layer's historical “shared” option copied initial weights into separate parameters.

Consequential limitations include shared fusion weights across streams, texture statistics computed at deep resolution, and an initialization-time tap check that forwarded zeros through training-mode backbone normalization. The historical data preparation also inferred frame bursts and could remove a full output directory. The user directed retirement of both model implementations and their training workflows. Git retains the reference source. There is no notebook in this checkout.

```bash
git show a5e7675:src/hybridseednet/models/hybrid_seed_net.py
git show a5e7675:src/hybridseednet/models/hybrid_seed_net_v2.py
git show a5e7675:src/hybridseednet/models/layers.py
```
