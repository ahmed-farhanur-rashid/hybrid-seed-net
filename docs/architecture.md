# Encoders and task interface

The active package uses standard timm 1.0.30 encoders and newly implemented pooling-output adapters, heads and objectives. Registry entries specify the upstream initialized-weight identifier, output dimension, supported square sizes, RGB normalization and supported CNN attribution layer. All Phase 1 tests used random initialization.

| CLI model name | Pooled width | Supported sizes |
|---|---:|---|
| convnext_dino | 1024 | 224, 384, 512 |
| convnext_v2 | 1024 | 224, 384, 512 |
| swinv2_base | 1024 | 384 |
| maxvit_base | 768 | 384 |
| resnet18 | 512 | 64, 224, 384 |
| mobilenetv2_100 | 1280 | 64, 224, 384 |
| mobilenetv3_large_100 | 1280 | 64, 224, 384 |
| tf_efficientnetv2_s | 1280 | 224, 300, 384 |
| convnext_tiny | 768 | 64, 224, 384 |
| deit_small_patch16_224 | 384 | 224 |
| swin_tiny_patch4_window7_224 | 768 | 224 |
| mobilevit_s | 640 | 224, 256, 384 |
| maxvit_tiny_tf_224 | 512 | 224 |

## SEEDRA and matched controls

A0 uses the encoder's native pooled feature and independent heads. For hierarchical variants, a single timm forward returns the four stages and the native final map. The native pooling path preserves the pretrained final normalization. The tested DINOv3 Base widths are 128, 256, 512 and 1,024, with strides 4, 8, 16 and 32.

A6 projects each stage to 192 channels with a 1×1 convolution and channel LayerNorm at each position. Its ordered sequence has twelve tokens.

| Positions | Evidence and calculation |
|---|---|
| 1–4 | Signed positive/negative tails on stages 1 and 2. Subtract the foreground-weighted 5×5 neighborhood mean excluding the center. Require neighbor mass ≥1. For each sign reduce with weighted log-mean-exp at τ=4 in FP32. |
| 5–8 | Boundary then interior at stages 2 and 3. Boundary covers the first quarter of normalized interior distance. A shared projection within each stage maps concatenated weighted mean and standard deviation to 192. |
| 9–10 | Projected native context and stage-4 foreground moments. A failed mask routes the latter through the nonpadding support. |
| 11–12 | Foreground means/standard deviations of scaled Lab and HSV saturation, followed by foreground-minus-conservative-background mean differences. Each vector has its own projection. The native input policy disables the relative vector and its validity bit in background-free arms. |

For positive weights, each signed tail is `[logsumexp(τr + log w) − log(sum w)]/τ`. Invalid tokens are zeroed before combination and masked from attention. The native token is always valid. Each of three learned attribute queries reads the tokens using four shared attention heads. Each binary MLP receives both the native projected context and its normalized residual query output. Equal-weight binary cross-entropy trains the three heads. Joint probabilities are products in canonical attribute order.

A1 concatenates projected stage means. A2, A3 and A4 add the local, regional and chromatic streams respectively. A5 applies a concatenation MLP sized to approximate A6 readout capacity on the same evidence. The projected native head, generic stage queries, stage means plus all three streams, final spatial queries and SimAM-like reweighting are configurable controls. Individual streams, reference region, pooling statistic and absolute/relative photometry are switchable. These controls received synthetic verification. Observed image isolation failed the prerequisite for primary neural training. [Development evidence](phase_two.md)

## Historical source at a5e7675

V1 used torchvision MobileNetV2 features with a 1280 × 7 × 7 final map at 224 input, optional channel and spatial CBAM, global average pooling and a 1280 → 512 → 256 → class-count classifier with batch normalization, dropout and Mish. The default froze the first ten feature blocks.

V2 tapped MobileNetV2 blocks 13 (96 × 14 × 14) and 18 (1280 × 7 × 7). Only the shallow tap received residual refinement. Both the 256-D texture descriptor and 128-D global context vector were computed from the deep map. Texture combined global per-channel means and standard deviations with learned local statistics. The texture vector also passed through a projection and spatial expansion to join the map fusion. Bilinear alignment brought the shallow map down to 7 × 7. The aligned streams passed through 1 × 1 projections to 256 channels. A common spatial/channel-valued sigmoid gate acted on every aligned stream before summation. The merged result passed through another channel gate, then optional CBAM. Pooling the fused map and concatenating texture and global context yielded 256 + 256 + 128 = 640 head features. The default native head summed logits from two separately parameterized classifiers. The layer's historical “shared” option copied initial weights into separate parameters.

Consequential limitations include shared fusion weights across streams, texture statistics computed at deep resolution, and an initialization-time tap check that forwarded zeros through training-mode backbone normalization. The historical data preparation also inferred frame bursts and could remove a full output directory. The user directed retirement of both model implementations and their training workflows. Git retains the reference source. There is no notebook in this checkout.

```bash
git show a5e7675:src/hybridseednet/models/hybrid_seed_net.py
git show a5e7675:src/hybridseednet/models/hybrid_seed_net_v2.py
git show a5e7675:src/hybridseednet/models/layers.py
```
