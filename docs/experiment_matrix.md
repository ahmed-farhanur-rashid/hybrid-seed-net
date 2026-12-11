# Proposed manual experiment matrix

Pending approval. Each row is one training run on the fixed development assignments. Confirmation repeats predefined configurations on development with two additional seeds. Holdout evaluation requires separate authorization.

| Run | Stage | Encoder | Readout | Input | Pixels | Seed | Additional override |
|---:|---|---|---|---|---:|---:|---|
| 1 | representation | convnext_dino | A0 | uncropped | 384 | 42 | — |
| 2 | representation | convnext_dino | A0 | uncropped | 512 | 42 | — |
| 3 | representation | convnext_dino | A0 | cropped | 384 | 42 | — |
| 4 | representation | convnext_dino | A0 | cropped | 512 | 42 | — |
| 5 | representation | convnext_dino | A0 | segmented | 384 | 42 | — |
| 6 | representation | convnext_dino | A0 | segmented | 512 | 42 | — |
| 7 | backbones | convnext_v2 | A0 | uncropped | 384 | 42 | — |
| 8 | backbones | convnext_v2 | A0 | cropped | 384 | 42 | — |
| 9 | backbones | convnext_v2 | A0 | segmented | 384 | 42 | — |
| 10 | backbones | swinv2_base | A0 | uncropped | 384 | 42 | — |
| 11 | backbones | swinv2_base | A0 | cropped | 384 | 42 | — |
| 12 | backbones | swinv2_base | A0 | segmented | 384 | 42 | — |
| 13 | backbones | maxvit_base | A0 | uncropped | 384 | 42 | — |
| 14 | backbones | maxvit_base | A0 | cropped | 384 | 42 | — |
| 15 | backbones | maxvit_base | A0 | segmented | 384 | 42 | — |
| 16 | backbones | convnext_v2 | A0 | segmented | 512 | 42 | — |
| 17 | evidence | convnext_dino | A1 | segmented | 384 | 42 | — |
| 18 | evidence | convnext_dino | A2 | segmented | 384 | 42 | — |
| 19 | evidence | convnext_dino | A3 | segmented | 384 | 42 | — |
| 20 | evidence | convnext_dino | A4 | segmented | 384 | 42 | — |
| 21 | evidence | convnext_dino | A5 | segmented | 384 | 42 | — |
| 22 | evidence | convnext_dino | A6 | segmented | 384 | 42 | — |
| 23 | evidence | convnext_dino | A5 | segmented | 512 | 42 | — |
| 24 | evidence | convnext_dino | A6 | segmented | 512 | 42 | — |
| 25 | evidence | convnext_dino | A6 | uncropped | 384 | 42 | — |
| 26 | evidence | convnext_dino | A6 | cropped | 384 | 42 | — |
| 27 | evidence | convnext_dino | A6 | cropped | 384 | 42 | data.background_descriptors=true |
| 28 | evidence | convnext_dino | A6 | segmented | 384 | 42 | model.remove=[D] |
| 29 | evidence | convnext_dino | A6 | segmented | 384 | 42 | model.remove=[M] |
| 30 | evidence | convnext_dino | A6 | segmented | 384 | 42 | model.remove=[P] |
| 31 | confirmation | convnext_dino | A0 | segmented | 384 | 43 | — |
| 32 | confirmation | convnext_dino | A0 | segmented | 384 | 44 | — |
| 33 | confirmation | convnext_dino | A5 | segmented | 384 | 43 | — |
| 34 | confirmation | convnext_dino | A5 | segmented | 384 | 44 | — |
| 35 | confirmation | convnext_dino | A6 | segmented | 384 | 43 | — |
| 36 | confirmation | convnext_dino | A6 | segmented | 384 | 44 | — |
| 37 | confirmation | convnext_v2 | A0 | segmented | 384 | 43 | — |
| 38 | confirmation | convnext_v2 | A0 | segmented | 384 | 44 | — |

## Shared protocol and decision points

Rows 1–6 measure framing and resolution with the same global-pooling encoder. Rows 7–16 cover a modern CNN, hierarchical vision transformer and hybrid convolution/attention encoder, with a targeted second-resolution CNN check. Rows 17–30 isolate the existing SEEDRA readouts, their region and color streams, the resolution effect on A5/A6, and the value of relative photometry on the same crop. Rows 31–38 repeat four predefined seed-42 runs with two additional seeds. They use the development split. A5 gives the concatenation control for the A6 attention readout. A0 uses the encoder's native global pooling with the same binary task heads. D, M and P denote the deviation, regional moment and photometry streams. [Architecture and variant definitions](architecture.md)

All rows use three equal-weight binary classification losses, full fine-tuning, AdamW, microbatch 4 and eight-step accumulation. The backbone/head learning rates are 0.00005 and 0.0005, with 7.5% warmup, cosine decay, weight decay 0.03 and gradient clipping at 1. Maximum duration is 20 epochs with validation patience 6. Selection uses development validation macro-F1 across all joint classes with the recorded accuracy and epoch tie-breaks. Seeds are explicit per row. Only row 27 enables background descriptors. The effective batch and pinned weights are part of the experiment identity. Actual memory use at 512 and full-run elapsed times await manual measurements.

Approve the configuration and storage budget before execution. Each stage has a separate manual launch command. Review validation reports and mask-failure outcomes between stages. Changes to approved settings generate distinct experiment identities. [Machine-readable matrix](../configs/experiments/staged.yaml) · [Shared settings](../configs/experiments/native.yaml) · [Manual commands](preprocessing.md)
