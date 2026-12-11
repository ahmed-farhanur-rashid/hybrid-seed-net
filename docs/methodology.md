# Computational protocol

The native study uses the [offline preprocessing and manual experiment protocol](preprocessing.md) for color management, input representations, augmentation and classification fallbacks.

Phase two uses fixed development assignments for classical diagnostics and synthetic tensors for neural engineering checks. [Measured results](phase_two.md)

## Task and loss

The vocabulary is the ordered product of license status (licensed, unlicensed), crop (kumra, usta) and quality (good, bad). Each pair has IDs zero and one in the order shown. Joint IDs use the first attribute as the most significant bit. Ordered attribute subsets have their own smaller output space and carry their own label mapping. The original manifest always retains all three labels.

A joint classifier minimizes eight-way cross-entropy for the full task. Official attributes come from decoding the joint argmax. Summing the joint probabilities over a binary attribute's positive classes gives its marginal score. Marginal argmax accuracy is reported separately. A multi-task classifier minimizes the positive-weighted mean of binary cross-entropies, one two-logit head per attribute. The tuple of head argmaxes supplies its joint prediction. Products of binary probabilities are labeled factorized probabilities. A joint-plus-auxiliary classifier adds the configured multiplier times the weighted binary loss to joint CE. Its main head supplies the official prediction. Optional inverse-frequency CE multiplies each sample loss by N/(K × training class count), then averages over samples. The independently configurable balanced sampler draws with replacement from training. Enabling both balancing methods is rejected.

## Input and splitting

The candidate uses EXIF-oriented RGB, embedded ICC conversion to sRGB when available, an aspect-preserving crop and neutral 128 padding. Untagged RGB is assumed to be sRGB. The audited Method B uses the original thumbnail and exact reviewer mask criteria. Photometry uses area resampling after color conversion. The unmasked crop, isolated crop, grayscale isolation and full-frame views use the same geometry within each comparison. Flips transform RGB and all occupancy maps together. The pilot preset uses zero rotation and preserves photometry.

The fixed primary protocol uses the supplied 1,262-image confirmatory assignment. The allocator stratifies the remaining eligible connected components by eight source classes with development seed 20261211. All eligible near pairs and exact families stay within a partition. Cross-wave evaluation requires evidenced row-level waves. Its validation fraction applies directly to the remaining wave.

## Training and measurement

All standard encoders share AdamW, optional cosine decay, norm clipping at 1.0, and validation-only fixed-vocabulary macro-F1 selection. Exact joint accuracy breaks macro-F1 ties, followed by the earliest epoch. Patience counts subsequent epochs without improvement. Epoch loss is the sample mean. A nonfinite loss or gradient aborts the run. CPU is FP32. CUDA BF16 is opt-in and checked at runtime. Epoch-shuffle and worker seeds derive from the configured seed. Workers restart at epoch boundaries. Training opens train and validation image loaders only.

Metrics use fixed class order, zero precision/recall/F1 for undefined class denominators, balanced accuracy over present true classes, macro-F1 for all and present classes, worst present-class recall, coverage, support and confusion matrices. Binary ranking metrics use positive-class probabilities. AUPRC uses average precision. A single-label cohort gets null AUROC and AUPRC. NLL clips probability at 1e−15. The multiclass Brier score sums squared probability errors across classes. Top-label ECE weights occupied bins by frequency, with ten equal bins and confidence one in the final bin. No thresholds or temperatures are fitted on evaluation data.

Comparison pairs sample IDs and ground truth within a common seed, split, task vocabulary, representation, training budget and initialization policy. It reports right-minus-left exact accuracy deltas and sample SD across paired seeds when at least two exist. A 1,000-replicate paired group bootstrap provides conditional accuracy and macro-F1 intervals for a fixed cohort and pair of trained models. Training-seed variability is separate. The report measures forward latency after two warmups over five repeats at the stated batch size, with CUDA synchronization and peak allocated device memory where applicable. Evaluation wall time includes decoding and inference. Portable MAC counts and transformer attribution remain outside the implemented reports.
