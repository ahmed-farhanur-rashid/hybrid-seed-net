# Future experiment decisions

Phase 1 stopped after infrastructure validation. The team must approve the math, novelty review, resource budget, source metadata and research split before any substantive run. The suggested studies below are planning context.

| Question | Comparison | Decision gate |
|---|---|---|
| Baseline feasibility | ResNet18, MobileNetV2, ConvNeXt-Tiny, DeiT-Small, MobileViT-Small | Validate dimensions, gradients and feasible resources at a common input size. Establish comparable tuning budgets. |
| Chromatic and background signal | RGB, grayscale, color-only linear classifier, full frame, foreground, background, crop | Inspect mask failures and align sample IDs. Test the source-category hypothesis on validation. |
| Fine defects | Supported 224 and 384 inputs | Compare small-defect errors, time and memory. Use only encoders that support both resolutions. |
| Supervision | Joint, multi-task, joint plus auxiliary | Hold the encoder, source weights, cohort, seeds and tuning budget fixed. Report head parameter changes. |
| Architecture and ablation | Approved future model, backbone-matched control and specified component removals | Require a separate mathematical design, novelty review and signed-off compute cap. |
| Collection shift | Evidenced wave holdout | Require row-level wave evidence, class support and group feasibility. Discuss the reported eight-sample cell. |
| Data efficiency | Nested training fractions | Preserve the validation/test members and paired seeds. |
| Repeatability and efficiency | Confirmed configs, at least three prespecified seeds | Report paired validation differences, per-class performance, latency and measured memory. Lock selection before authorized test use. |

Classical controls are fixed logistic regression pipelines. Color uses RGB/HSV/Lab channel means and standard deviations. Morphology/texture uses a valid foreground mask, area fraction, bounding-box aspect and occupancy, circularity, grayscale variation and Laplacian variance. The pipeline fits its scaler and estimator on training data only. One working point is implemented. Hyperparameter selection, if later authorized, belongs inside the training/validation protocol. Exported sample IDs allow matched-cohort reanalysis when feature extraction fails.

The optional matrix executor reads explicit entries, seeds, max_runs and max_seconds, validates inputs, rejects duplicate identities and defaults to a preview. Execution requires an approved specification and a separate execution switch. The runner processes one job at a time and checks the deadline before jobs and individual minibatches. An active device operation or checkpoint write can finish after the deadline. An external hard timeout is needed for a strict wall-clock ceiling.

The inherited custom architectures remain accessible through Git. The research target of 95% exact joint accuracy is an aspiration. The engineering smoke runs provide no estimate of performance on the primary data.
