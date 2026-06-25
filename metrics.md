# Results

## Baseline Model (MobileNetV2)

| Metric | Score |
|---|---|
| Accuracy | 92.4% |
| Precision | 91.8% |
| Recall | 90.6% |
| F1-Score | 91.2% |

Recall is highlighted as a key metric for this use case — correctly flagging depression cases is more critical than overall accuracy in a mental health screening context.

## Optimized (Quantized) Model

| Metric | Baseline | Optimized |
|---|---|---|
| Model Size | 12.3 MB | 3.1 MB |
| Inference Time | 130 ms/sample | 48 ms/sample |
| Accuracy | 92.4% | Marginally lower |

Quantization (32-bit float → 8-bit integer) substantially reduced model size (~4x) and inference latency (~2.7x faster), enabling near real-time on-device classification on Android hardware, at a small accuracy cost.

## EEG Waveform Examples

See `docs/EIS_Report.pdf` (Figures 4.1 and 4.2) for example EEG waveform plots comparing a healthy subject (H_S4) against a subject with Major Depressive Disorder (MDD_S1).
