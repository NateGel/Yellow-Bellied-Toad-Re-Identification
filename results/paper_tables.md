### Validation (2023)

| Model | Rank-1 | Rank-5 | Rank-10 | mAP | EER | Note |
|---|---:|---:|---:|---:|---:|---|
| DINOv2 + ArcFace, RGB | 84.1 | 90.1 | 91.2 | 90.0 | 19.3 | mean of 3 seeds |
| DINOv2 + ArcFace, Mask | 94.5 | 97.0 | 97.6 | 96.5 | 6.5 | mean of 3 seeds |
| Dual-branch (frozen) | 92.2 | 94.9 | 96.9 | 95.4 | 8.3 | single run |
| Dual-branch (fine-tuned) | 92.9 | 95.7 | 96.9 | 95.9 | 8.3 | single run |
| MegaDescriptor, RGB | 36.5 | 53.7 | 61.2 | 65.9 | 38.6 | frozen, deterministic |
| MegaDescriptor, Mask | 55.3 | 72.5 | 79.2 | 72.0 | 36.3 | frozen, deterministic |
| MegaDescriptor + ArcFace, RGB | 62.2 | 74.5 | 78.7 | 78.1 | 29.6 | mean of 3 seeds |
| MegaDescriptor + ArcFace, Mask | 81.3 | 88.5 | 90.5 | 87.7 | 22.7 | mean of 3 seeds |

### Test (2024)

| Model | Rank-1 | Rank-5 | Rank-10 | mAP | EER | Note |
|---|---:|---:|---:|---:|---:|---|
| DINOv2 + ArcFace, RGB | 65.8 | 77.0 | 79.6 | 83.1 | 25.5 | mean of 3 seeds |
| DINOv2 + ArcFace, Mask | 84.2 | 91.7 | 92.9 | 92.5 | 14.0 | mean of 3 seeds |
| Dual-branch (frozen) | 77.7 | 85.1 | 87.2 | 91.2 | 16.5 | single run |
| Dual-branch (fine-tuned) | 83.0 | 86.2 | 87.2 | 94.0 | 17.4 | single run |
| MegaDescriptor, RGB | 27.7 | 38.8 | 48.9 | 61.4 | 33.5 | frozen, deterministic |
| MegaDescriptor, Mask | 47.9 | 62.8 | 66.0 | 75.2 | 33.4 | frozen, deterministic |
| MegaDescriptor + ArcFace, RGB | 47.0 | 59.2 | 63.5 | 74.2 | 30.3 | mean of 3 seeds |
| MegaDescriptor + ArcFace, Mask | 65.2 | 74.1 | 77.5 | 84.4 | 27.2 | mean of 3 seeds |
