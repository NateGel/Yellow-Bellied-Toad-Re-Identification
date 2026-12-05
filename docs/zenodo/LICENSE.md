# Licence

This record is released under the **Creative Commons Attribution-NonCommercial 4.0
International licence (CC BY-NC 4.0)**, https://creativecommons.org/licenses/by-nc/4.0/.

## Upstream weights

- `megadescriptor-l384_*.pt` are fine-tuned from MegaDescriptor-L-384
  (https://huggingface.co/BVRA/MegaDescriptor-L-384, revision 33b3c6f4ee0c),
  released under CC BY-NC 4.0. These files must not be used commercially.
- `dinov2b_*.pt` and `dual-branch_ft.pt` are fine-tuned from DINOv2 ViT-B/14
  (https://github.com/facebookresearch/dinov2, timm `vit_base_patch14_dinov2.lvd142m`),
  released under the Apache License 2.0
  (https://www.apache.org/licenses/LICENSE-2.0). The Apache 2.0 terms continue to
  apply to the original DINOv2 weights contained in these derivatives.

The software used to train and evaluate the models is in the GitHub repository
linked in `README.md`.
