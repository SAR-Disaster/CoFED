# Third-party notices

[README](README.md)

[MIT](LICENSE) covers original DDFlood code; third-party material retains its own terms.

## Feature aggregation

`HarmoSSM/model/necks/fpn.py` cites Guangxing Wang, Gong Cheng, Peicheng Zhou, and Junwei Han, *Cross-Level Attentive Feature Aggregation for Change Detection*, IEEE TCSVT 34(7), 6051–6062, 2024 ([paper](https://doi.org/10.1109/TCSVT.2023.3344092), [CLAFA code](https://github.com/xingronaldo/CLAFA)), [PyConv](https://github.com/iduta/pyconv), and [Context-Gated Convolution](https://github.com/XudongLinthu/context-gated-convolution).

The [PyConv MIT notice](#pyconv-license) is included below. Redistribution permissions for the CLAFA/context-gated portions remain unconfirmed; these portions are excluded from the DDFlood MIT grant.

## External dependencies

| Component | Source and license |
| --- | --- |
| DINOv3 | [Source](https://github.com/facebookresearch/dinov3) · [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) |
| timm / EfficientNet | [Source](https://github.com/huggingface/pytorch-image-models) · [Apache-2.0](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE) |
| MMCV | [Source](https://github.com/open-mmlab/mmcv) · [Apache-2.0](https://github.com/open-mmlab/mmcv/blob/main/LICENSE) |
| Mamba selective scan | [Source](https://github.com/state-spaces/mamba) · [Apache-2.0](https://github.com/state-spaces/mamba/blob/main/LICENSE) |

## PyConv license

```text
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
