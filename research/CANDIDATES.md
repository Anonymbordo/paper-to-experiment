# Candidate search and selection

Search conducted in this session on 2026-12-05 (Europe/Istanbul). Three open-access papers were compared before selecting the demo; these are research inputs, not agent routing rules.

| Candidate | PDF | Author/official code | Accessible data | Small-run considerations |
|---|---|---|---|---|
| mixup: Beyond Empirical Risk Minimization (ICLR 2018) | [arXiv](https://arxiv.org/pdf/1710.09412) | [facebookresearch/mixup-cifar10](https://github.com/facebookresearch/mixup-cifar10) | CIFAR-10, CIFAR-100, UCI | Selected: simple input/target intervention, explicit ERM comparison, readily matched training conditions. |
| Improved Regularization of Convolutional Neural Networks with Cutout | [arXiv](https://arxiv.org/pdf/1708.04552) | [uoguelph-mlrg/Cutout](https://github.com/uoguelph-mlrg/Cutout) | CIFAR-10, CIFAR-100, SVHN | Fallback: simple masking intervention; masking size interacts with image size and limited training. |
| Manifold Mixup: Better Representations by Interpolating Hidden States (ICML 2019) | [PMLR PDF](https://proceedings.mlr.press/v97/verma19a/verma19a.pdf) | [vikasverma1077/manifold_mixup](https://github.com/vikasverma1077/manifold_mixup) | CIFAR-10, CIFAR-100, SVHN | More intrusive hidden-layer changes; higher implementation-validation cost for a first demo. |

Data source: [CIFAR author page](https://www.cs.toronto.edu/~kriz/cifar.html). CIFAR-10 has 50,000 training and 10,000 test images, 32x32 RGB, ten classes. The full archive is acquired via torchvision, which checks upstream MD5 values. Only the planned balanced subset is used in the experiment.

Selection rationale is an engineering judgement, not an experimentally measured ranking of these papers. The first candidate was usable; no fallback was needed. All three official repositories and the CIFAR author page were opened during research. The selected paper was downloaded and all PDF pages extracted locally, and its official repository was cloned for file-level evidence.

Official inspected commit: `eaff31ab397a90fbc0a4aac71fb5311144b3608b`.

The original implementation is CC-BY-NC licensed. It is read for evidence, not vendored into the agent package. The generated experiment independently implements the paper's mathematical intervention. Source excerpts are retained in the evidence bundle with origin and commit metadata; those excerpts retain their original attribution/license.
