# mixup versus ERM: a small, matched CIFAR-10 feasibility test

Experiment type: **feasibility**. Claim NOT supported in this one run.

## Claim and actual measurements

On the frozen CIFAR-10 subset and proposed small CNN protocol, input/label mixup with alpha=1 reduces final-epoch test error relative to ERM. This is a restricted feasibility hypothesis derived from the paper's CIFAR claim, not a reproduction of its reported values.

Primary metric: `error_rate`; n_train=5000, n_test=2000, seed=42.

| Arm | Measured value |
|---|---:|
| ERM alpha=0 | 0.334500 |
| mixup alpha=1 | 0.387000 |

Method minus baseline: +0.052500. Classification rates are fractions, not percentages. No statistical significance or multi-seed robustness is established.

Metrics were recomputed by the host from `full/predictions.csv`; no LLM-authored metric values are accepted.

## Paper-reported results (not our measurements)

- PDF page5 Figure3: CIFAR-10 PreAct ResNet-18 test error ERM5.6%, mixup4.2%; these are paper-reported values and are not targets or measured outputs of this run. — `paper:p5`
- PDF page9 Table5: the ablation protocol reports median test error of the last10 epochs, unlike this final-epoch test. — `paper:p9`

## Protocol differences

- Feasibility test rather than reproduction: use 5000/50000 training examples and 2000/10000 test examples.
- Replace PreAct ResNet-18/WideResNet/DenseNet with a proposed small CNN, identical across both arms.
- 20 rather than 200 epochs; initial lr .05 rather than .1, drops at 10/15 rather than 100/150. Retain batch128, momentum.9, decay1e-4 and alpha1.
- One seed (42), no repeated-seed inference. No hyperparameter tuning or validation-based model selection.
- Final-epoch evaluation only; not the last-ten-epoch median specified in Table 5. Figure 3 checkpoint aggregation is not explicitly resolved here.
- Local Windows, current installed PyTorch and RTX4050 instead of historical Python3.6/Linux and TeslaP100. Official code is inspected, not executed or copied wholesale.

## Extraction and provenance

| Category | Origin | Finding | Evidence / rationale |
|---|---|---|---|
| technology | paper | CIFAR experiments use PyTorch. | `paper:p5` |
| technology | repo | Official README requests Python 3.6, macOS/Linux, PyTorch and NVIDIA GPU/NCCL; train.py uses legacy Variable and loss.data[0] APIs. | `repo:README.md`, `repo:train.py` |
| dataset | paper | CIFAR-10 and CIFAR-100, training set for fitting and test set for evaluation. | `paper:p5`, `paper:p5` |
| model | paper | PreAct ResNet-18, WideResNet-28-10 and DenseNet-BC-190; no dropout. | `paper:p5`, `paper:p5` |
| model | repo | train.py defaults to ResNet18 (do not silently equate this with the paper's PreAct ResNet-18). | `repo:train.py` |
| baseline | paper | Empirical risk minimization (unmixed training inputs and labels). | `paper:p2` |
| metric | paper | CIFAR test classification error, reported as percent. Figure 3 gives PreAct ResNet-18 ERM 5.6 and mixup 4.2. Table 5 explicitly uses median test errors over the last 10 epochs. | `paper:p5`, `paper:p9` |
| hardware | paper | One NVIDIA Tesla P100 for CIFAR experiments. | `paper:p5` |
| method | paper | Convex combinations of raw examples and one-hot labels; symmetric Beta(alpha,alpha), CIFAR alpha=1. Uniform random within-batch pairing is described. | `paper:p3`, `paper:p5`, `paper:p3` |
| method | repo | Loss is lambda*CE(pred,y_a)+(1-lambda)*CE(pred,y_b); alpha default 1, SGD momentum .9 and weight decay 1e-4. | `repo:train.py`, `repo:train.py` |
| model | proposal | Small CNN: Conv3x3 3->32, BN/ReLU/MaxPool; Conv 32->64, BN/ReLU/MaxPool; Conv64->128, BN/ReLU/AdaptiveAvgPool(4); Linear2048->128->10; no dropout. | Fits CPU or 6 GB GPU; deliberately not the paper's architecture. |
| dataset | proposal | Balanced 5000 training and 2000 test samples from the official separate partitions, seed 42, frozen IDs; full data cached via torchvision checksum checks. | Session time budget; 500 and 200 examples per class; no split selection using outcomes. |
| hardware | proposal | Detected RTX 4050 Laptop GPU, 6 GB; four CPU threads. CPU path supported. | Use detected local hardware to finish the matched test within 600 seconds. |
| method | proposal | 20 epochs, SGD lr .05/momentum .9/decay .0001; lr *= .1 after epochs 10 and 15; batch 128, alpha1; final epoch only. Same batch ordering, crop/flip draws and initialization in both arms. | Reduce time while retaining an identical training budget and one isolated intervention. |
| metric | proposal | One primary metric: final-epoch error_rate as fraction, independently computed from saved predictions. No hyperparameter search and no best-test checkpoint selection. | Avoid test leakage and clearly distinguish this aggregation from paper ablations. |

Full exact evidence excerpts and all candidate claims: `plan.json`; source text, PDF page numbers, repository paths and hashes: `sources/index.json`.

## Unknown / unverified

- Exact original Figure 3 checkpoint aggregation and seeds are not fully resolved. Resolution: No exact reproduction claim; freeze final epoch and seed42 for this feasibility test.
- Full paper performance, other architectures, multiple-seed uncertainty and generality to other papers are unverified. Resolution: Report only this single measured comparison.
- Official code's default architecture differs from the paper's named PreAct model. Resolution: Keep both statements separate; use an explicitly proposed small CNN.
- Hosted Colab execution was not performed. The notebook embeds this exact experiment; local notebook code is syntax-checked.
- Generality across unrelated papers is not experimentally established; only this demo is end-to-end validated.
- Planning transport for this run: bridge. API transport requires user-provided credentials; the delivered demo used the current LLM session via a file bridge. Independent API inference is not live-validated in this environment.
- Citation existence and protocol consistency are checked mechanically; scientific entailment still requires review.

## Execution and artifacts

Validated on: `Windows-11-10.0.26300-SP0`.
Elapsed experiment time: 31.735 seconds (ingestion/planning/download excluded).

Actual command:
```text
C:\Users\ddemu\AppData\Local\Programs\Python\Python312\python.exe C:\Users\ddemu\paper-to-experiment\artifacts\demo\experiment.py --plan C:\Users\ddemu\paper-to-experiment\artifacts\demo\plan.json --output C:\Users\ddemu\paper-to-experiment\artifacts\demo\full --data-dir C:\Users\ddemu\paper-to-experiment\data
```

Environment:
```json
{
  "python": "3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]",
  "platform": "Windows-11-10.0.26300-SP0",
  "cpu_count": 20,
  "disk_free_bytes": 20274462720,
  "versions": {
    "numpy": "2.5.4",
    "torch": "2.6.0+cu124",
    "torchvision": "0.21.0+cu124",
    "pypdf": "7.2.0",
    "requests": "2.34.2"
  },
  "cuda_available": true,
  "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
  "gpu_memory_bytes": 6438780928
}
```

Seed/config/split: `plan.json`, `full/split.json`. Logs: `full/stdout.log`, `full/stderr.log`, `full/training.jsonl`.
Metrics: `full/metrics.json`. Predictions: `full/predictions.csv`. Training checks: `full/checks.json`.
Agent decisions/tool results: `trace.jsonl`, `bridge/`. Code: `experiment.py`. Replay: `reproduce.ipynb`.

## Negative controls

These invoke the actual pre-execution gate with a damaged plan/source bundle; no experiment process may start.

- missing_seed: BLOCKED — Missing critical setting: seed
- missing_claim_evidence: BLOCKED — Missing critical evidence
- missing_source: BLOCKED — Missing source: paper:p5

This is a deterministic safety gate within the LLM-driven agent; it is not evidence that the LLM alone detects every omission.

## Supplemental local verification

Recorded independently of the scientific result:

```json
{
  "notebook_cpu_smoke": {
    "status": "passed",
    "scope": "embedded notebook setup + CPU smoke + embedded metric validation",
    "full_notebook_loop_executed": false,
    "hosted_colab_executed": false,
    "skipped": [
      "pip installation (dependencies already present)",
      "download (cached checksum-validated dataset)"
    ],
    "device_override": "cpu",
    "command": [
      "C:\\Users\\ddemu\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "experiment.py",
      "--plan",
      "plan.json",
      "--output",
      "C:\\Users\\ddemu\\paper-to-experiment\\artifacts\\notebook_cpu_validation\\smoke",
      "--data-dir",
      "C:\\Users\\ddemu\\paper-to-experiment\\data",
      "--smoke"
    ],
    "exact_experiment_matches_demo": true,
    "code_sha256": "3eadd1d28b4073f7ab0a87ee94f108cb7b74b78ee9a755a5b4457be61ad5594f"
  },
  "dataset_archive": {
    "url": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "bytes": 170498071,
    "md5": "c58f30108f718f92721af3b95e74349a",
    "sha256": "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce",
    "upstream_md5_match": true,
    "acquisition": "torchvision.datasets.CIFAR10(download=True); official archive and individual batch checksums",
    "infrastructure_recovery": "Restored parent-directory ACL inheritance on local downloaded data; first failed smoke retained without plan/code change."
  }
}
```

## Preserved failed attempts

- `failed_smoke_001`: return code 1; RuntimeError: Dataset not found or corrupted. You can use download=True to download it
- `failed_smoke_002`: return code 1; RuntimeError: adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'. You can turn off determinism just for this operation, or you can use the 'warn_only=True' option, if that's acceptable for your application. You can also file an issue at https://github.com/pytorch/pytorch/issues to help us prioritize adding deterministic support for this operation.

No successful test measurement existed before these repairs. Original logs and code/binding hashes are retained; the scientific plan was not retuned.
