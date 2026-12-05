"""Generated per-paper artifact: matched input-mixup / ERM feasibility test.

Independent modern implementation of the mathematical method in PDF pp.2-3;
official source inspected: facebookresearch/mixup-cifar10/train.py.
This file is demo input/output, not the agent's experiment selection logic.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def weight_hash(model):
    result = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        result.update(key.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def balanced_indices(labels, count, seed):
    labels = np.asarray(labels)
    classes = np.unique(labels)
    assert count % len(classes) == 0
    rng = np.random.default_rng(seed)
    result = np.concatenate([rng.choice(np.flatnonzero(labels == c), count // len(classes), replace=False) for c in classes])
    return rng.permutation(result)


def network(config):
    a, b, c = config['channels']
    return nn.Sequential(
        nn.Conv2d(3, a, 3, padding=1), nn.BatchNorm2d(a), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2),
        # At this fixed 8x8 spatial size, AvgPool2d(2) is exactly AdaptiveAvgPool2d(4),
        # with a deterministic CUDA backward supported by this installed torch build.
        nn.Conv2d(b, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.AvgPool2d(2),
        nn.Flatten(), nn.Linear(c * 16, config['hidden_units']), nn.ReLU(), nn.Linear(config['hidden_units'], 10))


def blend(x, y, permutation, lam):
    return x.mul(lam).add(x[permutation], alpha=1 - lam), y, y[permutation]


def objective(logits, first, second, lam):
    return lam * F.cross_entropy(logits, first) + (1 - lam) * F.cross_entropy(logits, second)


def method_checks():
    generator = torch.Generator().manual_seed(123)
    logits = torch.randn(8, 10, generator=generator, dtype=torch.float64, requires_grad=True)
    inputs = torch.randn(8, 3, 4, 4, generator=generator)
    labels = torch.arange(8)
    perm = torch.arange(7, -1, -1)
    unchanged, ya, yb = blend(inputs, labels, perm, 1.0)
    identity = torch.equal(inputs, unchanged) and torch.equal(labels, ya)
    identity = identity and torch.allclose(objective(logits, ya, yb, 1.0), F.cross_entropy(logits, labels))
    lam = .37
    soft = lam * F.one_hot(labels, 10) + (1 - lam) * F.one_hot(labels[perm], 10)
    independent = -(soft * F.log_softmax(logits, dim=1)).sum(1).mean()
    weighted = objective(logits, labels, labels[perm], lam)
    g1 = torch.autograd.grad(independent, logits, retain_graph=True)[0]
    g2 = torch.autograd.grad(weighted, logits)[0]
    equivalence = torch.allclose(independent, weighted, atol=1e-7) and torch.allclose(g1, g2, atol=1e-7)
    assert identity and equivalence, 'Intervention/measurement smoke checks failed'
    return bool(identity), bool(equivalence)


def augment(images, generator, config, order_digest):
    # Draws are independent of mixup's RNG; both arms receive identical augmentation.
    n = images.shape[0]
    pad = config['crop_padding']
    coords = torch.randint(0, 2 * pad + 1, (n, 2), generator=generator)
    flip = torch.rand(n, generator=generator) < config['horizontal_flip_probability']
    order_digest.update(coords.numpy().tobytes())
    order_digest.update(flip.numpy().tobytes())
    padded = F.pad(images, (pad, pad, pad, pad))
    rows = coords[:, 0, None, None].to(images.device) + torch.arange(32, device=images.device)[None, :, None]
    cols = coords[:, 1, None, None].to(images.device) + torch.arange(32, device=images.device)[None, None, :]
    batch = torch.arange(n, device=images.device)[:, None, None]
    cropped = padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2).contiguous()
    flip = flip.to(images.device)
    cropped[flip] = cropped[flip].flip(-1)
    return cropped


def run(args):
    plan = json.loads(Path(args.plan).read_text(encoding='utf-8'))
    cfg, seed = plan['config'], plan['seed']
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(cfg['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Plan requests CUDA but it is unavailable; explicitly revise device in a new run')
    train = CIFAR10(args.data_dir, train=True, download=False)
    test = CIFAR10(args.data_dir, train=False, download=False)
    train_n = cfg['smoke_train_size'] if args.smoke else plan['split']['train_size']
    test_n = cfg['smoke_test_size'] if args.smoke else plan['split']['test_size']
    train_ids = balanced_indices(train.targets, train_n, seed)
    test_ids = balanced_indices(test.targets, test_n, seed + 1)
    tx, ty = train.data[train_ids], np.asarray(train.targets)[train_ids]
    vx, vy = test.data[test_ids], np.asarray(test.targets)[test_ids]
    assert tx.shape == (train_n, 32, 32, 3) and vx.shape == (test_n, 32, 32, 3)
    assert tx.dtype == np.uint8 and vx.dtype == np.uint8
    assert np.all(np.bincount(ty, minlength=10) == train_n // 10)
    assert np.all(np.bincount(vy, minlength=10) == test_n // 10)
    fingerprint = hashlib.sha256()
    for array in (tx, ty, vx, vy, train_ids, test_ids):
        fingerprint.update(np.ascontiguousarray(array).tobytes())
    split = {'seed': seed, 'train_ids': [f'train:{i}' for i in train_ids],
             'test_ids': [f'test:{i}' for i in test_ids], 'dataset_sha256': fingerprint.hexdigest(),
             'partition': 'official CIFAR-10 train and test partitions; balanced sample without replacement',
             'train_class_counts': np.bincount(ty).tolist(), 'test_class_counts': np.bincount(vy).tolist()}
    dump(output / 'split.json', split)
    x = torch.tensor(tx.transpose(0, 3, 1, 2), device=device, dtype=torch.float32) / 255
    y = torch.tensor(ty, device=device, dtype=torch.long)
    v = torch.tensor(vx.transpose(0, 3, 1, 2), device=device, dtype=torch.float32) / 255
    mean = torch.tensor(cfg['normalization_mean'], device=device)[None, :, None, None]
    std = torch.tensor(cfg['normalization_std'], device=device)[None, :, None, None]
    v = (v - mean) / std
    initial = network(cfg)
    initial_state = copy.deepcopy(initial.state_dict())
    identity, equivalence = method_checks()
    checks = {'finite_loss': True, 'method_identity_test': identity, 'loss_equivalence_test': equivalence,
              'initial_hash': {}, 'final_hash': {}, 'updates': {}, 'batch_order_hash': {}}
    predictions = {}
    epochs = cfg['smoke_epochs'] if args.smoke else cfg['epochs']
    for arm in ('baseline', 'method'):
        start = time.monotonic()
        model = network(cfg).to(device)
        model.load_state_dict(initial_state)
        checks['initial_hash'][arm] = weight_hash(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg['milestones'], gamma=cfg['gamma'])
        order_generator = torch.Generator().manual_seed(seed + 10)
        augment_generator = torch.Generator().manual_seed(seed + 20)
        pair_generator = torch.Generator().manual_seed(seed + 30)
        beta_generator = np.random.default_rng(seed + 40)
        order_digest = hashlib.sha256()
        updates = 0
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(train_n, generator=order_generator)
            total_loss = 0.0
            for indices in order.split(cfg['batch_size']):
                order_digest.update(indices.numpy().tobytes())
                batch_x = augment(x[indices.to(device)], augment_generator, cfg, order_digest)
                batch_x = (batch_x - mean) / std
                batch_y = y[indices.to(device)]
                lam = float(beta_generator.beta(cfg['alpha'], cfg['alpha'])) if arm == 'method' else 1.0
                permutation = torch.randperm(len(indices), generator=pair_generator).to(device)
                mixed, first, second = blend(batch_x, batch_y, permutation, lam)
                optimizer.zero_grad(set_to_none=True)
                logits = model(mixed)
                loss = objective(logits, first, second, lam)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                optimizer.step()
                total_loss += float(loss.detach()) * len(indices)
                updates += 1
            record = {'arm': arm, 'epoch': epoch + 1, 'train_loss': total_loss / train_n,
                      'learning_rate': optimizer.param_groups[0]['lr'], 'updates': updates}
            with (output / 'training.jsonl').open('a', encoding='utf-8') as logfile:
                logfile.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)
            scheduler.step()
        # Test labels and test predictions are never used during training/model selection.
        model.eval()
        with torch.inference_mode():
            prediction = torch.cat([model(batch).argmax(dim=1).cpu() for batch in v.split(cfg['batch_size'])]).numpy()
        assert prediction.shape == (test_n,) and np.all((prediction >= 0) & (prediction < 10))
        predictions[arm] = prediction
        checks['final_hash'][arm] = weight_hash(model)
        checks['updates'][arm] = updates
        checks['batch_order_hash'][arm] = order_digest.hexdigest()
        torch.save({'state_dict': {k: val.cpu() for k, val in model.state_dict().items()}, 'config': cfg,
                    'seed': seed, 'arm': arm, 'epochs': epochs}, output / f'{arm}.pt')
        print(json.dumps({'arm': arm, 'elapsed_seconds': time.monotonic() - start, 'updates': updates}), flush=True)
    assert checks['initial_hash']['baseline'] == checks['initial_hash']['method']
    assert checks['batch_order_hash']['baseline'] == checks['batch_order_hash']['method']
    assert checks['updates']['baseline'] == checks['updates']['method']
    with (output / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'y_true', 'baseline', 'method'])
        for i, label, baseline, method in zip(split['test_ids'], vy, predictions['baseline'], predictions['method']):
            writer.writerow([i, int(label), int(baseline), int(method)])
    dump(output / 'checks.json', checks)
    dump(output / 'worker_environment.json', {'python': sys.version, 'platform': platform.platform(),
         'torch': torch.__version__, 'numpy': np.__version__, 'device': str(device),
         'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
         'threads': torch.get_num_threads(), 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
