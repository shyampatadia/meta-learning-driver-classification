"""CPU-friendly test driver for the autograder.

Loads `X_Y_test100_pairs.pkl` from `test_dir`, optionally averages an ensemble
(`best_model.pt`, `best_model_1.pt`, ...), and prints `Accuracy=<float>` exactly.
"""
import os
import torch
from torch.utils.data import DataLoader

from train import load_data, SiameseDataset
from model import SiameseModel


def _strip_module_prefix(state_dict):
    return {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}


def _list_checkpoints():
    """Resolve checkpoint(s) to load.

    Priority:
    1. $CKPT_PATH (explicit override; comma-separated for ensemble).
    2. $RUN_ID    -> runs/<RUN_ID>/best_model.pt
    3. ./best_model.pt + ./best_model_<n>.pt (autograder-friendly)
    """
    here = os.path.dirname(os.path.realpath(__file__))

    if os.environ.get('CKPT_PATH'):
        paths = [p.strip() for p in os.environ['CKPT_PATH'].split(',') if p.strip()]
        return [p if os.path.isabs(p) else os.path.join(here, p) for p in paths if os.path.isfile(p)]

    if os.environ.get('RUN_ID'):
        p = os.path.join(here, 'runs', os.environ['RUN_ID'], 'best_model.pt')
        if os.path.isfile(p):
            return [p]

    cands = []
    primary = os.path.join(here, 'best_model.pt')
    if os.path.isfile(primary):
        cands.append(primary)
    for i in range(1, 10):
        p = os.path.join(here, f'best_model_{i}.pt')
        if os.path.isfile(p):
            cands.append(p)
    return cands


def _build_model_from_ckpt(ckpt, fallback_feat_dim, device):
    cfg = ckpt.get('cfg', {})
    model = SiameseModel(
        feat_dim=cfg.get('feat_dim', fallback_feat_dim),
        d_model=cfg.get('d_model', 128),
        n_heads=cfg.get('n_heads', 4),
        n_layers=cfg.get('n_layers', 4),
        ff_mult=cfg.get('ff_mult', 4),
        dropout=cfg.get('dropout', 0.1),
        seq_len=cfg.get('seq_len', 100),
        mlp_hidden=cfg.get('mlp_hidden', 256),
    ).to(device)
    sd = _strip_module_prefix(ckpt['state_dict'])
    model.load_state_dict(sd)
    model.eval()
    return model


def test_model(test_dir):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    test_file_pattern = os.path.join(test_dir, "X_Y_test100_pairs.pkl")

    # Load test data
    test_pairs, test_labels = load_data(test_file_pattern)

    ckpt_paths = _list_checkpoints()
    if not ckpt_paths:
        raise FileNotFoundError("no checkpoint found; expected best_model.pt next to test.py")

    models = []
    for p in ckpt_paths:
        ckpt = torch.load(p, map_location=device)
        models.append(_build_model_from_ckpt(ckpt, test_pairs.shape[-1], device))

    ds = SiameseDataset(test_pairs, test_labels, augment=False)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)

    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logit_sum = None
            for m in models:
                logit, _, _ = m(x)
                logit_sum = logit if logit_sum is None else logit_sum + logit
            logit_avg = logit_sum / len(models)
            pred = (logit_avg > 0).float()
            correct += (pred == y).sum().item()
            total += y.numel()

    test_accu = correct / max(total, 1)

    # Print the accuracy in the required format
    print(f"Accuracy={test_accu:.4f}")
