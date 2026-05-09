"""Training driver for the Siamese trajectory verifier.

Single-GPU usage:
    python main.py train

Multi-GPU (DDP) usage on 2 A30s:
    torchrun --standalone --nproc_per_node=2 main.py train

Hyperparameters live in `_default_cfg()`. Reads the pair pickle from
./X_Y_train400_pairs.pkl by default. Saves the best checkpoint (by validation
accuracy on a held-out split) to ./best_model.pt.
"""
import os
import math
import time
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split

from model import SiameseModel


def _default_cfg():
    return dict(
        pair_path=None,                 # resolved to ./X_Y_train400_pairs.pkl
        ckpt_path='best_model.pt',      # overridden below to runs/<RUN_ID>/best_model.pt
        run_id=os.environ.get('RUN_ID', 'default'),
        runs_root='runs',
        feat_dim=6,
        d_model=128,
        n_heads=4,
        n_layers=4,
        ff_mult=4,
        dropout=0.1,
        mlp_hidden=256,
        seq_len=100,
        batch_size=256,
        epochs=40,
        base_lr=3e-4,
        weight_decay=1e-4,
        warmup_frac=0.05,
        val_frac=0.05,
        seed=42,
        aux_weight=0.3,
        cos_margin=0.3,
        label_smoothing=0.02,
        amp=True,
        num_workers=4,
        grad_clip=1.0,
        wandb_project=os.environ.get('WANDB_PROJECT', 'project4-driver-verify'),
        wandb_entity=os.environ.get('WANDB_ENTITY', None),
        wandb_mode=os.environ.get('WANDB_MODE', 'online'),
    )


_ENV_OVERRIDES = {
    # env var name -> (cfg key, type caster)
    'D_MODEL':         ('d_model', int),
    'N_HEADS':         ('n_heads', int),
    'N_LAYERS':        ('n_layers', int),
    'FF_MULT':         ('ff_mult', int),
    'DROPOUT':         ('dropout', float),
    'MLP_HIDDEN':      ('mlp_hidden', int),
    'BATCH_SIZE':      ('batch_size', int),
    'EPOCHS':          ('epochs', int),
    'LR':              ('base_lr', float),
    'WEIGHT_DECAY':    ('weight_decay', float),
    'WARMUP_FRAC':     ('warmup_frac', float),
    'VAL_FRAC':        ('val_frac', float),
    'SEED':            ('seed', int),
    'AUX_WEIGHT':      ('aux_weight', float),
    'COS_MARGIN':      ('cos_margin', float),
    'LABEL_SMOOTHING': ('label_smoothing', float),
    'NUM_WORKERS':     ('num_workers', int),
    'GRAD_CLIP':       ('grad_clip', float),
    'PAIR_PATH':       ('pair_path', str),
}


def _apply_env_overrides(cfg):
    for env_key, (cfg_key, caster) in _ENV_OVERRIDES.items():
        if env_key in os.environ and os.environ[env_key] != '':
            try:
                cfg[cfg_key] = caster(os.environ[env_key])
            except Exception as e:
                print(f"[train] bad env override {env_key}={os.environ[env_key]}: {e}", flush=True)
    if 'AMP' in os.environ:
        cfg['amp'] = os.environ['AMP'].lower() not in ('0', 'false', 'no')
    return cfg


# ---- DDP helpers ----
def _is_dist():
    return dist.is_available() and dist.is_initialized()


def _rank():
    return dist.get_rank() if _is_dist() else 0


def _is_main():
    return _rank() == 0


def _logp(*a, **k):
    if _is_main():
        print(*a, **k, flush=True)


# ---- Data ----
class SiameseDataset(Dataset):
    def __init__(self, pairs, labels, augment=False, p_drop=0.05, jitter=2):
        self.pairs = pairs
        self.labels = labels
        self.augment = augment
        self.p_drop = p_drop
        self.jitter = jitter

    def __len__(self):
        return len(self.labels)

    def _augment(self, traj):
        rng = np.random.default_rng()
        traj = traj.copy()
        if self.p_drop > 0:
            T = traj.shape[0]
            mask = rng.random(T) < self.p_drop
            if mask.any():
                traj[mask] = -1.0
        if self.jitter > 0:
            shift = int(rng.integers(-self.jitter, self.jitter + 1))
            if shift != 0:
                traj = np.roll(traj, shift, axis=0)
        return traj

    def __getitem__(self, idx):
        x = self.pairs[idx]
        y = float(self.labels[idx])
        if self.augment:
            x = np.stack([self._augment(x[0]), self._augment(x[1])], axis=0)
        else:
            x = np.ascontiguousarray(x)
        return torch.from_numpy(np.ascontiguousarray(x)).float(), torch.tensor(y, dtype=torch.float32)


def load_data(filename):
    """Load a pair pickle. Used by both train.py and test.py."""
    with open(filename, 'rb') as f:
        d = pickle.load(f)
    return d['pairs'], d['labels']


# ---- Schedules / losses ----
def cosine_lr(step, total_steps, base_lr, warmup_steps, min_lr_frac=0.01):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_frac + (1.0 - min_lr_frac) * factor)


def cosine_contrastive_loss(e1, e2, y, margin=0.3):
    """Pull positive pairs together (cos -> 1), push negatives below `margin`.
    e1, e2 are L2-normalized. y in {0, 1}.
    """
    cos = (e1 * e2).sum(-1)
    pos = (1.0 - cos) * y
    neg = F.relu(cos - margin) * (1.0 - y)
    return (pos + neg).mean()


# ---- Eval ----
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    bce = nn.BCEWithLogitsLoss(reduction='sum')
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logit, _, _ = model(x)
        total_loss += bce(logit, y).item()
        pred = (logit > 0).float()
        correct += (pred == y).sum().item()
        total += y.numel()
    return total_loss, correct, total


# ---- Main entry ----
def train_model():
    cfg = _default_cfg()
    cfg = _apply_env_overrides(cfg)
    here = os.path.dirname(os.path.realpath(__file__))
    if cfg['pair_path'] is None:
        cand = [os.path.join(here, 'X_Y_train400_pairs.pkl'),
                os.path.join(here, 'data', 'X_Y_train400_pairs.pkl')]
        for c in cand:
            if os.path.isfile(c):
                cfg['pair_path'] = c
                break
        else:
            cfg['pair_path'] = cand[0]

    # Each run lives under runs/<RUN_ID>/. Keeps every train run's checkpoint
    # on the cluster so they never trample each other.
    run_dir = os.path.join(here, cfg['runs_root'], cfg['run_id'])
    os.makedirs(run_dir, exist_ok=True)
    cfg['ckpt_path'] = os.path.join(run_dir, 'best_model.pt')
    cfg['history_path'] = os.path.join(run_dir, 'train_history.json')
    cfg['cfg_dump_path'] = os.path.join(run_dir, 'config.json')

    use_ddp = 'LOCAL_RANK' in os.environ and torch.cuda.is_available()
    if use_ddp:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        local_rank = 0
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(cfg['seed'] + _rank())
    np.random.seed(cfg['seed'] + _rank())
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    pairs, labels = load_data(cfg['pair_path'])
    if pairs.ndim != 4:
        raise ValueError(f"expected pairs (N,2,T,F); got {pairs.shape}")
    cfg['feat_dim'] = pairs.shape[-1]
    cfg['seq_len'] = pairs.shape[-2]
    _logp(f"[train] pairs={pairs.shape} labels={labels.shape} "
          f"feat_dim={cfg['feat_dim']} pos_frac={float(labels.mean()):.3f}")

    idx = np.arange(len(labels))
    tr_idx, va_idx = train_test_split(
        idx, test_size=cfg['val_frac'], random_state=cfg['seed'], stratify=labels
    )
    tr_ds = SiameseDataset(pairs[tr_idx], labels[tr_idx], augment=True)
    va_ds = SiameseDataset(pairs[va_idx], labels[va_idx], augment=False)

    if use_ddp:
        tr_sampler = DistributedSampler(tr_ds, shuffle=True, drop_last=True)
        va_sampler = DistributedSampler(va_ds, shuffle=False)
    else:
        tr_sampler = None
        va_sampler = None

    tr_loader = DataLoader(
        tr_ds, batch_size=cfg['batch_size'], shuffle=(tr_sampler is None),
        sampler=tr_sampler, num_workers=cfg['num_workers'],
        pin_memory=torch.cuda.is_available(), drop_last=True, persistent_workers=cfg['num_workers'] > 0,
    )
    va_loader = DataLoader(
        va_ds, batch_size=cfg['batch_size'] * 2, shuffle=False,
        sampler=va_sampler, num_workers=cfg['num_workers'],
        pin_memory=torch.cuda.is_available(), persistent_workers=cfg['num_workers'] > 0,
    )

    model = SiameseModel(
        feat_dim=cfg['feat_dim'], d_model=cfg['d_model'], n_heads=cfg['n_heads'],
        n_layers=cfg['n_layers'], ff_mult=cfg['ff_mult'], dropout=cfg['dropout'],
        seq_len=cfg['seq_len'], mlp_hidden=cfg['mlp_hidden'],
    ).to(device)

    if use_ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    base_model = model.module if use_ddp else model

    n_params = sum(p.numel() for p in base_model.parameters())
    _logp(f"[train] model params: {n_params/1e6:.2f}M  device={device}  ddp={use_ddp}")
    _logp(f"[train] run_id={cfg['run_id']}  ckpt={cfg['ckpt_path']}")

    # ---- WANDB (rank 0 only) ----
    wandb_run = None
    if _is_main():
        try:
            import wandb
            wandb_run = wandb.init(
                project=cfg['wandb_project'],
                entity=cfg['wandb_entity'],
                name=cfg['run_id'],
                mode=cfg['wandb_mode'],
                config={**cfg, 'n_params': n_params, 'world_size': dist.get_world_size() if _is_dist() else 1},
                dir=run_dir,
            )
            _logp(f"[train] wandb: {wandb_run.url if wandb_run else '(disabled)'}")
        except Exception as e:
            _logp(f"[train] wandb disabled ({e})")
            wandb_run = None

        # Persist resolved config alongside the checkpoint
        with open(cfg['cfg_dump_path'], 'w') as f:
            json.dump({k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, type(None)))},
                      f, indent=2)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg['base_lr'],
        weight_decay=cfg['weight_decay'], betas=(0.9, 0.95),
    )
    scaler = GradScaler(enabled=cfg['amp'] and torch.cuda.is_available())
    bce = nn.BCEWithLogitsLoss()

    total_steps = cfg['epochs'] * len(tr_loader)
    warmup_steps = max(1, int(total_steps * cfg['warmup_frac']))

    best_val_acc = 0.0
    history = []
    step = 0
    t_start = time.time()

    for epoch in range(cfg['epochs']):
        if use_ddp:
            tr_sampler.set_epoch(epoch)
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_total = 0
        t0 = time.time()
        last_lr = cfg['base_lr']

        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            ls = cfg['label_smoothing']
            y_smooth = y * (1 - ls) + 0.5 * ls

            lr = cosine_lr(step, total_steps, cfg['base_lr'], warmup_steps)
            for g in optimizer.param_groups:
                g['lr'] = lr
            last_lr = lr

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=cfg['amp'] and torch.cuda.is_available()):
                logit, e1, e2 = model(x)
                loss_main = bce(logit, y_smooth)
                loss_aux = cosine_contrastive_loss(e1, e2, y, margin=cfg['cos_margin'])
                loss = loss_main + cfg['aux_weight'] * loss_aux

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                pred = (logit > 0).float()
                ep_correct += (pred == y).sum().item()
                ep_total += y.numel()
                ep_loss += loss.item() * y.numel()
            step += 1

        # Reduce training stats across DDP for honest logs
        if use_ddp:
            t = torch.tensor([ep_loss, ep_correct, ep_total], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            ep_loss, ep_correct, ep_total = t.tolist()
        train_loss = ep_loss / max(ep_total, 1)
        train_acc = ep_correct / max(ep_total, 1)

        v_loss, v_correct, v_total = evaluate(model, va_loader, device)
        if use_ddp:
            t = torch.tensor([v_loss, v_correct, v_total], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            v_loss, v_correct, v_total = t.tolist()
        val_loss = v_loss / max(v_total, 1)
        val_acc = v_correct / max(v_total, 1)

        dt = time.time() - t0
        _logp(f"epoch {epoch+1:02d}/{cfg['epochs']} | lr {last_lr:.2e} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | {dt:.1f}s")
        epoch_record = {
            'epoch': epoch + 1, 'lr': last_lr,
            'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc,
            'epoch_time_s': dt,
        }
        history.append(epoch_record)

        if _is_main() and wandb_run is not None:
            wandb_run.log(epoch_record, step=epoch + 1)

        if _is_main() and val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'state_dict': base_model.state_dict(),
                'cfg': cfg,
                'val_acc': val_acc,
                'epoch': epoch + 1,
            }, cfg['ckpt_path'])
            _logp(f"  -> saved {cfg['ckpt_path']} (val_acc={val_acc:.4f})")
            if wandb_run is not None:
                wandb_run.summary['best_val_acc'] = best_val_acc
                wandb_run.summary['best_epoch'] = epoch + 1

    if _is_main():
        with open(cfg['history_path'], 'w') as f:
            json.dump(history, f, indent=2)
        _logp(f"[train] done. best val_acc={best_val_acc:.4f}  total {(time.time()-t_start)/60:.1f}min")
        _logp(f"[train] artifacts in: {run_dir}")

        if wandb_run is not None:
            try:
                import wandb
                art = wandb.Artifact(f"model-{cfg['run_id']}", type='model',
                                     metadata={'best_val_acc': best_val_acc, 'cfg': cfg})
                if os.path.isfile(cfg['ckpt_path']):
                    art.add_file(cfg['ckpt_path'], name='best_model.pt')
                if os.path.isfile(cfg['history_path']):
                    art.add_file(cfg['history_path'], name='train_history.json')
                if os.path.isfile(cfg['cfg_dump_path']):
                    art.add_file(cfg['cfg_dump_path'], name='config.json')
                wandb_run.log_artifact(art)
            except Exception as e:
                _logp(f"[train] wandb artifact upload failed: {e}")
            wandb_run.finish()

    if use_ddp:
        dist.destroy_process_group()
