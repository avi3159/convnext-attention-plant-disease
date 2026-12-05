"""
ECANeXt attention ablation: one command, several runs, no notebook needed.

Trains ConvNeXt-Tiny with an attention module ('none', 'eca', 'se' or 'cbam') inserted
after the second pointwise linear of every block with 384 or more channels (Stages 3 and 4),
using exactly the protocol of convnext_attention_ablation.ipynb:
20 epochs, AdamW lr 3e-5, weight decay 1e-4, cosine schedule, label smoothing 0.1,
batch 32, AMP fp16, best-validation-accuracy checkpoint, ImageNet-pretrained backbone, nothing frozen.

USAGE (Windows cmd or WSL/Linux terminal, from the folder that holds the ckpts_attn_* folders)
  python run_ablation.py                                   # default queue: none:1, eca:1, none:2, eca:2
  python run_ablation.py --runs eca:3,none:3               # choose variants and seeds
  python run_ablation.py --runs eca:42,none:42 --eval-only # score the September seed-42 checkpoints
  python run_ablation.py --bench                           # params, GFLOPs and latency of all models
  python run_ablation.py --data-dir "D:/Avi/Code/DPC-5/AVI-Dataset_60_20_20"

SAFE TO STOP AND RESTART (power cuts included)
  Just run the same command again. A finished run (results JSON present) is skipped. An
  interrupted run resumes from its last completed epoch; only the epoch in progress is repeated.
  Checkpoints are written atomically, so a power cut during a save cannot corrupt them. Seed 42 uses the September folder names (ckpts_attn_<variant>);
  any other seed writes to ckpts_attn_<variant>_s<seed>, so nothing old is overwritten.

OUTPUTS per run, in ckpts_attn_<variant>[_s<seed>]/
  best_<run>.pth, last_<run>_state.pth (for resuming), train_log.txt,
  <run>_curves.png, <run>_class_report.csv, <run>_test_predictions.csv, <run>_results.json
and one line per run appended to ablation_summary.csv in the current folder.
If dedup_out/leaked_test_images.txt is found, every run also reports metrics on the
leakage-free test subset (test images with no near-duplicate in train or validation).
"""
import argparse, copy, csv, json, os, random, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import timm
from torchvision import transforms, datasets
from sklearn.metrics import classification_report, precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IMG_SIZE = 224
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)
MIN_CHANNELS = 384
ECA_K, REDUCTION = 3, 16
DATA_CANDIDATES = ["/mnt/d/Avi/Code/DPC-5/AVI-Dataset_60_20_20",
                   "D:/Avi/Code/DPC-5/AVI-Dataset_60_20_20",
                   "datasets/AVI-Dataset_60_20_20"]


# ------------------------------------------------------------------ attention modules
class ECA(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.channels = channels
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        nhwc = x.shape[-1] == self.channels
        y = x.mean(dim=(1, 2)) if nhwc else x.mean(dim=(2, 3))
        y = self.sigmoid(self.conv1d(y.unsqueeze(1))).squeeze(1)
        return x * y[:, None, None, :] if nhwc else x * y[:, :, None, None]


class SE(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        nhwc = x.shape[-1] == self.channels
        y = x.mean(dim=(1, 2)) if nhwc else x.mean(dim=(2, 3))
        y = self.sigmoid(self.fc2(self.act(self.fc1(y))))
        return x * y[:, None, None, :] if nhwc else x * y[:, :, None, None]


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channels = channels
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.spatial = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        nhwc = x.shape[-1] == self.channels
        z = x.permute(0, 3, 1, 2) if nhwc else x
        avg = self.fc2(self.act(self.fc1(z.mean(dim=(2, 3)))))
        mx = self.fc2(self.act(self.fc1(z.amax(dim=(2, 3)))))
        z = z * self.sigmoid(avg + mx)[:, :, None, None]
        s = torch.cat([z.mean(dim=1, keepdim=True), z.amax(dim=1, keepdim=True)], dim=1)
        z = z * self.sigmoid(self.spatial(s))
        return z.permute(0, 2, 3, 1) if nhwc else z


MODULES = {'eca': lambda c: ECA(c, k_size=ECA_K),
           'se': lambda c: SE(c, reduction=REDUCTION),
           'cbam': lambda c: CBAM(c, reduction=REDUCTION)}


def _block_tail(block):
    m = getattr(block, "pwconv2", None)
    if isinstance(m, nn.Module):
        return m, "pwconv2"
    mlp = getattr(block, "mlp", None)
    m = getattr(mlp, "fc2", None) if mlp is not None else None
    if isinstance(m, nn.Module):
        return m, "mlp.fc2"
    return None, None


def add_attention(model, kind, log):
    if kind == 'none':
        model._attn_modules = []
        return model, 0
    mods, widths, where = [], [], set()
    for name, blk in model.named_modules():
        tail, attr = _block_tail(blk)
        if tail is None:
            continue
        ch = getattr(tail, "out_features", None) or getattr(tail, "out_channels", None)
        if ch is None or ch < MIN_CHANNELS:
            continue
        att = MODULES[kind](ch).to(next(model.parameters()).device)
        mods.append(att); widths.append(ch); where.add(attr)
        # same submodule name as the notebook, so September checkpoints load strictly
        blk.add_module(f"{kind}_after_{attr.replace('.', '_')}_{ch}", att)
        tail.register_forward_hook(lambda module, inp, out, layer=att: layer(out))
    if not mods:
        raise RuntimeError("no insertion point found (neither pwconv2 nor mlp.fc2); check the timm version")
    added = sum(p.numel() for mm in mods for p in mm.parameters())
    model._attn_modules = mods
    log(f"  {kind}: {len(mods)} modules after {'/'.join(sorted(where))} at widths "
        f"{dict(Counter(widths))}, {added:,} added parameters")
    if kind == 'eca':
        assert added == ECA_K * len(mods), "ECA should add k parameters per module"
    return model, added


def build(kind, num_classes, device, log, pretrained=True):
    model = timm.create_model('convnext_tiny', pretrained=pretrained, num_classes=num_classes)
    model = model.to(device).float()
    model, added = add_attention(model, kind, log)
    return model, added


# ------------------------------------------------------------------ helpers
def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_loaders(data_dir, batch_size, workers, device):
    train_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(IMG_MEAN, IMG_STD)])
    val_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMG_MEAN, IMG_STD)])
    tr = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_tfms)
    va = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=val_tfms)
    te = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=val_tfms)
    assert tr.classes == va.classes == te.classes, "class mismatch between splits"
    kw = dict(num_workers=workers, pin_memory=(device.type == 'cuda'))
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return (tr, va, te,
            DataLoader(tr, batch_size=batch_size, shuffle=True, drop_last=True, **kw),
            DataLoader(va, batch_size=batch_size, shuffle=False, **kw),
            DataLoader(te, batch_size=batch_size, shuffle=False, **kw))


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, amp_dtype):
    model.train(); total = 0; tloss = 0.0; tcorrect = 0
    use_amp = device.type == 'cuda' and amp_dtype is not torch.float32
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).long()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(imgs)
            loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss; rerun with --fp32")
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update()
        bs = imgs.size(0)
        tloss += loss.item() * bs; tcorrect += (logits.argmax(1) == targets).sum().item(); total += bs
    return tloss / total, tcorrect / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval(); total = 0; vloss = 0.0; vcorrect = 0; yt = []; yp = []
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True, dtype=torch.float32)
        targets = targets.to(device, non_blocking=True).long()
        logits = torch.clamp(model(imgs), min=-100, max=100)
        loss = criterion(logits, targets)
        preds = logits.argmax(1); bs = imgs.size(0)
        vloss += loss.item() * bs; vcorrect += (preds == targets).sum().item(); total += bs
        yt.append(targets.cpu().numpy()); yp.append(preds.cpu().numpy())
    return vloss / total, vcorrect / total, np.concatenate(yt), np.concatenate(yp)


def metrics(yt, yp):
    p, r, f, _ = precision_recall_fscore_support(yt, yp, average='macro', zero_division=0)
    return dict(n=int(len(yt)), accuracy=round(100 * float((yt == yp).mean()), 2),
                macro_precision=round(100 * p, 2), macro_recall=round(100 * r, 2), macro_f1=round(100 * f, 2))


def load_leaked(path):
    """Leaked test images, keyed by 'class/filename' so the dataset root does not matter."""
    if not path or not os.path.exists(path):
        return None
    keys = set()
    for line in open(path, encoding='utf-8'):
        parts = line.strip().replace('\\', '/').split('/')
        if len(parts) >= 3 and parts[-3] == 'test':
            keys.add(parts[-2] + '/' + parts[-1])
    return keys


def gflops(model, device):
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    try:
        from fvcore.nn import FlopCountAnalysis
        fa = FlopCountAnalysis(model, x); fa.unsupported_ops_warnings(False); fa.uncalled_modules_warnings(False)
        return round(fa.total() / 1e9, 2)
    except Exception:
        pass
    try:
        from thop import profile
        macs, _ = profile(copy.deepcopy(model), inputs=(x,), verbose=False)
        return round(macs / 1e9, 2)
    except Exception:
        pass
    try:   # built into PyTorch 2.1+; counts 2 FLOPs per multiply-add, halved to match the GMAC convention
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        return round(fc.get_total_flops() / 2e9, 2)
    except Exception:
        return None


@torch.no_grad()
def latency(model, device, batch=1, warmup=20, iters=100):
    model.eval(); x = torch.randn(batch, 3, IMG_SIZE, IMG_SIZE, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / iters
    return round(1000 * dt / batch, 3), round(batch / dt, 1)      # ms per image, images per second


def save_atomic(obj, path):
    tmp = str(path) + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)          # the old file stays valid until the new one is complete


def append_summary(row, path='ablation_summary.csv'):
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


# ------------------------------------------------------------------ one run
def run_one(kind, seed, args, device, data):
    tr_ds, va_ds, te_ds, tr_ld, va_ld, te_ld = data
    sfx = "" if seed == 42 else f"_s{seed}"
    run = f"convnext_{kind}{sfx}"
    out = Path(args.out_root) / f"ckpts_attn_{kind}{sfx}"
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / f"{run}_results.json"
    logf = open(out / 'train_log.txt', 'a', encoding='utf-8')

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + '\n'); logf.flush()

    if res_path.exists() and not args.eval_only:
        log(f"{run}: results already exist, skipping ({res_path})")
        return json.load(open(res_path))

    log(f"===== {run}  (attention={kind}, seed={seed}) =====")
    seed_all(seed)
    num_classes = len(tr_ds.classes)
    model, added = build(kind, num_classes, device, log, pretrained=not args.eval_only)
    n_par = sum(p.numel() for p in model.parameters())
    best_path = out / f"best_{run}.pth"
    state_path = out / f"last_{run}_state.pth"
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    amp_dtype = torch.float32 if args.fp32 else torch.float16

    if not args.eval_only:
        opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = CosineAnnealingLR(opt, T_max=args.epochs)
        scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and amp_dtype is torch.float16))
        start, best_acc, best_epoch, hist = 1, 0.0, 0, []
        if state_path.exists():
            st = torch.load(state_path, map_location=device, weights_only=False)
            model.load_state_dict(st['model']); opt.load_state_dict(st['opt'])
            sched.load_state_dict(st['sched']); scaler.load_state_dict(st['scaler'])
            start, best_acc, best_epoch, hist = st['epoch'] + 1, st['best_acc'], st['best_epoch'], st['hist']
            # map_location moves every tensor to the GPU, but RNG states must be CPU ByteTensors
            try:
                torch.set_rng_state(st['rng_cpu'].cpu().to(torch.uint8))
                np.random.set_state(st['rng_np']); random.setstate(st['rng_py'])
                if device.type == 'cuda' and st.get('rng_cuda') is not None:
                    torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in st['rng_cuda']])
            except Exception as e:
                log(f"note: random-number state not restored ({e!r}); training continues normally")
            log(f"resuming after epoch {st['epoch']} (best val acc {best_acc:.4f} at epoch {best_epoch})")
        for epoch in range(start, args.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = train_one_epoch(model, tr_ld, opt, scaler, criterion, device, amp_dtype)
            vl_loss, vl_acc, _, _ = evaluate(model, va_ld, criterion, device)
            sched.step()
            hist.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=vl_loss, val_acc=vl_acc))
            if vl_acc > best_acc:
                best_acc, best_epoch = vl_acc, epoch
                save_atomic(model.state_dict(), best_path)
            save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), epoch=epoch, best_acc=best_acc, best_epoch=best_epoch,
                            hist=hist, rng_cpu=torch.get_rng_state(), rng_np=np.random.get_state(),
                            rng_py=random.getstate(),
                            rng_cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None),
                       state_path)
            mins = (time.time() - t0) / 60
            log(f"[{epoch}/{args.epochs}] train_loss={tr_loss:.4f} val_loss={vl_loss:.4f} "
                f"train_acc={tr_acc:.4f} val_acc={vl_acc:.4f} (best {best_acc:.4f} @ {best_epoch}) "
                f"{mins:.1f} min/epoch, about {mins * (args.epochs - epoch) / 60:.1f} h left in this run")
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        e = [h['epoch'] for h in hist]
        ax[0].plot(e, [h['train_acc'] for h in hist], label='train'); ax[0].plot(e, [h['val_acc'] for h in hist], label='val')
        ax[1].plot(e, [h['train_loss'] for h in hist], label='train'); ax[1].plot(e, [h['val_loss'] for h in hist], label='val')
        ax[0].set_title('accuracy'); ax[1].set_title('loss')
        for a in ax:
            a.set_xlabel('epoch'); a.legend()
        fig.tight_layout(); fig.savefig(out / f"{run}_curves.png", dpi=150); plt.close(fig)
    else:
        hist, best_epoch = [], None

    if not best_path.exists():
        raise FileNotFoundError(f"no checkpoint at {best_path}")
    model.load_state_dict(torch.load(best_path, map_location=device), strict=True)
    log(f"loaded best checkpoint {best_path}")

    _, _, yt, yp = evaluate(model, te_ld, nn.CrossEntropyLoss(), device)
    rep = classification_report(yt, yp, target_names=te_ds.classes, output_dict=True, zero_division=0)
    with open(out / f"{run}_class_report.csv", 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['class', 'precision', 'recall', 'f1-score', 'support'])
        for k, v in rep.items():
            if isinstance(v, dict):
                w.writerow([k, v['precision'], v['recall'], v['f1-score'], v['support']])
    paths = [s[0] for s in te_ds.samples]
    with open(out / f"{run}_test_predictions.csv", 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['path', 'true', 'pred'])
        for pth, a, b in zip(paths, yt, yp):
            w.writerow([pth, te_ds.classes[a], te_ds.classes[b]])

    full = metrics(yt, yp)
    clean = None
    leaked = load_leaked(args.leaked)
    if leaked is not None:
        keys = [Path(p).parent.name + '/' + Path(p).name for p in paths]
        mask = np.array([k not in leaked for k in keys])
        clean = metrics(yt[mask], yp[mask])
        clean['excluded'] = int((~mask).sum())

    g = gflops(model, device)
    ms1, _ = latency(model, device, batch=1)
    _, ips = latency(model, device, batch=args.batch_size)
    res = dict(run=run, attention=kind, seed=seed, params_M=round(n_par / 1e6, 3), added_params=added,
               gflops=g, latency_ms_per_image_bs1=ms1, throughput_img_s_bs32=ips,
               best_val_acc=round(100 * max([h['val_acc'] for h in hist]), 2) if hist else None,
               best_epoch=best_epoch, test=full, test_clean=clean,
               gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
               torch=torch.__version__, timm=timm.__version__)
    json.dump(res, open(res_path, 'w'), indent=2)
    log("TABLE ROW  " + json.dumps(res))
    append_summary(dict(run=run, attention=kind, seed=seed, params_M=res['params_M'], added=added, gflops=g,
                        ms_per_img=ms1, img_per_s=ips, best_epoch=best_epoch,
                        acc=full['accuracy'], P=full['macro_precision'], R=full['macro_recall'], F1=full['macro_f1'],
                        clean_n=clean['n'] if clean else '', clean_acc=clean['accuracy'] if clean else '',
                        clean_F1=clean['macro_f1'] if clean else ''))
    logf.close()
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return res


# ------------------------------------------------------------------ benchmark of all models
def bench(device, num_classes=120):
    import torchvision
    rows = []
    def add(name, model):
        model = model.to(device).float().eval()
        n = sum(p.numel() for p in model.parameters())
        ms, _ = latency(model, device, 1); _, ips = latency(model, device, 32)
        rows.append(dict(model=name, params_M=round(n / 1e6, 2), gflops=gflops(model, device),
                         ms_per_img_bs1=ms, img_per_s_bs32=ips))
        print(rows[-1], flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    quiet = lambda m: None
    add('AlexNet', torchvision.models.alexnet(num_classes=num_classes))
    add('VGG19', timm.create_model('vgg19', pretrained=False, num_classes=num_classes))
    add('DenseNet121', timm.create_model('densenet121', pretrained=False, num_classes=num_classes))
    add('EfficientViT-B2', timm.create_model('efficientvit_b2', pretrained=False, num_classes=num_classes))
    for k in ('none', 'eca', 'se', 'cbam'):
        m, _ = build(k, num_classes, device, print, pretrained=False)
        add('ConvNeXt-Tiny' if k == 'none' else f'ConvNeXt-Tiny + {k.upper()}', m)
    with open('efficiency_benchmark.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('saved efficiency_benchmark.csv  (GPU:',
          torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu', ')')


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default='none:1,eca:1,none:2,eca:2',
                    help='comma-separated variant:seed pairs; variants none, eca, se, cbam')
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--out-root', default='.')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--leaked', default='dedup_out/leaked_test_images.txt')
    ap.add_argument('--fp32', action='store_true', help='train without mixed precision')
    ap.add_argument('--eval-only', action='store_true', help='only test existing best checkpoints')
    ap.add_argument('--bench', action='store_true', help='efficiency table for all models, no training')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('PyTorch', torch.__version__, '| timm', timm.__version__, '| device', device,
          torch.cuda.get_device_name(0) if device.type == 'cuda' else '')
    if device.type != 'cuda':
        print('WARNING: no GPU found; training will be extremely slow.')
    if args.bench:
        bench(device); return

    data_dir = args.data_dir or next((d for d in DATA_CANDIDATES if os.path.isdir(d)), None)
    if not data_dir or not os.path.isdir(os.path.join(data_dir, 'train')):
        sys.exit('dataset not found; pass --data-dir pointing at the folder with train/ val/ test/')
    print('data:', data_dir)
    if load_leaked(args.leaked) is None:
        print(f'note: {args.leaked} not found, so no leakage-free metrics will be computed')

    runs = []
    for item in args.runs.split(','):
        kind, seed = item.strip().split(':')
        assert kind in ('none', 'eca', 'se', 'cbam'), kind
        runs.append((kind, int(seed)))

    data = make_loaders(data_dir, args.batch_size, args.workers, device)
    print(f"classes {len(data[0].classes)} | train {len(data[0])} | val {len(data[1])} | test {len(data[2])}")
    for kind, seed in runs:
        try:
            run_one(kind, seed, args, device, data)
        except Exception as e:
            print(f"!!! run {kind}:{seed} failed: {e!r}. Moving to the next run.", flush=True)
    print('all runs finished; see ablation_summary.csv')


if __name__ == '__main__':
    main()
