"""Train DpSSeg and the comparison models on the fixed TGS split."""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, get_worker_info

from dpseg.data import TGSDataset
from dpseg.evaluate import load_gt, resize_prob
from dpseg.losses import foreground_dice_loss
from dpseg.metrics import image_tiou
from dpseg.model import build_model


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def seed_training_worker(_worker_id):
    get_worker_info().dataset.rng = np.random.default_rng(torch.initial_seed())


def save_checkpoint(state, destination):
    temporary = destination + ".tmp"
    torch.save(state, temporary)
    os.replace(temporary, destination)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("TGS_DATA", "data/tgs"))
    p.add_argument("--out", default=os.environ.get("TGS_OUT", "runs/final"))
    p.add_argument("--split", default=os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                     "splits", "split_3200_800_k5.json"))
    p.add_argument("--tag", required=True, help="Run name")
    p.add_argument("--subset", type=int, default=None, help="Size of the nested training subset")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--schedule-epochs", type=int, default=None)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--aux-weights", default="0.1,0.1,0.2,0.6",
                   help="Comma-separated auxiliary weights from coarse to fine. Use 0 to disable.")
    p.add_argument("--loss", default="ce_dice", choices=["ce_dice"])
    p.add_argument("--gated-context", action="store_true", help="Enable gated pyramid pooling")
    # Keep the metadata fields used by the original checkpoints and run validators.
    p.set_defaults(fold=None, detail_fusion=False, pyramid_context=False, slim_decoder=False,
                   corrected_eval=False, init_checkpoint=None, lovasz_weight=0.0, no_scse=False)
    p.add_argument("--resumable", action="store_true", default=True,
                   help="Save training state after each epoch and resume the same run when present")
    p.add_argument("--eval-subset", type=int, default=None, help="Limit validation IDs for smoke runs")
    p.add_argument("--final-only", action="store_true", default=True,
                   help="Validate the final epoch using predictions at the mask resolution")
    p.add_argument("--select", default="fixed", choices=["fixed"])
    p.add_argument("--no-fusion", action="store_true")
    p.add_argument("--no-aux", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--arch", default="dpseg", choices=["dpseg", "unet", "pspnet", "deeplabv3plus"],
                   help="Model architecture")
    p.add_argument("--encoder", default="resnet34")
    args = p.parse_args()
    if args.epochs < 1 or (args.schedule_epochs is not None and args.schedule_epochs < args.epochs):
        p.error("--schedule-epochs must be at least --epochs, and --epochs must be positive")
    if args.gated_context and args.arch != "dpseg":
        p.error("--gated-context requires DpSSeg")
    return args


def load_split(path):
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def pick_ids(split, args):
    train_ids = list(split["train_ids"])
    if args.subset is not None:
        if not 1 <= args.subset <= len(train_ids):
            raise ValueError("Training subset size is outside the fixed training split.")
        # The same permutation gives nested subsets at each training size.
        order = np.random.default_rng(split["seed"]).permutation(len(train_ids))
        train_ids = [train_ids[i] for i in order[:args.subset]]
    return train_ids, split["val_ids"]


@torch.no_grad()
def evaluate(model, loader, device, thr=0.5, original_size=False):
    model.eval()
    tious, ious = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=original_size and device.type == "cuda"):
            out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        if original_size:
            probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            ids = loader.dataset.ids[len(tious):len(tious) + len(probs)]
            gt = [load_gt(loader.dataset.mask_dir, image_id) for image_id in ids]
            pred = [resize_prob(prob, (mask.shape[1], mask.shape[0])) > thr
                    for prob, mask in zip(probs, gt)]
        else:
            pred = (torch.sigmoid(logits[:, 1]) > thr).cpu().numpy()
            gt = y.numpy()
        for p, g in zip(pred, gt):
            t, i = image_tiou(p, g)
            tious.append(t)
            ious.append(i)
    return float(np.mean(tious)), float(np.mean(ious))


def main():
    args = parse_args()
    set_seed(args.seed)
    run_dir = os.path.join(args.out, "runs", args.tag)
    os.makedirs(run_dir, exist_ok=True)

    split = load_split(args.split)
    train_ids, select_ids = pick_ids(split, args)
    if args.eval_subset is not None:
        select_ids = select_ids[:args.eval_subset]
    if len(train_ids) < args.bs or not select_ids or set(train_ids).intersection(select_ids):
        raise ValueError("Training and validation must be nonempty and disjoint.")
    latest_path = os.path.join(run_dir, "latest.pth")
    best_path = os.path.join(run_dir, "best.pth")
    resume = None
    if args.resumable and os.path.isfile(latest_path):
        resume = torch.load(latest_path, map_location="cpu", weights_only=True)
        saved_args = {"pyramid_context": False, "slim_decoder": False, "gated_context": False,
                      **resume["checkpoint"]["args"]}
        if saved_args != vars(args):
            raise ValueError("Existing checkpoint uses different training arguments.")
    config = {**vars(args), "n_train": len(train_ids), "n_select": len(select_ids),
              "select_ids_head": select_ids[:5]}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=1)

    ds_tr = TGSDataset(f"{args.data}/train/images", f"{args.data}/train/masks",
                       train_ids, img_size=args.img_size, train=True, seed=args.seed)
    ds_sel = TGSDataset(f"{args.data}/train/images", f"{args.data}/train/masks",
                        select_ids, img_size=args.img_size, train=False)
    generator = torch.Generator().manual_seed(args.seed) if args.resumable else None
    tr_loader = DataLoader(ds_tr, batch_size=args.bs, shuffle=True,
                           num_workers=args.workers, pin_memory=True, drop_last=True,
                           persistent_workers=args.workers > 0 and not args.resumable,
                           generator=generator,
                           worker_init_fn=seed_training_worker if args.resumable else None)
    original_size = args.corrected_eval or args.final_only
    select_workers = args.workers // 2 if original_size else max(args.workers // 2, 2)
    sel_loader = DataLoader(ds_sel, batch_size=args.bs, shuffle=False,
                            num_workers=select_workers, pin_memory=True,
                            persistent_workers=original_size and select_workers > 0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.resumable and device.type != "cuda":
        raise RuntimeError("CUDA is required for this training protocol.")
    pretrained = not args.no_pretrained and not args.init_checkpoint and resume is None
    cfg = {"pretrained": pretrained if resume is None else resume["checkpoint"]["cfg"]["pretrained"],
           "scse": not args.no_scse, "detail_fusion": args.detail_fusion,
           "fusion": not args.no_fusion, "aux": not args.no_aux,
           "arch": args.arch, "encoder": args.encoder,
           "pyramid_context": args.pyramid_context, "slim_decoder": args.slim_decoder,
           "gated_context": args.gated_context}
    if args.arch == "dpseg":
        model = build_model({**cfg, "pretrained": pretrained}).to(device)
    else:
        from dpseg.model import build_smp
        model = build_smp(args.arch, args.encoder,
                          pretrained=pretrained).to(device)
    if resume is not None:
        model.load_state_dict(resume["checkpoint"]["model"])

    aux_w = [float(v) for v in args.aux_weights.split(",")]
    use_aux = (not args.no_aux) and sum(aux_w) > 0 and len(aux_w) == 4

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.schedule_epochs or args.epochs, eta_min=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ce = torch.nn.CrossEntropyLoss()

    log_path = os.path.join(run_dir, "log.csv")
    header = ["epoch", "lr", "train_loss", "select_tiou", "select_miou", "sec"]
    best, best_epoch, best_miou, start_epoch = -1.0, -1, None, 1
    if args.resumable:
        rows = []
        if resume is not None:
            restored = resume["checkpoint"]
            opt.load_state_dict(resume["optimizer"])
            sched.load_state_dict(resume["scheduler"])
            scaler.load_state_dict(resume["scaler"])
            best, best_epoch, best_miou = resume["best"], resume["best_epoch"], resume["best_miou"]
            start_epoch = restored["epoch"] + 1
            if best_epoch == restored["epoch"]:
                save_checkpoint(restored, best_path)
            if os.path.isfile(log_path):
                with open(log_path, newline="") as previous_log:
                    rows = [row for row in list(csv.reader(previous_log))[1:]
                            if len(row) == len(header) and row[0].isdigit()
                            and int(row[0]) < restored["epoch"]]
            rows.append(resume["log_row"])
        with open(log_path + ".tmp", "w", newline="") as restored_log:
            csv.writer(restored_log).writerows([header, *rows])
        os.replace(log_path + ".tmp", log_path)
        if resume is not None:
            del resume, restored

    new = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="")
    writer = csv.writer(log_f)
    if new:
        writer.writerow(header)

    valid_size = min(ds_tr.aux_size, args.img_size)
    for ep in range(start_epoch, args.epochs + 1):
        if args.resumable:
            epoch_seed = args.seed + ep
            generator.manual_seed(epoch_seed)
            ds_tr.rng = np.random.default_rng(epoch_seed)
            set_seed(epoch_seed)
        model.train()
        t0 = time.time()
        run_loss, n = 0.0, 0
        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(x)
                if isinstance(out, (tuple, list)):
                    main, aux = out[0], out[1]
                else:
                    main, aux = out, []
                loss = ce(main, y)
                if use_aux and aux:
                    aux_loss = sum(w * ce(a, y) for w, a in zip(aux_w, aux)) / max(sum(aux_w), 1e-6)
                    loss = loss + aux_loss
            loss = loss + 0.5 * foreground_dice_loss(
                main[:, :, :valid_size, :valid_size], y[:, :valid_size, :valid_size]
            )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()
            n += 1
        sched.step()

        scored = not args.final_only or ep == args.epochs
        sel_tiou, sel_miou = evaluate(model, sel_loader, device, original_size=original_size) if scored else (None, None)
        sec = time.time() - t0
        lr_now = opt.param_groups[0]["lr"]
        row = [ep, f"{lr_now:.2e}", f"{run_loss/max(n,1):.4f}",
               f"{sel_tiou:.4f}" if scored else "", f"{sel_miou:.4f}" if scored else "", f"{sec:.1f}"]
        improved = scored and sel_tiou > best
        if improved:
            best, best_epoch, best_miou = sel_tiou, ep, sel_miou
        checkpoint = {"model": model.state_dict(), "cfg": cfg, "epoch": ep,
                      "select_tiou": sel_tiou, "args": vars(args)}
        if args.resumable:
            save_checkpoint({"checkpoint": checkpoint, "optimizer": opt.state_dict(),
                             "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                             "best": best, "best_epoch": best_epoch, "best_miou": best_miou,
                             "log_row": row}, latest_path)
        if improved:
            save_checkpoint(checkpoint, best_path)
        writer.writerow(row)
        log_f.flush()
        if not scored or ep == 1 or ep % 5 == 0 or ep == args.epochs:
            score_text = f"tiou {sel_tiou:.4f} " if scored else ""
            print(f"[{args.tag}] ep {ep}/{args.epochs} loss {run_loss/max(n,1):.4f} "
                  f"{score_text}lr {lr_now:.1e} {sec:.0f}s", flush=True)

    log_f.close()
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({"tag": args.tag, "best_select_tiou": best,
                   "best_select_miou": best_miou, "n_select": len(select_ids),
                   "parameters": sum(parameter.numel() for parameter in model.parameters()),
                   "best_epoch": best_epoch, "epochs": args.epochs,
                   "n_train": len(train_ids), "select": args.select}, f, indent=1)
    print(f"[{args.tag}] done. best_select_tiou={best:.4f} @ep{best_epoch}")


if __name__ == "__main__":
    main()
