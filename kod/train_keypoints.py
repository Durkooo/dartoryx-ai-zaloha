"""DartOryx: vlastný model bodov na terči (4 kalibračné body + hroty šípok).

Licencia: iba PyTorch + torchvision (BSD-3) → model je náš, dá sa použiť v platenej appke.
(Žiadne Ultralytics/AGPL.) Dáta: DeepDarts (CC BY 4.0, uviesť autorov) + naše fotky z appky.

Princíp (ako CenterNet): sieť pre každú triedu (cal20, cal6, cal3, cal11, tip) nakreslí
„teplotnú mapu“ – vrchol = poloha bodu. Malá a rýchla (MobileNetV3), export do ONNX pre appku.

Vstup: rovnaký priečinok ako z convert_deepdarts.py / export_dataset.py:
    DATA/images/{train,val}/*.jpg, DATA/labels/{train,val}/*.txt  (riadok: trieda x y w h, 0–1)

Colab (GPU):
    !python train_keypoints.py --data /content/dataset_deepdarts --smoke          # rýchla skúška (~1 min)
    !python train_keypoints.py --data /content/dataset_deepdarts --epochs 40 --out "/content/drive/MyDrive/Colab Notebooks/dartoryx/kp"
    pokračovanie po odpojení:  ... --resume ".../kp/last.pt"
    doladenie na našich fotkách: --data /content/dataset --init ".../kp/best.pt" --epochs 30 --lr 3e-4
"""

import argparse
import glob
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

NAMES = ["cal20", "cal6", "cal3", "cal11", "tip"]
NC = len(NAMES)
STRIDE = 4


# ───────────────────────── dáta ─────────────────────────
def read_points(label_path):
    pts = []
    if os.path.exists(label_path):
        for line in open(label_path):
            p = line.split()
            if len(p) >= 3:
                pts.append((int(float(p[0])), float(p[1]), float(p[2])))
    return pts


def augment_look(img):
    """Vzhľad ako z iného terča / mobilu / svetla: farby, šum, JPEG, odlesk, tieň (body sa nemenia).
    Cieľ: model sa nenaučí konkrétnu farbu terča, ale tvar, čísla a drôty → funguje na iných terčoch."""
    S = img.shape[0]
    if random.random() < 0.6:  # iná farba terča: posun odtieňa, sýtosť, občas čiernobielo
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + random.uniform(0, 180)) % 180
        hsv[..., 1] *= 0.0 if random.random() < 0.15 else random.uniform(0.4, 1.6)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if random.random() < 0.2:
        img = img[:, :, np.random.permutation(3)]
    out = img.astype(np.float32)
    out = 255.0 * (out / 255.0) ** random.uniform(0.6, 1.6)  # gama (svetlo)
    out = out * random.uniform(0.6, 1.4) + random.uniform(-30, 30)  # jas / kontrast
    if random.random() < 0.25:  # odlesk (lesklý terč, žiarovka)
        cx, cy, r = random.uniform(0, S), random.uniform(0, S), random.uniform(0.08, 0.35) * S
        yy, xx = np.mgrid[0:S, 0:S]
        out += random.uniform(40, 140) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))[..., None]
    if random.random() < 0.25:  # tieň cez terč (stena, hlava, lampa)
        a = random.uniform(0, math.pi)
        d = (np.mgrid[0:S, 0:S][1] * math.cos(a) + np.mgrid[0:S, 0:S][0] * math.sin(a)) / S
        out *= (1 - random.uniform(0.2, 0.5) * np.clip((d - random.uniform(0.2, 0.8)) * 6, 0, 1))[..., None]
    if CFG["aug"] >= 2:  # iný mobil / kamera: vyváženie bielej, nižšie rozlíšenie, pohyb, neostrosť
        if random.random() < 0.4:
            out *= np.float32([random.uniform(0.8, 1.2) for _ in range(3)])
        if random.random() < 0.3:
            f = random.uniform(0.4, 0.8)
            small = cv2.resize(out, (max(8, int(S * f)), max(8, int(S * f))), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (S, S), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.2:
            k = random.choice((3, 5, 7))
            ker = np.zeros((k, k), np.float32)
            ker[k // 2] = 1.0 / k
            ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1), (k, k))
            out = cv2.filter2D(out, -1, ker / max(ker.sum(), 1e-6))
        elif random.random() < 0.15:
            out = cv2.GaussianBlur(out, (5, 5), 0)
    if random.random() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if random.random() < 0.4:  # slabé svetlo: šum
        out += np.random.normal(0, random.uniform(2, 12), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if random.random() < 0.4:  # kompresia (fotky z chatu, slabší mobil)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, random.randint(30, 90)])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


class DartSet(torch.utils.data.Dataset):
    def __init__(self, root, split, size, train, limit=0, tips_only=False):
        # tips_only: dáta bez kalibračných bodov (napr. Dart Pose v5) – učia sa len hroty.
        self.tips_only = tips_only
        self.images = sorted(glob.glob(f"{root}/images/{split}/*"))
        if limit:
            random.Random(0).shuffle(self.images)
            self.images = self.images[:limit]
        self.root, self.split, self.size, self.train = root, split, size, train
        # Nastavenia ide do procesov načítania (Windows ich spúšťa nanovo → inak by mali predvolené CFG).
        self.cfg = dict(CFG)

    def __len__(self):
        return len(self.images)

    def label_path(self, img):
        base = os.path.splitext(os.path.basename(img))[0]
        return f"{self.root}/labels/{self.split}/{base}.txt"

    def __getitem__(self, i):
        CFG.update(self.cfg)
        img = cv2.imread(self.images[i])
        if img is None:
            img = np.zeros((self.size, self.size, 3), np.uint8)
        h, w = img.shape[:2]
        pts = read_points(self.label_path(self.images[i]))
        xy = np.float32([[x * w, y * h] for _, x, y in pts]).reshape(-1, 2)
        cls = np.int64([c for c, _, _ in pts])
        S = self.size
        # Základ: zmenšiť dlhšiu stranu na S a vycentrovať (letterbox).
        s = S / max(w, h)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[0, 0], [w * s, 0], [w * s, h * s], [0, h * s]]) + [(S - w * s) / 2, (S - h * s) / 2]
        if self.train:
            # Náhodný pohľad z boku (perspektíva), otočenie, zväčšenie, posun – ako rôzne uloženie telefónu.
            c = dst.mean(0)
            ang = math.radians(random.uniform(-25, 25))
            sc = random.uniform(0.75, 1.2)
            R = np.float32([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]) * sc
            dst = (dst - c) @ R.T + c + np.float32([random.uniform(-0.08, 0.08) * S, random.uniform(-0.08, 0.08) * S])
            dst += np.float32(np.random.uniform(-0.12, 0.12, (4, 2)) * S)
        M = cv2.getPerspectiveTransform(src, np.float32(dst))
        out = cv2.warpPerspective(img, M, (S, S), borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        if len(xy):
            xy = cv2.perspectiveTransform(xy[None], M)[0]
        if self.train:
            out = augment_look(out)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < S) & (xy[:, 1] >= 0) & (xy[:, 1] < S) if len(xy) else np.zeros(0, bool)
        xy, cls = xy[inside], cls[inside]
        hm, off, mask = make_targets(xy, cls, S)
        x = torch.from_numpy(out[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
        if CFG["norm"] == "imagenet":
            x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        pts = np.zeros((16, 3), np.float32)  # pre vyhodnotenie (max 16 bodov), trieda -1 = prázdne
        pts[:, 2] = -1
        n = min(len(xy), 16)
        pts[:n, :2], pts[:n, 2] = xy[:n], cls[:n]
        calw = torch.tensor(0.0 if self.tips_only else 1.0)
        return x, torch.from_numpy(hm), torch.from_numpy(off), torch.from_numpy(mask), torch.from_numpy(pts), calw


# Nastavenia cieľov a vstupu (v6–v8 v appke berú vstup RGB 0–1 BEZ ImageNet normalizácie).
CFG = {"norm": "none", "sigma": 2.0, "off3": False, "aug": 1}


IGNORE_TIP = 9


def make_targets(xy, cls, S, sigma=None):
    sigma = CFG["sigma"] if sigma is None else sigma
    G = S // STRIDE
    hm = np.zeros((NC, G, G), np.float32)
    off = np.zeros((2, G, G), np.float32)
    mask = np.zeros((G, G), np.float32)
    ys, xs = np.mgrid[0:G, 0:G]
    for (px, py), c in zip(xy, cls):
        if not 0 <= c < NC:
            continue
        gx, gy = px / STRIDE, py / STRIDE
        ix, iy = min(int(gx), G - 1), min(int(gy), G - 1)
        hm[c] = np.maximum(hm[c], np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sigma**2)))
        hm[c, iy, ix] = 1.0
        if CFG["off3"]:  # posun sa učí v celom okolí 3×3 (každá bunka ukazuje na presný bod)
            for jy in range(max(0, iy - 1), min(G, iy + 2)):
                for jx in range(max(0, ix - 1), min(G, ix + 2)):
                    off[:, jy, jx] = (gx - jx, gy - jy)
                    mask[jy, jx] = 1.0
        else:
            off[:, iy, ix] = (gx - ix, gy - iy)
            mask[iy, ix] = 1.0
    # Trieda 9 = zakrytý hrot (neistý): v okolí 2 buniek sa mapa hrotov neučí ani ako hrot, ani ako pozadie (-1).
    for (px, py), c in zip(xy, cls):
        if c == IGNORE_TIP:
            d2 = (xs - px / STRIDE) ** 2 + (ys - py / STRIDE) ** 2
            hm[4][(d2 <= 2.5**2) & (hm[4] < 1)] = -1.0
    return hm, off, mask


# ───────────────────────── model ─────────────────────────
class KeypointNet(nn.Module):
    """MobileNetV3-Large + malé FPN na 1/4 rozlíšenia + hlavy (teplotné mapy, posun)."""

    def __init__(self, pretrained=True, ch=64):
        super().__init__()
        weights = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        f = torchvision.models.mobilenet_v3_large(weights=weights).features
        self.stages = nn.ModuleList([f[:4], f[4:7], f[7:13], f[13:]])  # 1/4, 1/8, 1/16, 1/32
        with torch.no_grad():
            dims, x = [], torch.zeros(1, 3, 64, 64)
            for st in self.stages:
                x = st(x)
                dims.append(x.shape[1])
        self.lat = nn.ModuleList([nn.Conv2d(d, ch, 1) for d in dims])
        self.smooth = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.hm = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(ch, NC, 1))
        self.off = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(ch, 2, 1))
        self.hm[-1].bias.data.fill_(-2.19)  # počiatočná pravdepodobnosť ~0.1

    def forward(self, x):
        feats = []
        for st in self.stages:
            x = st(x)
            feats.append(x)
        y = self.lat[3](feats[3])
        for i in (2, 1, 0):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="nearest") + self.lat[i](feats[i])
        y = self.smooth(y)
        return self.hm(y), self.off(y)


def focal_loss(logits, gt):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = gt.ge(0).float() - pos  # -1 = neisté miesto (zakrytý hrot) → bez straty
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * p**2 * (1 - gt) ** 4 * neg
    n = pos.sum().clamp(min=1)
    return -(pos_loss.sum() + neg_loss.sum()) / n


def decode(hm_logits, off, thr=0.3, k=12):
    """→ zoznam (trieda, x, y, skóre) v pixeloch vstupu. Kalibrácia: 1 najlepší bod, hroty: všetky nad prahom."""
    hm = torch.sigmoid(hm_logits)
    peak = (hm == F.max_pool2d(hm, 3, 1, 1)).float() * hm
    out = []
    for b in range(hm.shape[0]):
        res = []
        for c in range(NC):
            scores, idx = peak[b, c].flatten().topk(1 if c < 4 else k)
            for s, j in zip(scores.tolist(), idx.tolist()):
                if c < 4 or s >= thr:
                    gy, gx = divmod(j, hm.shape[-1])
                    res.append((c, (gx + off[b, 0, gy, gx].item()) * STRIDE, (gy + off[b, 1, gy, gx].item()) * STRIDE, s))
        out.append(res)
    return out


@torch.no_grad()
def evaluate(model, loader, device, size):
    """Kalibrácia: priemerná chyba v % šírky obrázka. Hroty: presnosť/úplnosť do 1,5 % šírky (~5 mm)."""
    model.eval()
    cal_err, tp, fp, fn = [], 0, 0, 0
    radius = 0.015 * size
    for x, _, _, _, pts, _ in loader:
        hm, off = model(x.to(device))
        for res, gt in zip(decode(hm, off), pts.numpy()):
            gt = gt[gt[:, 2] >= 0]
            for c in range(4):
                g = gt[gt[:, 2] == c]
                p = [r for r in res if r[0] == c]
                if len(g) and p:
                    cal_err.append(math.hypot(p[0][1] - g[0, 0], p[0][2] - g[0, 1]) / size * 100)
            gtips = [tuple(t[:2]) for t in gt if t[2] == 4]
            ptips = [r for r in res if r[0] == 4]
            used = set()
            for r in ptips:
                best = min(
                    ((math.hypot(r[1] - g[0], r[2] - g[1]), j) for j, g in enumerate(gtips) if j not in used),
                    default=(1e9, -1),
                )
                if best[0] <= radius:
                    tp += 1
                    used.add(best[1])
                else:
                    fp += 1
            fn += len(gtips) - len(used)
    model.train()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "cal_err_%": float(np.mean(cal_err)) if cal_err else float("nan"),
        "tip_precision": prec,
        "tip_recall": rec,
        "tip_f1": 2 * prec * rec / max(1e-9, prec + rec),
    }


def export_onnx(model, path, size):
    model.eval().cpu()

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            hm, off = self.m(x)
            return torch.sigmoid(hm), off

    kw = dict(input_names=["image"], output_names=["heatmap", "offset"], opset_version=17)
    try:
        torch.onnx.export(Wrap(model), torch.zeros(1, 3, size, size), path, dynamo=False, **kw)
    except Exception as e:  # novšie PyTorch: len nový exportér (potrebuje onnxscript)
        print("ONNX (starý exportér) zlyhal:", e, "→ skúšam nový")
        torch.onnx.export(Wrap(model), torch.zeros(1, 3, size, size), path, **kw)


# ───────────────────────── tréning ─────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="/content/kp")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", default="", help="last.pt – pokračovať po odpojení")
    ap.add_argument("--init", default="", help="best.pt – doladenie na nových dátach")
    ap.add_argument("--extra", default="", help="ďalšie dáta (napr. vlastné fotky z bočného uhla) – rovnaký formát")
    ap.add_argument("--extra-repeat", type=int, default=20, help="koľkokrát zopakovať --extra v epoche (je ich málo)")
    ap.add_argument("--tips", default="", help="dáta len s hrotmi (bez kalibrácie), napr. Dart Pose v5")
    ap.add_argument("--tips-repeat", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--norm", choices=["none", "imagenet"], default="none", help="vstup modelu: none = RGB 0–1 (v6–v8 v appke), imagenet = starší")
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--off3", action="store_true", help="posun v okolí 3×3 (v8)")
    ap.add_argument("--keep-init", action="store_true", help="s --init: uloží sa len epocha lepšia ako pôvodný model (nikdy horší)")
    ap.add_argument("--smoke", action="store_true", help="rýchla skúška na 64 fotkách")
    args = ap.parse_args()
    CFG.update(norm=args.norm, sigma=args.sigma, off3=args.off3)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("zariadenie:", device)

    limit = 64 if args.smoke else 0
    train = DartSet(args.data, "train", args.size, True, limit)
    val = DartSet(args.data, "val", args.size, False, 32 if args.smoke else 0)
    extra_val = None
    if args.extra:
        # Vlastné fotky: opakované v epoche (inak by ich prebilo 14 000 fotiek DeepDarts),
        # zvlášť kontrola na nich — tá rozhoduje o najlepšom modeli.
        mine = DartSet(args.extra, "train", args.size, True)
        train = torch.utils.data.ConcatDataset([train] + [mine] * max(1, args.extra_repeat))
        extra_val = DartSet(args.extra, "val", args.size, False)
        print(f"vlastné fotky: tréning {len(mine)} (×{args.extra_repeat}), kontrola {len(extra_val)}")
    if args.tips:
        tips_ds = DartSet(args.tips, "train", args.size, True, tips_only=True)
        train = torch.utils.data.ConcatDataset([train] + [tips_ds] * max(1, args.tips_repeat))
        print(f"fotky len s hrotmi: {len(tips_ds)} (×{args.tips_repeat})")
    print(f"fotky: tréning {len(train)}, kontrola {len(val)}")
    tl = torch.utils.data.DataLoader(train, args.batch, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=True)
    vl = torch.utils.data.DataLoader(val, args.batch, num_workers=args.workers)
    xl = torch.utils.data.DataLoader(extra_val, args.batch, num_workers=args.workers) if extra_val else None

    model = KeypointNet(pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    epochs = 1 if args.smoke else args.epochs
    steps = max(1, epochs * len(tl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    start, best = 0, -1.0
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
        if args.keep_init:
            m = evaluate(model, xl if xl is not None else vl, device, args.size)
            best = m["tip_f1"] - m["cal_err_%"] / 100 if not math.isnan(m["cal_err_%"]) else m["tip_f1"]
            print(f"pôvodný model ({args.init}): hroty presnosť {m['tip_precision']:.3f} úplnosť {m['tip_recall']:.3f} F1 {m['tip_f1']:.3f}", flush=True)
            torch.save({"model": model.state_dict(), "epoch": -1, "best": best, "size": args.size, "names": NAMES}, f"{args.out}/best.pt")
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck.get("best", -1.0)

    for ep in range(start, epochs):
        t0, total = time.time(), 0.0
        for i, (x, hm, off, mask, _, calw) in enumerate(tl):
            x, hm, off, mask = x.to(device), hm.to(device), off.to(device), mask.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                phm, poff = model(x)
            phm, poff = phm.float(), poff.float()
            l_off = (F.l1_loss(poff, off, reduction="none").sum(1) * mask).sum() / mask.sum().clamp(min=1)
            # Kalibračné kanály len pre fotky, ktoré kalibráciu majú; hroty pre všetky.
            cw = calw.to(device)[:, None, None, None]
            loss_cal = focal_loss(phm[:, :4] * cw + (1 - cw) * -20.0, hm[:, :4] * cw)
            loss = loss_cal + focal_loss(phm[:, 4:], hm[:, 4:]) + l_off
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            if i % 50 == 0:
                print(f"  epocha {ep + 1}/{epochs} krok {i}/{len(tl)} strata {loss.item():.3f}", flush=True)
            if args.smoke and i >= 20:
                break
        m = evaluate(model, vl, device, args.size)
        print(
            f"epocha {ep + 1}: strata {total / max(1, len(tl)):.3f} | kalibrácia chyba {m['cal_err_%']:.2f} % | "
            f"hroty presnosť {m['tip_precision']:.3f} úplnosť {m['tip_recall']:.3f} F1 {m['tip_f1']:.3f} | {time.time() - t0:.0f} s",
            flush=True,
        )
        if xl is not None:
            mx = evaluate(model, xl, device, args.size)
            print(
                f"  tvoje fotky: kalibrácia chyba {mx['cal_err_%']:.2f} % | hroty presnosť {mx['tip_precision']:.3f} "
                f"úplnosť {mx['tip_recall']:.3f} F1 {mx['tip_f1']:.3f}",
                flush=True,
            )
            m = mx
        score = m["tip_f1"] - m["cal_err_%"] / 100 if not math.isnan(m["cal_err_%"]) else m["tip_f1"]
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best,
              "size": args.size, "names": NAMES}
        if score > best:
            best = score
            ck["best"] = best
            torch.save(ck, f"{args.out}/best.pt")
            print("  → nový najlepší model uložený (best.pt)")
        torch.save(ck, f"{args.out}/last.pt")

    model.load_state_dict(torch.load(f"{args.out}/best.pt", map_location=device)["model"])
    try:
        export_onnx(model, f"{args.out}/dartoryx_kp.onnx", args.size)
    except Exception as e:
        print("Export ONNX zlyhal (model best.pt je uložený, export spravíme zvlášť):", e)
        return
    print(f"hotovo: {args.out}/dartoryx_kp.onnx (vstup 1×3×{args.size}×{args.size}, výstup heatmap 5 tried + offset)")


if __name__ == "__main__":
    main()
