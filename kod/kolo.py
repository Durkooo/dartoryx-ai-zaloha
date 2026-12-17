"""DartOryx: ďalšie kolo tréningu – model sa postupne zlepšuje novými fotkami.

Na PC (Windows) stačí:   py kod\\kolo.py
Priečinky (vedľa priečinka kod):
    modely\\aktualny.pt          aktuálny najlepší model (prvýkrát sa vezme best_v2.pt)
    data\\moje\\<názov>\\        tvoje označené fotky (s kalibráciou)        – váha 2
    data\\terc\\<názov>\\        cudzie dáta s kalibráciou (napr. DeepDarts) – váha 1
    data\\hroty\\<názov>\\       dáta len s hrotmi (napr. Dart Pose v5)      – váha 1
Každý priečinok má images/{train,val} a labels/{train,val}.

Kolo: doladí aktuálny model na VŠETKÝCH dátach (každý priečinok rovnako, nezávisle od počtu
fotiek), skóre = vážený priemer F1 hrotov na kontrolných fotkách každého priečinka mínus
chyba kalibrácie. Model sa nahradí, LEN ak je skóre lepšie ako pôvodného modelu na tých
istých dátach → nikdy sa nezhorší. Výsledok: modely\\dartoryx_kp.onnx (ten pošli na Disk).
"""

import argparse
import datetime
import glob
import math
import os
import shutil
import time

import torch
import torch.nn.functional as F

from train_keypoints import CFG, NAMES, DartSet, KeypointNet, evaluate, export_onnx, focal_loss

WEIGHT = {"moje": 2.0, "terc": 1.0, "hroty": 1.0}


def find_sets(root, size):
    sets = []
    for kind in ("moje", "terc", "hroty"):
        for d in sorted(glob.glob(os.path.join(root, "data", kind, "*"))):
            if not os.path.isdir(os.path.join(d, "images", "train")):
                continue
            tips = kind == "hroty"
            tr = DartSet(d, "train", size, True, tips_only=tips)
            va = DartSet(d, "val", size, False, tips_only=tips)
            if len(tr):
                nval = sum(1 for f in glob.glob(os.path.join(d, "labels", "val", "*.txt")) for ln in open(f) if ln.startswith("4 "))
                sets.append({"name": f"{kind}/{os.path.basename(d)}", "w": WEIGHT[kind], "train": tr, "val": va, "nval": nval})
    return sets


def score_all(model, sets, device, size, batch, detail=None):
    """detail: ak je dict, doplní sa skóre každého priečinka (name → skóre) – kontrola zabúdania."""
    parts, wsum, total = [], 0.0, 0.0
    for s in sets:
        if not len(s["val"]):
            continue
        m = evaluate(model, torch.utils.data.DataLoader(s["val"], batch), device, size)
        sc = m["tip_f1"] - (0 if math.isnan(m["cal_err_%"]) else m["cal_err_%"] / 100)
        total += s["w"] * sc
        wsum += s["w"]
        if detail is not None:
            detail[s["name"]] = min(sc, detail.get(s["name"], sc))
        cal = "–" if math.isnan(m["cal_err_%"]) else f"{m['cal_err_%']:.2f} %"
        parts.append(f"    {s['name']:<28} F1 {m['tip_f1']:.3f}  kalibrácia {cal}")
    return (total / wsum if wsum else -1.0), parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--per-set", type=int, default=800, help="fotiek z každého priečinka v epoche")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--holdout", default="", help="časť názvu priečinka (napr. hrac2): ten sa NEtrénuje, len sa na ňom meria, či model funguje na neznámom terči")
    ap.add_argument("--norm", choices=["none", "imagenet"], default="none", help="vstup: none = RGB 0–1 (v6–v8 v appke)")
    ap.add_argument("--sigma", type=float, default=1.5, help="šírka cieľovej teplotnej mapy (v8: užšia než 2.0)")
    ap.add_argument("--no-off3", action="store_true", help="posun len v jednej bunke (staré modely); v8 má 3×3")
    ap.add_argument("--check", action="store_true", help="len zmeraj pôvodný model a skonči (nič sa netrénuje ani neprepisuje)")
    ap.add_argument("--min-f1", type=float, default=0.3, help="ak má pôvodný model nižšie F1 na moje/ dátach, tréning sa zastaví (zlý súbor / vstup)")
    args = ap.parse_args()
    CFG.update(norm=args.norm, sigma=args.sigma, off3=not args.no_off3)
    root = args.root
    models = os.path.join(root, "modely")
    os.makedirs(models, exist_ok=True)
    cur = os.path.join(models, "aktualny.pt")
    if not os.path.exists(cur):
        first = os.path.join(root, "best_v2.pt")
        if not os.path.exists(first):
            raise SystemExit(f"chýba {cur} (alebo {first})")
        shutil.copy(first, cur)
        print("prvé kolo: začínam z best_v2.pt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("zariadenie:", device)
    sets = find_sets(root, args.size)
    if not sets:
        raise SystemExit("v priečinku data nie sú žiadne dáta (data\\moje, data\\terc, data\\hroty)")
    for s in sets:
        s["hold"] = bool(args.holdout) and args.holdout in s["name"]
        if s["hold"]:  # neznámy terč: do kontroly ide všetko, do tréningu nič
            s["val"] = torch.utils.data.ConcatDataset([s["val"], s["train"]])
        print(f"  {s['name']:<28}{' [NEZNÁMY TERČ]' if s['hold'] else ''} tréning {len(s['train']):>6}  kontrola {len(s['val']):>4}  váha {s['w']}")

    model = KeypointNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(cur, map_location=device)["model"])
    base, parts = score_all(model, sets, device, args.size, args.batch)
    print(f"pôvodný model: skóre {base:.3f}")
    print("\n".join(parts))
    mine = [s for s in sets if s["name"].startswith("moje/") and len(s["val"])]
    if mine:
        f1 = sum(evaluate(model, torch.utils.data.DataLoader(s["val"], args.batch), device, args.size)["tip_f1"] for s in mine) / len(mine)
        print(f"F1 hrotov pôvodného modelu na moje/: {f1:.3f}")
        if f1 < args.min_f1:
            raise SystemExit(
                f"ZASTAVENÉ: pôvodný model má F1 {f1:.3f} < {args.min_f1}. Zlý súbor aktualny.pt, alebo zlý vstup (--norm) / sigma. "
                "Tréning by model rozbil. Skontroluj, že aktualny.pt je kp_v8_full.pt a že beží s --norm none."
            )
    if args.check:
        print("--check: hotovo, nič sa nemenilo.")
        return

    # Každý priečinok má v epoche rovnaký podiel (×váha), nezávisle od počtu fotiek.
    tr_sets = [s for s in sets if not s["hold"]]
    train = torch.utils.data.ConcatDataset([s["train"] for s in tr_sets])
    weights = torch.cat([torch.full((len(s["train"]),), s["w"] / len(s["train"])) for s in tr_sets])
    n = int(sum(s["w"] for s in tr_sets) * args.per_set)
    sampler = torch.utils.data.WeightedRandomSampler(weights, n, replacement=True)
    tl = torch.utils.data.DataLoader(train, args.batch, sampler=sampler, num_workers=0, drop_last=True, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best, best_state = base, None
    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        for i, (x, hm, off, mask, _, calw) in enumerate(tl):
            x, hm, off, mask = x.to(device), hm.to(device), off.to(device), mask.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                phm, poff = model(x)
            phm, poff = phm.float(), poff.float()
            l_off = (F.l1_loss(poff, off, reduction="none").sum(1) * mask).sum() / mask.sum().clamp(min=1)
            cw = calw.to(device)[:, None, None, None]
            loss = focal_loss(phm[:, :4] * cw + (1 - cw) * -20.0, hm[:, :4] * cw) + focal_loss(phm[:, 4:], hm[:, 4:]) + l_off
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if i % 50 == 0:
                print(f"  epocha {ep + 1}/{args.epochs} krok {i}/{len(tl)} strata {loss.item():.3f}", flush=True)
        sc, parts = score_all(model, sets, device, args.size, args.batch)
        print(f"epocha {ep + 1}: skóre {sc:.3f} (najlepšie {best:.3f}) | {time.time() - t0:.0f} s")
        print("\n".join(parts))
        if sc > best:
            best = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print("  → zatiaľ najlepší")

    log = os.path.join(models, "historia.txt")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    names = ", ".join(s["name"] for s in sets)
    if best_state is None:
        print(f"\nNEZLEPŠILO SA (pôvodné skóre {base:.3f}) – aktuálny model ostáva. Pridaj viac fotiek.")
        open(log, "a", encoding="utf-8").write(f"{stamp}  bez zmeny  {base:.3f}  [{names}]\n")
        return
    keep = os.path.join(models, f"model_{datetime.datetime.now():%Y%m%d_%H%M}.pt")
    shutil.copy(cur, keep)  # záloha starého
    torch.save({"model": best_state, "size": args.size, "names": NAMES, "best": best}, cur)
    model.load_state_dict(best_state)
    export_onnx(model, os.path.join(models, "dartoryx_kp.onnx"), args.size)
    open(log, "a", encoding="utf-8").write(f"{stamp}  {base:.3f} → {best:.3f}  [{names}]\n")
    print(f"\nZLEPŠENÉ: skóre {base:.3f} → {best:.3f}")
    print(f"nový model: {os.path.join(models, 'dartoryx_kp.onnx')}  (pošli ho na Disk do Colab Notebooks\\dartoryx\\kp_novy)")


if __name__ == "__main__":
    main()
