"""DartOryx: dotrénovanie na viacerých rozlíšeniach naraz (512–832, export aj 960).

Každá dávka má náhodné rozlíšenie zo --sizes; model je plne konvolučný, takže jedny váhy
sa vyexportujú do ONNX pre každé rozlíšenie zvlášť. Skóre = priemer skóre (ako kolo.py)
na rozlíšeniach --eval-sizes; aktualny.pt sa NEPREPISUJE, výsledok ide do modely/ms/.
"""

import argparse
import os
import random
import time

import torch
import torch.nn.functional as F

from kolo import find_sets, score_all
from train_keypoints import CFG, NAMES, KeypointNet, export_onnx, focal_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sizes", default="512,640,768,832")
    ap.add_argument("--eval-sizes", default="512,832")
    ap.add_argument("--export-sizes", default="512,640,768,832,960")
    ap.add_argument("--ver", default="v12", help="názov novej verzie v súboroch .onnx")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--per-set", type=int, default=500)
    ap.add_argument("--max-drop", type=float, default=-1, help="ochrana proti zabúdaniu: epocha sa uloží, len ak žiadny priečinok neklesne o viac (napr. 0.02); -1 = vypnuté")
    ap.add_argument("--aug", type=int, default=1, help="2 = navyše vyváženie bielej, nižšie rozlíšenie, pohyb (iné mobily/terče)")
    ap.add_argument("--workers", type=int, default=0, help="procesy na načítanie fotiek (grafická karta: 4)")
    args = ap.parse_args()
    CFG.update(norm="none", sigma=1.5, off3=True, aug=args.aug)
    torch.set_num_threads(os.cpu_count() or 4)
    print("zariadenie:", "cuda – " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "procesor (pomalé)", flush=True)
    sizes = [int(s) for s in args.sizes.split(",")]
    esz = [int(s) for s in args.eval_sizes.split(",")]
    out = os.path.join(args.root, "modely", "ms")
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    allsz = sorted(set(sizes) | set(esz))
    sets = {s: find_sets(args.root, s) for s in allsz}
    model = KeypointNet(pretrained=False).to(dev)
    model.load_state_dict(torch.load(os.path.join(args.root, "modely", "aktualny.pt"), map_location=dev)["model"])

    def score(tag, detail=None):
        tot, lines = 0.0, []
        for s in esz:
            sc, parts = score_all(model, sets[s], dev, s, args.batch, detail)
            tot += sc
            lines.append(f"  {s}px skóre {sc:.3f}\n" + "\n".join(parts))
        print(f"{tag}: priemerné skóre {tot / len(esz):.3f}\n" + "\n".join(lines), flush=True)
        return tot / len(esz)

    # Tolerancia poklesu na sadu: pri málo kontrolných hrotoch je skóre náhodnejšie (≈ 0,6/√hrotov).
    tol = {x["name"]: max(args.max_drop, 0.6 / max(1, x["nval"]) ** 0.5) for x in sets[esz[0]] if x["nval"]}
    for x in sets[esz[0]]:
        print(f"  {x['name']:<28} tréning {len(x['train']):>5} fotiek  kontrola {x['nval']:>4} hrotov  váha {x['w']}" + (f"  tolerancia {tol[x['name']]:.3f}" if args.max_drop >= 0 and x["name"] in tol else ""), flush=True)
    base_sets = {}
    base = best = score("pôvodný model (aktualny.pt)", base_sets)
    loaders = {}
    for s in sizes:
        tr = [x for x in sets[s] if len(x["train"])]
        ds = torch.utils.data.ConcatDataset([x["train"] for x in tr])
        w = torch.cat([torch.full((len(x["train"]),), x["w"] / len(x["train"])) for x in tr])
        n = int(sum(x["w"] for x in tr) * args.per_set)
        smp = torch.utils.data.WeightedRandomSampler(w, n * args.epochs, replacement=True)
        loaders[s] = iter(torch.utils.data.DataLoader(ds, args.batch, sampler=smp, num_workers=args.workers, drop_last=True, pin_memory=dev == "cuda", persistent_workers=args.workers > 0))
    steps = int(sum(x["w"] for x in sets[sizes[0]]) * args.per_set) // args.batch
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps, pct_start=0.1)
    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        for i in range(steps):
            s = random.choice(sizes)
            x, hm, off, mask, _, calw = next(loaders[s])
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
                phm, poff = model(x.to(dev))
            phm, poff = phm.float(), poff.float()
            hm, off, mask = hm.to(dev), off.to(dev), mask.to(dev)
            l_off = (F.l1_loss(poff, off, reduction="none").sum(1) * mask).sum() / mask.sum().clamp(min=1)
            cw = calw.to(dev)[:, None, None, None]
            loss = focal_loss(phm[:, :4] * cw + (1 - cw) * -20.0, hm[:, :4] * cw) + focal_loss(phm[:, 4:], hm[:, 4:]) + l_off
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if i % 50 == 0:
                print(f"  epocha {ep + 1}/{args.epochs} krok {i}/{steps} {s}px strata {loss.item():.3f}", flush=True)
        cur = {}
        sc = score(f"epocha {ep + 1} ({time.time() - t0:.0f} s)", cur)
        worse = [f"{k} {base_sets[k]:.3f}→{v:.3f}" for k, v in cur.items() if args.max_drop >= 0 and k in base_sets and v < base_sets[k] - tol.get(k, args.max_drop)]
        if worse:
            print("  ✗ zabúda (pokles oproti pôvodnému modelu): " + ", ".join(worse), flush=True)
        if sc > best and not worse:
            best = sc
            torch.save({"model": model.state_dict(), "sizes": sizes, "names": NAMES, "best": best}, os.path.join(out, "ms.pt"))
            print("  → zatiaľ najlepší, uložené ms.pt", flush=True)
    if best == base and args.max_drop >= 0:
        print(f"NEZLEPŠILO SA bez zabúdania ({base:.3f}) – nový model sa nevytvoril, ostáva pôvodný.", flush=True)
        return
    if best == base:
        # Skóre (F1 na val) nemusí zachytiť zlepšenie na tesných hrotoch → posledná epocha sa vyexportuje
        # pod názvom <ver>last a porovná sa zvlášť (eval tesných dvojíc).
        print(f"NEZLEPŠILO SA ({base:.3f}) – exportujem poslednú epochu ako {args.ver}last", flush=True)
        torch.save({"model": model.state_dict(), "sizes": sizes, "names": NAMES, "best": sc}, os.path.join(out, "ms.pt"))
        args.ver += "last"
    model.load_state_dict(torch.load(os.path.join(out, "ms.pt"), map_location=dev)["model"])
    for s in (int(v) for v in args.export_sizes.split(",")):
        export_onnx(model, os.path.join(out, f"dartoryx_kp_{args.ver}_{s}.onnx"), s)
        model.to(dev)
    print(f"HOTOVO: skóre {base:.3f} → {best:.3f}; ONNX v {out}")


if __name__ == "__main__":
    main()
