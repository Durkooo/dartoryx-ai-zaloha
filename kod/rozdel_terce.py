"""DartOryx: rozdelí sadu zápasov podľa terča (hráča), aby mal každý terč v tréningu vlastný podiel
a vlastnú kontrolu (kolo_ms.py meria a stráži každý priečinok zvlášť).

    python kod\\rozdel_terce.py --root . --sada zapasy_2026-12-17 --mapa kod\\terce_2026-12-17.json

Mapa: názov fotky → [priečinok, train|val]. Fotky sa len PRESUNÚ do data\\moje\\<priečinok>;
fotky, ktoré v mape nie sú, ostanú v pôvodnej sade. Opakované spustenie nič nepokazí.
"""

import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sada", required=True)
    ap.add_argument("--mapa", required=True)
    args = ap.parse_args()
    mapa = json.load(open(args.mapa, encoding="utf-8"))
    src = os.path.join(args.root, "data", "moje", args.sada)
    if not os.path.isdir(src):
        print(f"{src} neexistuje – už rozdelené, nič nerobím.")
        return
    n = {}
    for sp in ("train", "val"):
        d = os.path.join(src, "images", sp)
        for f in os.listdir(d) if os.path.isdir(d) else []:
            name = os.path.splitext(f)[0]
            if name not in mapa:
                continue
            folder, tsp = mapa[name]
            for kind, fn in (("images", f), ("labels", name + ".txt")):
                a = os.path.join(src, kind, sp, fn)
                b = os.path.join(args.root, "data", "moje", folder, kind, tsp, fn)
                if os.path.exists(a):
                    os.makedirs(os.path.dirname(b), exist_ok=True)
                    shutil.move(a, b)
            n[(folder, tsp)] = n.get((folder, tsp), 0) + 1
    for (folder, tsp), c in sorted(n.items()):
        print(f"  data\\moje\\{folder}\\{tsp}: {c} fotiek")
    left = sum(len(fs) for _, _, fs in os.walk(os.path.join(src, "images")))
    if left == 0:
        shutil.rmtree(src)
        print(f"pôvodná sada {args.sada} je prázdna – odstránená")
    else:
        print(f"v pôvodnej sade ostalo {left} fotiek (nie sú v mape)")


if __name__ == "__main__":
    main()
