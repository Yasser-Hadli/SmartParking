"""Jeu de démonstration V3 et scénario de soutenance.

    python -m smartparking.demo_v3 construire --images-root <PUCPR>     # crée demo_images/v3/ (une fois)
    python -m smartparking.demo_v3 scenario                             # analyse tout, écrit artifacts/demo_v3/

Choix des images RÉELLES fixé par une règle (pas à vue, et avant tout essai du modèle) : dates Validation,
images complètes hors de toute sélection (jamais vues à l'entraînement ni pendant le choix de la variante) ;
pour chaque catégorie, première image chronologique d'une date pas encore utilisée. L'occupation XML
P001–P100 ne sert qu'à ranger les images dans une catégorie.
Les images DÉGRADÉES sont des transformations synthétiques, nommées comme telles, d'une image réelle.
Source : PKLot (Almeida et al., 2015), licence CC BY 4.0.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from smartparking import dataset_v3 as D
from smartparking.pklot_raw import load_allowed_dates

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo_images" / "v3"
OUT = ROOT / "artifacts" / "demo_v3"

CATEGORIES = (   # (fichier, libellé, filtre sur la ligne de images_train_valid.csv)
    ("01_presque_vide", "Parking presque vide (matin)", lambda r: 7 <= int(r["heure"]) <= 9 and float(r["taux_occupation"]) < 10),
    ("02_partiel", "Parking partiellement occupé (midi)", lambda r: 9 <= int(r["heure"]) <= 16 and 40 <= float(r["taux_occupation"]) <= 65),
    ("03_charge", "Parking chargé", lambda r: float(r["taux_occupation"]) >= 85),
    ("04_pluie", "Temps pluvieux", lambda r: r["meteo"] == "Rainy" and float(r["taux_occupation"]) >= 30),
    ("05_soir", "Fin de journée (lumière faible)", lambda r: int(r["heure"]) >= 18),
)


def pick_real_images() -> list[tuple[str, str, dict]]:
    sel = {r["image"] for r in csv.DictReader(open(ROOT / "annotations/v3/selection_valid.csv", encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(ROOT / "annotations/v3/images_train_valid.csv", encoding="utf-8"))
            if r["split"] == "valid" and r["image"] not in sel and r["sans_etat"] == "0"]
    rows.sort(key=lambda r: r["image"])
    used, out = set(), []
    for name, label, cond in CATEGORIES:
        r = next(r for r in rows if cond(r) and r["date"] not in used)
        used.add(r["date"])
        out.append((name, label, r))
    return out


def _shift_rotate(img, dx=40, dy=25, angle=3.0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += (dx, dy)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


SYNTHETIC = (   # (fichier, libellé, source, transformation)
    ("06_export_640x640", "Même scène, export carré 640×640 (résolution réduite)", "02_partiel",
     lambda im: cv2.resize(im, (640, 640), interpolation=cv2.INTER_AREA)),
    ("07_flou_synthetique", "Image floue (flou gaussien σ = 6, synthétique)", "02_partiel",
     lambda im: cv2.GaussianBlur(im, (0, 0), 6)),
    ("08_sombre_synthetique", "Image très sombre (luminosité × 0,15, synthétique)", "02_partiel",
     lambda im: np.clip(im.astype(np.float32) * 0.15, 0, 255).astype(np.uint8)),
    ("09_camera_deplacee_synthetique", "Caméra déplacée (40 px, 25 px, 3°, synthétique)", "02_partiel", _shift_rotate),
    ("10_autre_vue_synthetique", "Autre vue (zoom ×2 sur une partie, synthétique)", "02_partiel",
     lambda im: cv2.resize(im[180:540, 320:960], (1280, 720), interpolation=cv2.INTER_LINEAR)),
    ("11_format_portrait_synthetique", "Format inattendu (recadrage vertical, synthétique)", "02_partiel",
     lambda im: im[:, 400:880]),
)


def build(images_root: Path) -> dict:
    allowed, _ = load_allowed_dates()
    files = D.index_files(images_root, ".jpg", allowed)
    DEMO.mkdir(parents=True, exist_ok=True)
    entries, src = [], {}
    for name, label, r in pick_real_images():
        data = Path(files[r["image"]]).read_bytes()
        path = DEMO / f"{name}_{r['image']}.jpg"
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"{path} existe avec un autre contenu.")
        path.write_bytes(data)
        src[name] = D.read_bgr(path)
        hh, mm = r["image"].split("_")[1:3]
        d = r["date"].split("-")
        entries.append(dict(fichier=path.name, libelle=f"{label} — {d[2]}/{d[1]}/{d[0]} {hh}:{mm}",
                            type="reelle", image_pklot=r["image"], split="valid (hors sélection)", meteo=r["meteo"]))
    for name, label, base, fn in SYNTHETIC:
        path = DEMO / f"{name}.jpg"
        ok, buf = cv2.imencode(".jpg", fn(src[base]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if path.exists() and path.read_bytes() != buf.tobytes():
            raise FileExistsError(f"{path} existe avec un autre contenu.")
        path.write_bytes(buf.tobytes())
        entries.append(dict(fichier=path.name, libelle=label, type="synthetique",
                            source=next(e["fichier"] for e in entries if e["fichier"].startswith(base))))
    meta = dict(description=__doc__.strip(), images=entries)
    (DEMO / "demo.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return meta


def _rss_mb() -> float | None:
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE            # pseudo-handle 64 bits (sinon tronqué)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return None
        return pmc.PeakWorkingSetSize / 2 ** 20
    except Exception:
        return None


def verified_check(res, image_pklot: str, xml_root: Path) -> dict | None:
    """Images RÉELLES seulement (dates Validation, hors sélection) : décisions sur P001–P100 comparées au XML."""
    from smartparking import dataset_v3 as D
    from smartparking.pklot_raw import load_allowed_dates
    allowed, _ = load_allowed_dates()
    xml = D.index_files(Path(xml_root), ".xml", allowed).get(image_pklot)
    if xml is None:
        return None
    places = D.load_places()
    truth = dict(zip([p.place_id for p in places], D.xml_labels(xml, places)))
    ok = err = unc = 0
    erreurs = []
    for p in res.places:
        y = truth.get(p.id)
        if p.fiabilite != "verifiee" or y is None:
            continue
        if p.etat == "incertaine":
            unc += 1
        elif (p.etat == "occupee") == bool(y):
            ok += 1
        else:
            err += 1
            erreurs.append(dict(place=p.id, predit=p.etat, xml="occupee" if y else "libre", score=p.score))
    return dict(correctes=ok, erreurs=err, incertaines=unc, erreurs_detail=erreurs)


def scenario(output: Path = OUT, repeats: int = 3, xml_root: Path | None = None) -> dict:
    from smartparking import pipeline_v3 as P
    from smartparking.app_smartparking import list_demo_images, read_image
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = P.load_model()
    load_s = time.perf_counter() - t0
    rows = []
    for path, label in list_demo_images():
        img = read_image(path)
        times, res = [], None
        for _ in range(repeats):                       # stabilité : résultats identiques à chaque passage
            r = P.analyse(img, model)
            times.append(r.temps_ms["total"])
            if res is not None:
                assert [p.etat for p in r.places] == [p.etat for p in res.places], "analyse non déterministe"
            res = r
        rep = P.report(res, path.name)
        if res.statut == "analysee":
            cv2.imencode(".png", P.render(res, show_ids=True))[1].tofile(str(output / f"{path.stem}_resultat.png"))
            b = res.bilan()
            assert b["toutes"]["total"] == 256 and sum(b["toutes"][e] for e in P.ETATS) == 256
        (output / f"{path.stem}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n",
                                                  encoding="utf-8")
        meta = next((m for m in json.loads((DEMO / "demo.json").read_text(encoding="utf-8"))["images"]
                     if m["fichier"] == path.name), {})
        check = (verified_check(res, meta["image_pklot"], xml_root)
                 if xml_root and res.statut == "analysee" and meta.get("type") == "reelle" else None)
        rows.append(dict(image=path.name, libelle=label, statut=res.statut, etape_refus=res.etape_refus,
                         controle_xml_p001_p100=check,
                         message=res.message if res.statut != "analysee" else "",
                         avertissements=res.avertissements,
                         bilan=res.bilan() if res.statut == "analysee" else None,
                         temps_ms_median=float(np.median(times)), temps_ms=res.temps_ms))
    summary = dict(chargement_modele_s=round(load_s, 2), memoire_pic_mo=_rss_mb(), repetitions=repeats,
                   pid=os.getpid(), images=rows)
    (output / "scenario.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float) + "\n",
                                          encoding="utf-8")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("construire")
    b.add_argument("--images-root", type=Path, required=True)
    s = sub.add_parser("scenario")
    s.add_argument("--sortie", type=Path, default=OUT)
    s.add_argument("--xml-root", type=Path, default=None,
                   help="XML Train/Validation : contrôle des places vérifiées sur les images réelles")
    a = ap.parse_args(argv)
    if a.cmd == "construire":
        print(json.dumps(build(a.images_root), ensure_ascii=False, indent=1))
    else:
        out = scenario(a.sortie, xml_root=a.xml_root)
        for r in out["images"]:
            b_ = r["bilan"]
            print(f"{r['image'][:44]:46s} {r['statut']:9s} " + (
                f"L={b_['toutes']['libre']} O={b_['toutes']['occupee']} I={b_['toutes']['incertaine']} "
                f"NF={b_['non_fiables']}" if b_ else f"refus {r['etape_refus']}: {r['message'][:70]}")
                  + f"  {r['temps_ms_median']:.0f} ms"
                  + (f"  | XML P001–P100 : {r['controle_xml_p001_p100']['correctes']} correctes, "
                     f"{r['controle_xml_p001_p100']['erreurs']} erreurs, {r['controle_xml_p001_p100']['incertaines']} incertaines"
                     if r.get("controle_xml_p001_p100") else ""))
        print("mémoire pic (Mo) :", out["memoire_pic_mo"])


if __name__ == "__main__":
    main()
