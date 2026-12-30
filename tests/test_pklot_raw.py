"""Tests de la préparation V3 (smartparking.pklot_raw) — aucun apprentissage, aucune donnée Test."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from smartparking import pklot_raw as pr

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "annotations" / "v3"


def _xml(path: Path, spaces):
    """spaces : liste de (id, occupied ou None, 4 sommets)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = []
    for sid, occ, pts in spaces:
        attr = "" if occ is None else f' occupied="{occ}"'
        pts_xml = "".join(f'<point x="{x}" y="{y}" />' for x, y in pts)
        body.append(f'<space id="{sid}"{attr}><rotatedRect><center x="0" y="0" /><size w="1" h="1" />'
                    f'<angle d="0" /></rotatedRect><contour>{pts_xml}</contour></space>')
    path.write_text(f'<parking id="pucpr">{"".join(body)}</parking>', encoding="utf-8")


SQ = [(100, 100), (140, 100), (140, 180), (100, 180)]
SQ2 = [(300, 100), (340, 100), (340, 180), (300, 180)]


def _manifest(path: Path, rows):
    fields = ["filepath", "label", "split", "capture_date", "original_split", "source_image_id",
              "source_filename", "annotation_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for split, date, src in rows:
            w.writerow(dict(filepath="x.jpg", label=0, split=split, capture_date=date, original_split="train",
                            source_image_id=1, source_filename=src, annotation_id=1,
                            bbox_x=0, bbox_y=0, bbox_w=1, bbox_h=1))


def test_parse_xml_keeps_missing_state_as_none(tmp_path):
    p = tmp_path / "2012-09-12_08_00_00.xml"
    _xml(p, [(1, 0, SQ), (2, 1, SQ2), (3, None, SQ)])
    spaces = {s.xml_id: s for s in pr.parse_xml(p)}
    assert spaces[1].occupied == 0 and spaces[2].occupied == 1
    assert spaces[3].occupied is None          # jamais converti en libre
    assert spaces[1].contour == tuple(SQ)


def test_parse_xml_rejects_unexpected_state(tmp_path):
    p = tmp_path / "2012-09-12_08_00_00.xml"
    _xml(p, [(1, 2, SQ)])
    with pytest.raises(ValueError):
        pr.parse_xml(p)


def test_coordinate_transform_round_trip():
    pts = np.array([[1280, 720], [0, 0], [640, 360]])
    assert np.allclose(pr.to_640(pts), [[640, 640], [0, 0], [320, 320]])
    assert np.allclose(pr.to_1280(pr.to_640(pts)), pts)


def test_allowed_dates_ignore_test_rows(tmp_path):
    m = tmp_path / "manifest.csv"
    _manifest(m, [("train", "2012-09-12", "2012-09-12_08_00_00_jpg.rf.a.jpg"),
                  ("valid", "2012-09-20", "2012-09-20_08_00_00_jpg.rf.b.jpg"),
                  ("test", "2012-09-18", "2012-09-18_08_00_00_jpg.rf.c.jpg"),
                  ("test", "2012-09-12", "irrelevant")])   # ligne test ignorée avant lecture
    dates, sources = pr.load_allowed_dates(m)
    assert dates == {"2012-09-12": "train", "2012-09-20": "valid"}
    assert sources == {"2012-09-12_08_00_00", "2012-09-20_08_00_00"}


def test_allowed_dates_refuse_date_in_two_splits(tmp_path):
    m = tmp_path / "manifest.csv"
    _manifest(m, [("train", "2012-09-12", "a_jpg.rf.x.jpg"), ("valid", "2012-09-12", "b_jpg.rf.y.jpg")])
    with pytest.raises(ValueError):
        pr.load_allowed_dates(m)


def test_index_xml_refuses_dates_outside_train_valid(tmp_path):
    root = tmp_path / "xml"
    _xml(root / "PKLot/PKLot/PUCPR/Sunny/2012-09-12/2012-09-12_08_00_00.xml", [(1, 0, SQ)])
    assert len(pr.index_xml(root, {"2012-09-12": "train"})) == 1
    # date d'un dossier autorisé, mais NOM daté du Test : refus (la date vient du nom)
    _xml(root / "PKLot/PKLot/PUCPR/Sunny/2012-09-12/2012-09-18_08_00_00.xml", [(1, 0, SQ)])
    with pytest.raises(ValueError, match="hors Train/Validation"):
        pr.index_xml(root, {"2012-09-12": "train"})


def test_mapping_is_one_to_one_and_detects_ambiguity():
    boxes = {"P001": (150, 89, 170, 160), "P002": (50, 89, 70, 160)}
    spaces = [pr.Space(7, None, tuple(SQ2)), pr.Space(3, None, tuple(SQ))]   # bbox 640 : SQ -> (50, 88.9, 70, 160)
    rows = {r["place_id"]: r for r in pr.build_mapping(boxes, spaces)}
    assert rows["P001"]["xml_id"] == 7 and rows["P002"]["xml_id"] == 3
    assert rows["P001"]["iou_bbox_640"] > 0.9
    with pytest.raises(ValueError):
        pr.build_mapping({"P001": (50, 89, 70, 160), "P002": (52, 89, 72, 160)},
                         [pr.Space(1, None, tuple(SQ)), pr.Space(2, None, tuple(SQ2))])


def test_fixed_geometry_check(tmp_path):
    a, b = tmp_path / "2012-09-12_08_00_00.xml", tmp_path / "2012-09-12_09_00_00.xml"
    _xml(a, [(1, 0, SQ)])
    _xml(b, [(1, 1, SQ)])
    assert pr.check_fixed_geometry([a, b])[0].contour == tuple(SQ)
    _xml(b, [(1, 1, SQ2)])
    with pytest.raises(ValueError):
        pr.check_fixed_geometry([a, b])


def test_image_table_counts_unknown_separately(tmp_path):
    root = tmp_path / "xml"
    p = root / "PKLot/PKLot/PUCPR/Rainy/2012-09-12/2012-09-12_08_05_00.xml"
    _xml(p, [(1, 0, SQ), (2, 1, SQ2), (3, None, SQ)])
    idx = pr.index_xml(root, {"2012-09-12": "train"})
    row = pr.build_image_table(idx, {"2012-09-12": "train"}, {"2012-09-12_08_05_00"})[0]
    assert (row["libres"], row["occupees"], row["sans_etat"]) == (1, 1, 1)
    assert row["taux_occupation"] == 50.0          # calculé sur les places étiquetées seulement
    assert row["meteo"] == "Rainy" and row["heure"] == 8 and row["dans_manifeste"] == 1


def _table(split="valid", missing=0):
    rows = []
    for h in range(5, 20):
        for mi in (0, 30):
            rate = 50.0 if h != 9 else 25.0
            rows.append(dict(image=f"2012-09-12_{h:02d}_{mi:02d}_00", date="2012-09-12", heure=h, minute=mi,
                             split=split, meteo="Sunny", sans_etat=missing, taux_occupation=rate))
    return rows


def test_selection_is_deterministic_spaced_and_close_to_targets():
    t = _table()
    a = pr.select_split(t, "valid", pr.VALID_TARGETS_H, 0)
    assert a == pr.select_split(list(reversed(t)), "valid", pr.VALID_TARGETS_H, 0)
    minutes = sorted(r["heure"] * 60 + r["minute"] for r in a)
    assert all(b - x >= pr.MIN_SPACING_MIN for x, b in zip(minutes, minutes[1:]))
    for r in a:
        if r["origine"].startswith("cible_"):
            h, m = r["origine"][6:].split("h")
            assert abs(r["heure"] * 60 + r["minute"] - (int(h) * 60 + int(m))) <= pr.MAX_TARGET_DISTANCE_MIN


def test_selection_adds_intermediate_image_and_filters_missing_states():
    t = _table()
    sel = pr.select_split(t, "valid", (6.5,), 0)
    assert [r["origine"] for r in sel] == ["cible_06h30", "intermediaire"]
    assert sel[1]["taux_occupation"] == 25.0
    assert pr.select_split(_table(missing=2), "valid", pr.VALID_TARGETS_H, 0) == []      # Validation : complètes
    assert pr.select_split(_table(split="train", missing=2), "train", pr.TRAIN_TARGETS_H, 4)  # Train : partielles admises


def test_blind_control_draw_is_reproducible_and_has_no_state(tmp_path):
    p = tmp_path / "2012-10-26_13_59_48.xml"
    spaces = [(i, (0 if i % 2 else 1) if i != 5 else None, SQ) for i in range(1, 21)]
    _xml(p, spaces)
    mapping = [dict(place_id=f"P{i:03d}", xml_id=i) for i in range(1, 21)]
    pilot = [dict(image="2012-10-26_13_59_48")]
    a = pr.blind_control_draw(pilot, {"2012-10-26_13_59_48": p}, mapping)
    assert a == pr.blind_control_draw(pilot, {"2012-10-26_13_59_48": p}, mapping)
    assert len(a) == pr.N_CONTROLE and len({r["place_id"] for r in a}) == pr.N_CONTROLE
    assert "P005" not in {r["place_id"] for r in a}          # place sans état exclue du tirage
    assert set(a[0]) == {"image", "ordre", "place_id", "xml_id"}


def test_candidate_geometry_scales_to_1280(tmp_path):
    src = tmp_path / "complet.json"
    src.write_text(json.dumps({"regions": [
        {"id": "P100", "type": "polygon", "points": [[1, 1], [2, 1], [2, 2], [1, 2]]},
        {"id": "P101", "type": "polygon", "points": [[100, 64], [110, 64], [110, 80], [100, 80]]},
        {"id": "P102", "type": "polygon", "points": [[639, 639], [600, 639], [600, 600], [639, 600]]}]}),
        encoding="utf-8")
    geo = pr.candidate_geometry(src)
    assert [r["id"] for r in geo["regions"]] == ["P101", "P102"]
    assert geo["regions"][0]["points"] == [[200, 72], [220, 72], [220, 90], [200, 90]]
    assert max(x for x, _ in geo["regions"][1]["points"]) <= 1279
    assert max(y for _, y in geo["regions"][1]["points"]) <= 719
    assert all(r["statut"] == "candidat" for r in geo["regions"]) and geo["statut"] == "candidat"


def test_module_has_no_learning_code():
    src = Path(pr.__file__).read_text(encoding="utf-8")
    for forbidden in ("sklearn", "joblib", "LinearSVC", ".fit("):
        assert forbidden not in src


# ----------------------------------------------------------------- fichiers générés dans le dépôt
needs_v3 = pytest.mark.skipif(not (V3 / "images_train_valid.csv").exists(), reason="annotations/v3 non générées")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@needs_v3
def test_generated_mapping_covers_p001_p100_once():
    rows = _read(V3 / "correspondance_p001_p100_xml.csv")
    assert sorted(r["place_id"] for r in rows) == [f"P{i:03d}" for i in range(1, 101)]
    assert sorted(int(r["xml_id"]) for r in rows) == list(range(1, 101))
    assert min(float(r["iou_bbox_640"]) for r in rows) >= 0.9
    assert max(float(r["second_iou"]) for r in rows) < 0.3


@needs_v3
def test_generated_tables_contain_no_test_date():
    allowed, _ = pr.load_allowed_dates()
    table = _read(V3 / "images_train_valid.csv")
    assert table and all(r["date"] in allowed and r["split"] == allowed[r["date"]] for r in table)
    images = {r["image"] for r in table}
    for name in ("selection_train.csv", "selection_valid.csv", "pilote/selection_pilote.csv",
                 "pilote/controle_aveugle_tirage.csv"):
        assert {r["image"] for r in _read(V3 / name)} <= images


@needs_v3
def test_generated_selections_respect_rules():
    tr, va = _read(V3 / "selection_train.csv"), _read(V3 / "selection_valid.csv")
    assert all(r["split"] == "train" and int(r["sans_etat"]) <= pr.TRAIN_MAX_MISSING for r in tr)
    assert all(r["split"] == "valid" and int(r["sans_etat"]) == 0 for r in va)
    pilot = _read(V3 / "pilote/selection_pilote.csv")
    assert [r["image"] for r in pilot] == [p[0] for p in pr.PILOT]
    assert pr.REPLACED_PILOT_IMAGE not in {r["image"] for r in pilot}
    assert "2012-10-17_07_29_34" in {r["image"] for r in pilot}
    assert {r["image"] for r in pilot} <= {r["image"] for r in va}
    pr.check_pilot(_read(V3 / "images_train_valid.csv"))


@needs_v3
def test_generated_blind_draw_and_candidates():
    blind = _read(V3 / "pilote/controle_aveugle_tirage.csv")
    assert set(blind[0]) == {"image", "ordre", "place_id", "xml_id"}       # aucun état XML
    per = {}
    for r in blind:
        per.setdefault(r["image"], set()).add(r["place_id"])
    assert len(per) == 10 and all(len(v) == pr.N_CONTROLE for v in per.values())
    geo = json.loads((V3 / "pilote/geometrie_candidates_1280.json").read_text(encoding="utf-8"))
    assert geo["width"] == 1280 and geo["height"] == 720 and geo["statut"] == "candidat"
    ids = [r["id"] for r in geo["regions"]]
    assert len(ids) == len(set(ids)) and all(int(i[1:]) >= 101 for i in ids)
    assert all(len(r["points"]) == 4 and all(0 <= x < 1280 and 0 <= y < 720 for x, y in r["points"])
               for r in geo["regions"])


# ----------------------------------------------------------------- étape 2bis : corrections de sélection
def _row(image, split="train", rate=50.0, missing=0, meteo="Sunny"):
    date, h, mi = pr.parse_stem(image)
    return dict(image=image, date=date, heure=h, minute=mi, split=split, meteo=meteo, sans_etat=missing,
                taux_occupation=rate)


def test_add_rare_places_traces_additions_and_respects_spacing():
    sel = [dict(_row("2012-09-12_08_00_00"), origine="cible_08h00")]
    table = sel + [_row("2012-09-12_18_00_00"), _row("2012-09-12_18_30_00"), _row("2012-09-13_18_00_00"),
                   _row("2012-09-14_19_00_00", split="valid")]
    states = {r["image"]: {"P096": 0, "P099": 0} for r in table}
    states["2012-09-12_18_00_00"] = {"P096": 1, "P099": 1}
    states["2012-09-12_18_30_00"] = {"P096": 1, "P099": None}          # trop proche (30 min) : refusée
    states["2012-09-13_18_00_00"] = {"P096": 1, "P099": 0}
    states["2012-09-14_19_00_00"] = {"P096": 1, "P099": 1}             # Validation : jamais ajoutée
    out = pr.add_rare_places(sel, table, states, need=10)
    added = [r for r in out if r["origine"] == "rare_R5"]
    assert [r["image"] for r in added] == ["2012-09-12_18_00_00", "2012-09-13_18_00_00"]
    assert added[0]["motif"] == "P096 P099" and added[1]["motif"] == "P096"
    assert pr.add_rare_places(sel, table, states, need=0) == sel


def test_drop_too_close_to_pilot_keeps_pilot_images():
    sel = [dict(_row("2012-10-17_07_29_34", "valid"), origine="pilote"),
           dict(_row("2012-10-17_07_59_36", "valid"), origine="cible_08h00"),
           dict(_row("2012-10-17_09_59_00", "valid"), origine="cible_10h00")]
    kept, dropped = pr.drop_too_close_to_pilot(sel)
    assert [r["image"] for r in dropped] == ["2012-10-17_07_59_36"]
    assert [r["image"] for r in kept] == ["2012-10-17_07_29_34", "2012-10-17_09_59_00"]


def test_select_review_images_strata_diversity_and_exclusion():
    table = [_row(f"2012-09-{10 + i:02d}_06_00_00", rate=2.0, meteo=m) for i, m in enumerate(("Sunny", "Cloudy"))]
    table += [_row(f"2012-09-{12 + i:02d}_09_00_00", rate=25.0, meteo="Rainy") for i in range(2)]
    table += [_row(f"2012-09-{14 + i:02d}_12_00_00", rate=90.0) for i in range(3)]
    table += [_row(f"2012-09-{17 + i:02d}_18_00_00", rate=95.0, split="valid") for i in range(2)]
    table += [_row("2012-09-20_06_00_00", rate=1.0, missing=1)]                   # incomplète : exclue
    out = pr.select_review_images(table, excluded={"2012-09-14_12_00_00"})
    assert [r["strate"] for r in out] == ["presque_vide"] * 2 + ["intermediaire"] * 2 + ["charge_midi"] * 2 \
        + ["charge_soir"] * 2
    imgs = {r["image"] for r in out}
    assert "2012-09-14_12_00_00" not in imgs and "2012-09-20_06_00_00" not in imgs
    assert out == pr.select_review_images(list(reversed(table)), excluded={"2012-09-14_12_00_00"})
    with pytest.raises(ValueError):
        pr.select_review_images(table[:2], excluded=set())


def test_archive_never_overwrites(tmp_path):
    for f in pr.ARCHIVED_FILES:
        (tmp_path / f).write_text(f"contenu {f}", encoding="utf-8")
    dest = pr.archive_selections(tmp_path, "initiale")
    assert sorted(p.name for p in dest.iterdir()) == sorted(pr.ARCHIVED_FILES + ("SHA256SUMS",))
    (tmp_path / "selection_train.csv").write_text("nouveau", encoding="utf-8")
    with pytest.raises(FileExistsError):
        pr.archive_selections(tmp_path, "initiale")
    assert (dest / "selection_train.csv").read_text(encoding="utf-8") == "contenu selection_train.csv"
    assert pr.archived_hashes(tmp_path) == {pr._sha256(dest / f) for f in pr.ARCHIVED_FILES}
    with pytest.raises(ValueError):
        pr.archive_selections(tmp_path, "../hors")


@needs_v3
def test_generated_selections_after_corrections():
    tr, va = _read(V3 / "selection_train.csv"), _read(V3 / "selection_valid.csv")
    assert len(tr) == 141 and len(va) == 50
    for sel in (tr, va):
        assert len({r["image"] for r in sel}) == len(sel)                         # aucun doublon
        by_date = {}
        for r in sel:
            by_date.setdefault(r["date"], []).append(int(r["heure"]) * 60 + int(r["minute"]))
        assert all(b - a >= pr.MIN_SPACING_MIN for m in by_date.values() for a, b in zip(sorted(m), sorted(m)[1:]))
    assert not {r["date"] for r in tr} & {r["date"] for r in va}                  # aucune fuite de date
    rare = [r for r in tr if r["origine"] == "rare_R5"]
    assert sorted(r["image"] for r in rare) == sorted([
        "2012-09-14_18_06_32", "2012-10-25_18_28_51", "2012-11-20_18_09_42", "2012-09-17_18_04_20",
        "2012-10-16_18_18_56", "2012-10-25_19_28_54", "2012-09-12_18_12_43", "2012-11-20_19_09_42"])
    assert all(r["motif"] for r in rare) and not any(r["origine"] == "rare_R5" for r in va)
    images = {r["image"] for r in va}
    assert "2012-10-17_07_59_36" not in images and "2012-10-17_07_29_34" in images


@needs_v3
def test_previous_selection_is_archived_unchanged():
    arch = V3 / "historique" / "2026-12-25_selection_initiale_120_51"
    sums = dict(reversed(line.split()) for line in (arch / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    assert all(pr._sha256(arch / f) == h for f, h in sums.items())
    assert len(_read(arch / "selection_train.csv")) == 120 and len(_read(arch / "selection_valid.csv")) == 51


@needs_v3
def test_generated_review_images():
    rows = _read(V3 / "geometrie" / "images_revue.csv")
    allowed, _ = pr.load_allowed_dates()
    assert len(rows) == 8 and len({r["meteo"] for r in rows}) >= 2
    assert all(r["date"] in allowed for r in rows)                                 # aucune date Test
    assert not {r["image"] for r in rows} & ({r["image"] for r in _read(V3 / "selection_valid.csv")}
                                             | {p[0] for p in pr.PILOT})
    assert set(rows[0]) == {"image", "date", "heure", "minute", "split", "meteo", "strate"}  # aucun état
