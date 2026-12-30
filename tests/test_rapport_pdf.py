"""Tests du générateur du rapport PDF (sans lancer Chrome)."""
import copy
import json

import pytest

from smartparking import rapport_pdf as R


def test_inline_echappe_le_html_et_garde_la_mise_en_forme():
    h = R.inline("**gras** <script> `a<b` [lien](x.md) ligne<br/>suite")
    assert "<strong>gras</strong>" in h
    assert "&lt;script&gt;" in h and "<script>" not in h
    assert "<code>a&lt;b</code>" in h
    assert "lien" in h and "x.md" not in h
    assert "<br/>" in h


def test_liste_qui_suit_un_paragraphe_et_liste_imbriquee():
    h = R.markdown("**Titre** :\n- un\n- deux\n  - sous\n- trois\n\nFin.")
    assert h.count("<ul>") == 2 and h.count("<li>") == 4
    assert "<p><strong>Titre</strong> :</p>" in h
    assert "- un" not in h


def test_liste_numerotee_avec_ligne_de_continuation():
    h = R.markdown("3. début\n   suite\n4. autre")
    assert '<ol start="3">' in h and "début suite" in h


def test_tableau_cellules_et_nombres():
    h = R.tableau(["| A | B |", "|---|---:|", "| x | 99,73 % |"])
    assert h.count("<th>") == 2
    assert '<td class="num">99,73 %</td>' in h


def test_mermaid_chemin_principal_et_refus():
    h = R.mermaid("flowchart LR\n A[Image] --> B{Format}\n B -- non --> R1[Refus]\n B -- oui --> C[Fin]")
    assert "Refus" in h and "fl-refus" in h and "decision" in h
    assert h.index("Image") < h.index("Format") < h.index("Fin")


def test_sections_garde_seulement_les_numeros_demandes():
    t = R.sections("# Titre\n\n## 1. Un\na\n## 2. Deux\nb\n## 3. Trois\nc\n", ("2.",))
    assert t.startswith("## 2. Deux") and "Trois" not in t and "Titre" not in t


def test_synthese_lit_les_chiffres_dans_les_fichiers_de_resultats():
    h = R.construire_html()
    ev = json.loads(R.EVALUATION.read_text(encoding="utf-8"))
    for v in ("V1", "V2", "V3"):
        assert R.pct(ev["principal"][v]["accuracy"]) in h
        assert f"FN {R.nombre(ev['principal'][v]['FN'])}" in h
    assert "256 régions" in h and "100 places" in h
    assert h.count('<section class="partie">') == len(R.PARTIES) + 1   # 3 parties + annexe


def test_synthese_refuse_des_resultats_contraires_a_son_texte():
    ev = json.loads(R.EVALUATION.read_text(encoding="utf-8"))
    info = json.loads(R.MODEL_INFO_V3.read_text(encoding="utf-8"))
    faux = copy.deepcopy(ev)
    faux["bootstrap_par_date"]["resultats"]["V2-V1"]["diff_accuracy_ic95"] = [0.001, 0.006]
    with pytest.raises(ValueError):
        R.synthese(faux, info)


def test_chrome_impose_par_variable_d_environnement(tmp_path, monkeypatch):
    faux = tmp_path / "chrome.exe"
    faux.write_bytes(b"")
    monkeypatch.setenv("SMARTPARKING_CHROME", str(faux))
    assert R.trouver_chrome() == faux


def test_pdf_versionne_present():
    assert R.SORTIE.read_bytes()[:5] == b"%PDF-"
