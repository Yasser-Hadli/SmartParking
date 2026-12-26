"""Génère le rapport final PDF de SmartParking à partir des documents Markdown et des fichiers de résultats.

    python -m smartparking.rapport_pdf                       # écrit docs/RAPPORT_FINAL_SMARTPARKING.pdf
    python -m smartparking.rapport_pdf --html sortie.html    # garde aussi le HTML intermédiaire

Aucun chiffre n'est saisi ici : la synthèse lit `docs/figures/v3/evaluation_test.json` (Test, évaluation unique)
et `models/v3/model_info.json` (modèle gelé, Validation) ; le corps reprend tels quels `docs/V3_RAPPORT.md`,
`docs/V3_EVALUATION_TEST.md` et les sections 2 à 4 de `docs/V3_SOUTENANCE.md`.

Bibliothèque standard uniquement. L'impression PDF utilise Chrome (ou Edge) en mode sans fenêtre ; le chemin
peut être imposé par la variable d'environnement SMARTPARKING_CHROME.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SORTIE = ROOT / "docs" / "RAPPORT_FINAL_SMARTPARKING.pdf"
EVALUATION = ROOT / "docs" / "figures" / "v3" / "evaluation_test.json"
MODEL_INFO_V3 = ROOT / "models" / "v3" / "model_info.json"
CAPTURES = ROOT / "docs" / "figures" / "v3" / "captures"

PARTIES = [  # (titre de partie, fichier, sections ## à garder ; None = tout)
    ("Partie I — Rapport technique V3", "docs/V3_RAPPORT.md", None),
    ("Partie II — Évaluation finale unique sur le Test", "docs/V3_EVALUATION_TEST.md", None),
    ("Partie III — Architecture, justifications et limites", "docs/V3_SOUTENANCE.md", ("2.", "3.", "4.")),
]
FIGURES = [  # (fichier dans docs/figures/v3/captures, légende)
    ("app_v3_image01.png", "Mode V3 sur l'image 01 (15/10/2012 07:00, parking vide d'après le XML) : 183 libres, "
                           "9 occupées, 14 incertaines, 50 non analysées. Les faux positifs sont discutés en Partie III §4."),
    ("app_comparaison_v1_v3.png", "Mode « Comparer V1 / V3 » sur la même image : deux pipelines réels, place P070 "
                                  "sélectionnée. Un désaccord n'est pas une erreur : aucune annotation n'est lue."),
    ("app_comparaison_v1_refusee.png", "Comparaison sur l'image 02 : le contrôle de cadrage de V1 refuse l'image, "
                                       "aucune prédiction V1 n'est affichée ; V3 l'accepte après recalage."),
    ("app_v3_refus_cadrage.png", "Refus d'une caméra déplacée (image synthétique) : aucune prédiction n'est "
                                 "produite. Capture antérieure à l'ajout du sélecteur de version."),
]


# --------------------------------------------------------------------------------------------- formatage
def pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}".replace(".", ",") + "\u00a0%"


def nombre(n: int) -> str:
    return f"{n:,}".replace(",", "\u202f")


def ic(bornes) -> str:
    return f"[{pct(bornes[0]).removesuffix(chr(160) + '%')}\u00a0; {pct(bornes[1])}]"


def p_valeur(p: float) -> str:
    if p == 0.0:
        return "< 10<sup>−300</sup> (arrondi à 0 en double précision)"
    if p < 1e-4:
        m, e = f"{p:.1e}".split("e")
        return f"{m.replace('.', ',')}·10<sup>{int(e)}</sup>".replace("-", "−")
    return f"{p:.4f}".replace(".", ",")


# --------------------------------------------------------------------------------------------- Markdown
_ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")
_LIEN = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def inline(texte: str) -> str:
    """Gras, italique, code, liens (gardés en texte) ; tout le reste est échappé, sauf <br/>."""
    texte = _LIEN.sub(r"\1", texte)
    morceaux = texte.split("`")
    sortie = []
    for i, m in enumerate(morceaux):
        if i % 2:
            sortie.append(f"<code>{html.escape(m, quote=False)}</code>")
            continue
        m = html.escape(m, quote=False)
        m = re.sub(r"&lt;br\s*/?&gt;", "<br/>", m)
        m = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", m)
        m = re.sub(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?![*\w])", r"<em>\1</em>", m)
        sortie.append(m)
    return "".join(sortie)


def _cellules(ligne: str) -> list[str]:
    ligne = ligne.strip()
    if ligne.startswith("|"):
        ligne = ligne[1:]
    if ligne.endswith("|"):
        ligne = ligne[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", ligne)]


_NUM = re.compile(r"^[−\-+]?[\d\s\u202f\u00a0.,]+(\s?%)?$")


def tableau(lignes: list[str]) -> str:
    tete = _cellules(lignes[0])
    corps = [_cellules(l) for l in lignes[2:]] if len(lignes) > 1 and set(lignes[1].replace(" ", "")) <= set("|:-") \
        else [_cellules(l) for l in lignes[1:]]
    classe = " large" if len(tete) >= 8 else ""
    h = [f'<table class="md{classe}"><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in tete) + "</tr></thead><tbody>"]
    for row in corps:
        h.append("<tr>" + "".join(
            f'<td class="num">{inline(c)}</td>' if _NUM.match(c) else
            (f'<td class="court">{inline(c)}</td>' if len(c) <= 6 else f"<td>{inline(c)}</td>") for c in row) + "</tr>")
    h.append("</tbody></table>")
    return "".join(h)


def liste(lignes: list[str]) -> str:
    racine: list[dict] = []
    pile: list[tuple[int, dict]] = []
    for ligne in lignes:
        m = _ITEM.match(ligne)
        if m:
            ind, marque, texte = len(m.group(1)), m.group(2), m.group(3)
            typ = "ol" if marque[0].isdigit() else "ul"
            while pile and pile[-1][0] > ind:
                pile.pop()
            if pile and pile[-1][0] == ind and pile[-1][1]["type"] == typ:
                lst = pile[-1][1]
            else:
                if pile and pile[-1][0] == ind:
                    pile.pop()
                lst = {"type": typ, "start": int(marque[:-1]) if typ == "ol" else None, "items": []}
                if pile:
                    pile[-1][1]["items"][-1]["enfants"].append(lst)
                else:
                    racine.append(lst)
                pile.append((ind, lst))
            lst["items"].append({"texte": texte, "enfants": []})
        elif ligne.strip() and pile:
            pile[-1][1]["items"][-1]["texte"] += " " + ligne.strip()

    def rendu(lst: dict) -> str:
        debut = f' start="{lst["start"]}"' if lst["type"] == "ol" and lst["start"] not in (None, 1) else ""
        items = "".join(f"<li>{inline(it['texte'])}{''.join(rendu(e) for e in it['enfants'])}</li>" for it in lst["items"])
        return f"<{lst['type']}{debut}>{items}</{lst['type']}>"

    return "".join(rendu(l) for l in racine)


_NOEUD = re.compile(r"^(\w+)(?:\[(.+)\]|\{(.+)\})?$")


def _etiquette(s: str) -> str:
    return "<br/>".join(html.escape(p, quote=False) for p in re.split(r"<br\s*/?>", s))


def mermaid(source: str) -> str:
    """Rendu HTML/CSS simplifié d'un `flowchart` Mermaid (Chrome n'exécute pas Mermaid à l'impression)."""
    noeuds: dict[str, tuple[str, bool]] = {}
    ordre: list[str] = []
    aretes: list[tuple[str, str, str | None]] = []
    groupes: list[tuple[str, list[str]]] = []
    courant = None

    def noeud(tok: str) -> str:
        m = _NOEUD.match(tok.strip())
        if not m:
            raise ValueError(f"nœud Mermaid non reconnu : {tok!r}")
        ident, carre, losange = m.groups()
        if ident not in noeuds or carre or losange:
            noeuds[ident] = (carre or losange or noeuds.get(ident, (ident, False))[0], bool(losange))
        if ident not in ordre:
            ordre.append(ident)
            if courant is not None:
                courant[1].append(ident)
        return ident

    for brut in source.splitlines()[1:]:
        ligne = brut.strip()
        if not ligne:
            continue
        if ligne.startswith("subgraph "):
            courant = (ligne[len("subgraph "):].strip(), [])
            groupes.append(courant)
            continue
        if ligne == "end":
            courant = None
            continue
        parts = re.split(r"\s*(?:--\s*(.+?)\s*-->|-->)\s*", ligne)
        ids = [noeud(parts[0])]
        for k in range(1, len(parts), 2):
            ids.append(noeud(parts[k + 1]))
            aretes.append((ids[-2], ids[-1], parts[k]))

    if groupes:
        cols = []
        for titre, membres in groupes:
            boites = "".join(f'<div class="fl-box">{_etiquette(noeuds[i][0])}</div>' for i in membres)
            cols.append(f'<div class="fl-col"><div class="fl-titre">{html.escape(titre)}</div>{boites}</div>')
        return ('<div class="flux colonnes">' + '<div class="fl-fleche">→</div>'.join(cols) +
                '</div><p class="legende">Schéma simplifié : les colonnes se lisent de gauche à droite.</p>')

    sortants: dict[str, list[tuple[str, str | None]]] = {}
    for a, b, lab in aretes:
        sortants.setdefault(a, []).append((b, lab))
    dernier = ordre[-1]
    terminal = {i for i in ordre if i not in sortants}
    lignes, vus, cur, lab_entree = [], set(), ordre[0], None
    while cur and cur not in vus:
        vus.add(cur)
        cotes, suivant, lab_suivant = [], None, None
        for b, lab in sortants.get(cur, []):
            if b in terminal and b != dernier:
                cotes.append(f'<div class="fl-refus">{html.escape(lab or "")} → {_etiquette(noeuds[b][0])}</div>')
            elif suivant is None:
                suivant, lab_suivant = b, lab
        fleche = f'<div class="fl-bas">↓ {html.escape(lab_entree)}</div>' if lab_entree else \
            ('<div class="fl-bas">↓</div>' if lignes else "")
        classe = "fl-box decision" if noeuds[cur][1] else "fl-box"
        lignes.append(f'{fleche}<div class="fl-ligne"><div class="{classe}">{_etiquette(noeuds[cur][0])}</div>'
                      f'<div class="fl-cotes">{"".join(cotes)}</div></div>')
        cur, lab_entree = suivant, lab_suivant
    return f'<div class="flux">{"".join(lignes)}</div>'


def markdown(texte: str, decalage: int = 0) -> str:
    """Markdown du dépôt → HTML (titres, paragraphes, listes, tableaux, code, Mermaid, citations)."""
    lignes = texte.splitlines()
    sortie: list[str] = []
    para: list[str] = []
    i = 0

    def fermer():
        if para:
            sortie.append(f"<p>{inline(' '.join(s.strip() for s in para))}</p>")
            para.clear()

    while i < len(lignes):
        l = lignes[i]
        s = l.strip()
        if not s:
            fermer(); i += 1; continue
        if s.startswith("```"):
            fermer()
            lang = s[3:].strip()
            j = i + 1
            while j < len(lignes) and not lignes[j].strip().startswith("```"):
                j += 1
            bloc = "\n".join(lignes[i + 1:j])
            sortie.append(mermaid(bloc) if lang == "mermaid" else f"<pre>{html.escape(bloc)}</pre>")
            i = j + 1; continue
        m = re.match(r"^(#{1,6})\s+(.*)$", l)
        if m:
            fermer()
            n = min(len(m.group(1)) + decalage, 6)
            sortie.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
            i += 1; continue
        if s.startswith("|"):
            fermer()
            j = i
            while j < len(lignes) and lignes[j].strip().startswith("|"):
                j += 1
            sortie.append(tableau([x.strip() for x in lignes[i:j]]))
            i = j; continue
        if _ITEM.match(l) and (not para or len(l) - len(l.lstrip()) < 4):   # une liste peut suivre un paragraphe
            fermer()
            j = i
            while j < len(lignes):
                x = lignes[j]
                if _ITEM.match(x) or (x.strip() and x[:1].isspace()):
                    j += 1
                elif not x.strip() and j + 1 < len(lignes) and (_ITEM.match(lignes[j + 1]) or lignes[j + 1][:1].isspace()) \
                        and lignes[j + 1].strip():
                    j += 1
                else:
                    break
            sortie.append(liste(lignes[i:j]))
            i = j; continue
        if s.startswith(">"):
            fermer()
            j = i
            while j < len(lignes) and lignes[j].strip().startswith(">"):
                j += 1
            contenu = "\n".join(x.strip()[1:].lstrip() for x in lignes[i:j])
            sortie.append(f"<blockquote>{markdown(contenu)}</blockquote>")
            i = j; continue
        if re.fullmatch(r"-{3,}|\*{3,}", s):
            fermer(); sortie.append("<hr/>"); i += 1; continue
        para.append(l)
        i += 1
    fermer()
    return "\n".join(sortie)


def sections(texte: str, garder: tuple[str, ...] | None) -> str:
    """Retire le titre # du document et, si demandé, ne garde que les sections ## dont le numéro est listé."""
    corps = re.sub(r"\A#\s[^\n]*\n", "", texte.lstrip("\ufeff"))
    if garder is None:
        return corps
    blocs = re.split(r"(?m)^(?=## )", corps)
    return "".join(b for b in blocs if b.startswith("## ") and b[3:].lstrip().startswith(garder))


# --------------------------------------------------------------------------------------------- synthèse
def matrice(nom: str, m: dict) -> str:
    return (f'<div class="cm"><div class="cm-titre">{nom}</div><table class="cm-t">'
            '<tr><th></th><th>prédit libre (0)</th><th>prédit occupée (1)</th></tr>'
            f'<tr><th>vrai libre (0)</th><td class="ok">TN {nombre(m["TN"])}</td><td class="ko">FP {nombre(m["FP"])}</td></tr>'
            f'<tr><th>vrai occupée (1)</th><td class="ko">FN {nombre(m["FN"])}</td><td class="ok">TP {nombre(m["TP"])}</td></tr>'
            "</table></div>")


def synthese(ev: dict, info: dict) -> str:
    d, P, B, S, T = ev["donnees"], ev["principal"], ev["bootstrap_par_date"]["resultats"], ev["systeme"], ev["temps_ms_par_image"]
    per, val = info["perimetre"], info["validation_p001_p100"]["au_seuil"]
    lignes = []
    for v in ("V1", "V2", "V3"):
        lignes.append(
            f"<tr><th>{v}</th><td class='num'>{pct(P[v]['accuracy'])}</td><td class='num'>{ic(B[v]['accuracy_ic95'])}</td>"
            f"<td class='num'>{pct(P[v]['precision_1'])}</td><td class='num'>{pct(P[v]['recall_1'])}</td>"
            f"<td class='num'>{pct(P[v]['f1_macro'])}</td><td class='num'>{nombre(P[v]['FP'])}</td>"
            f"<td class='num'>{nombre(P[v]['FN'])}</td>"
            f"<td class='num'>{S[v]['images_acceptees']} / {S[v]['images_total']}</td>"
            f"<td class='num'>{nombre(round(T[v]['median']))}\u00a0ms</td></tr>")
    mc = ev["mcnemar"]
    mcn = "".join(
        f"<tr><th>{k.replace('-', ' contre ')}</th><td class='num'>{nombre(x['erreurs_seulement_premier'])}</td>"
        f"<td class='num'>{nombre(x['erreurs_seulement_second'])}</td><td>{p_valeur(x['p_exact'])}</td></tr>"
        for k, x in mc.items())
    diff = B["V3-V1"]["diff_accuracy_ic95"], B["V3-V2"]["diff_accuracy_ic95"], B["V2-V1"]["diff_accuracy_ic95"]

    # Le texte d'interprétation ci-dessous n'est vrai que si ces conditions le sont : on le vérifie.
    if not (diff[2][0] < 0 < diff[2][1] and diff[0][0] > 0 and diff[1][0] > 0
            and max(mc["V3-V1"]["p_exact"], mc["V3-V2"]["p_exact"]) < 1e-3):
        raise ValueError("Les résultats ne correspondent plus au texte d'interprétation de la synthèse.")

    def pts(b):
        return f"[{b[0] * 100:+.2f} ; {b[1] * 100:+.2f}] points".replace(".", ",").replace("-", "−")

    return f"""
<section class="synthese">
<h1>Synthèse</h1>
<div class="encadre">
<p><strong>Trois ensembles, trois rôles.</strong> La <strong>Validation</strong> (dates PKLot Validation) a servi à
choisir la méthode et les seuils. Le <strong>Test</strong> (6 dates jamais consultées avant) a servi
<strong>une seule fois</strong>, modèles gelés, à mesurer V1, V2 et V3 sur les mêmes {nombre(d['decisions_evaluees'])}
décisions. Les <strong>images de démonstration</strong> (dates Validation, hors sélections) illustrent l'application
et ne constituent pas une mesure.</p>
<p><strong>Périmètres.</strong> V1 traite <strong>100 places</strong> (P001–P100). V3 traite <strong>{per['places']}
régions géométriques</strong> : {per['verifiee']} places vérifiées (polygones XML officiels), {per['estimee']} régions
estimées et {per['non_fiable']} régions non analysées. {per['places']} régions ne veulent pas dire {per['places']} places
physiques : ce nombre n'est pas établi. Les exactitudes ci-dessous portent sur P001–P100, seules places dotées d'une
vérité terrain.</p>
</div>

<h2>Test : évaluation unique, mêmes images et mêmes étiquettes pour les trois versions</h2>
<p>{d['images_test']} images, {len(d['dates'])} dates, {nombre(d['couples_image_place'])} couples image × place ;
{d['exclus_etat_absent']} couples sans état XML exclus (jamais comptés comme libres) ; {nombre(d['decisions_evaluees'])}
décisions évaluées ({nombre(d['occupees'])} occupées, {nombre(d['libres'])} libres). Classe positive : occupée (1).</p>
<table class="res">
<thead><tr><th>Version</th><th>Exactitude</th><th>IC 95 % (bootstrap par date)</th><th>Précision occupée</th>
<th>Rappel occupée</th><th>F1 macro</th><th>FP</th><th>FN</th><th>Images acceptées par le cadrage</th>
<th>Temps médian / image</th></tr></thead>
<tbody>{''.join(lignes)}</tbody></table>
<p class="note">Les exactitudes sont calculées sur toutes les images, cadrage accepté ou non, pour comparer les
classifieurs sur les mêmes décisions. La colonne « images acceptées » indique ce que chaque version analyserait
réellement. Temps mesurés sur le portable de développement (CPU).</p>

<div class="cms">{matrice('V1', P['V1'])}{matrice('V2', P['V2'])}{matrice('V3', P['V3'])}</div>

<h2>Les écarts sont-ils réels ?</h2>
<table class="res etroit">
<thead><tr><th>Comparaison</th><th>Erreurs du premier seulement</th><th>Erreurs du second seulement</th>
<th>p (McNemar exact)</th></tr></thead><tbody>{mcn}</tbody></table>
<p>Écart d'exactitude, intervalle bootstrap groupé par date ({nombre(ev['bootstrap_par_date']['B'])} tirages, graine
{ev['bootstrap_par_date']['graine']}) : V3 − V1 {pts(diff[0])} ; V3 − V2 {pts(diff[1])} ; V2 − V1 {pts(diff[2])}.</p>
<p class="note"><strong>Lecture.</strong> McNemar compare les décisions appariées et répond « les deux versions
font-elles les mêmes erreurs ? ». Avec plus de 90 000 décisions, un écart minime devient significatif : c'est le cas de
V2 contre V1 (p ≈ {p_valeur(mc['V2-V1']['p_exact'])}), alors que l'intervalle bootstrap par date contient 0. Les
décisions d'une même image ne sont pas indépendantes ; l'intervalle par date, qui ne repose que sur
{len(d['dates'])} dates, est la mesure prudente. L'avantage de V3 est net selon les deux critères.</p>

<h2>Modèle V3 gelé (choisi sur Train et Validation)</h2>
<p>Variante <code>{info['variante']['nom']}</code> : vignette {info['variante']['resolution']}×720 → 96×96, masque
elliptique, HOG + LBP ({nombre(info['variante']['dimension'])} valeurs), StandardScaler + LinearSVC
(C = {f"{info['variante']['C']:.0e}".replace("e-0", "e-")}), seuil {str(info['incertitude']['seuil']).replace('.', ',').replace('-', '−')}.
Exactitude Validation sur P001–P100 au seuil retenu : <strong>{pct(val['accuracy'])}</strong>
(F1 macro {pct(val['f1_macro'])}). Le Test n'a servi ni à l'entraînement, ni au choix de la variante, ni aux seuils.</p>
<p class="source">Sources : docs/figures/v3/evaluation_test.json, models/v3/model_info.json. Le champ « test » de
model_info.json indique « non évalué » parce que ce fichier a été gelé avant l'évaluation ; le résultat du Test est
dans evaluation_test.json.</p>
</section>"""


# --------------------------------------------------------------------------------------------- page
CSS = """
@page { size: A4; margin: 17mm 15mm 18mm 15mm;
  @bottom-left { content: "SmartParking — rapport final"; font: 8pt 'Segoe UI', Arial, sans-serif; color: #6b7785; }
  @bottom-right { content: "page " counter(page) " / " counter(pages); font: 8pt 'Segoe UI', Arial, sans-serif; color: #6b7785; } }
@page :first { @bottom-left { content: none; } @bottom-right { content: none; } }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', Calibri, Arial, sans-serif; font-size: 9.6pt; line-height: 1.42; color: #1d2733; }
h1 { font-size: 19pt; color: #101b2a; margin: 0 0 8pt; padding-bottom: 5pt; border-bottom: 2pt solid #2f6f9f; }
h2 { font-size: 13pt; color: #1f4f78; margin: 15pt 0 5pt; break-after: avoid; }
h3 { font-size: 11pt; color: #1f4f78; margin: 11pt 0 4pt; break-after: avoid; }
h4, h5 { font-size: 10pt; margin: 9pt 0 3pt; break-after: avoid; }
p { margin: 0 0 6pt; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 6pt; padding-left: 17pt; } li { margin: 1.5pt 0; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.4pt; background: #eef2f6; padding: 0 2pt;
  border-radius: 2pt; overflow-wrap: anywhere; }
pre { font: 8pt Consolas, monospace; background: #f3f5f8; border: 0.6pt solid #d5dce4; padding: 6pt;
  white-space: pre-wrap; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 9pt; font-size: 8.5pt; }
th, td { border: 0.6pt solid #cfd7e0; padding: 2.6pt 4pt; vertical-align: top; text-align: left; }
thead th { background: #e8eef4; color: #18324c; }
tr { break-inside: avoid; }
td.num { text-align: right; white-space: nowrap; } td.court { white-space: nowrap; }
table.large { font-size: 7.4pt; } table.large th, table.large td { padding: 2pt 3pt; }
blockquote { margin: 6pt 0; padding: 4pt 9pt; border-left: 3pt solid #2f6f9f; background: #f3f7fb; }
hr { border: 0; border-top: 0.6pt solid #cfd7e0; margin: 9pt 0; }
.partie { break-before: page; }
.partie > h1 { font-size: 21pt; }
.couverture { height: 255mm; display: flex; flex-direction: column; justify-content: space-between; }
.couverture .bandeau { background: #101b2a; color: #f5f2ea; padding: 26mm 14mm 16mm; border-radius: 4pt; }
.couverture .nom { font-size: 34pt; font-weight: 700; letter-spacing: 2pt; }
.couverture .sous { font-size: 13pt; color: #70b7e8; margin-top: 4pt; }
.couverture .titre { font-size: 17pt; margin-top: 16mm; line-height: 1.3; }
.couverture .meta { font-size: 9.5pt; color: #3a4757; }
.couverture .meta td, .couverture .meta th { border: 0; padding: 2pt 6pt 2pt 0; }
.sommaire { break-before: page; } .sommaire ol { font-size: 10.5pt; } .sommaire li { margin: 4pt 0; }
.sommaire ul { font-size: 9pt; color: #3a4757; }
.synthese { break-before: page; font-size: 9pt; line-height: 1.35; } .synthese h1 { margin-bottom: 6pt; }
.synthese h2 { margin: 10pt 0 4pt; font-size: 12pt; } .synthese table.res { margin-bottom: 5pt; }
.encadre { background: #f3f7fb; border: 0.8pt solid #c4d6e6; border-radius: 3pt; padding: 7pt 9pt; margin-bottom: 8pt; }
.encadre p:last-child { margin-bottom: 0; }
table.res { font-size: 8.3pt; } table.res th { background: #e8eef4; } table.etroit { width: 78%; }
.note { font-size: 8.4pt; color: #3a4757; } .source { font-size: 7.8pt; color: #6b7785; }
.cms { display: flex; gap: 8pt; margin: 4pt 0 8pt; break-inside: avoid; }
.cm { flex: 1; } .cm-titre { font-weight: 700; color: #18324c; margin-bottom: 2pt; }
table.cm-t { font-size: 7.8pt; margin: 0; } table.cm-t th { background: #f0f3f7; font-weight: 600; }
table.cm-t td { text-align: right; white-space: nowrap; } td.ok { background: #e6f6ef; } td.ko { background: #fdecec; }
.flux { margin: 6pt 0 10pt; break-inside: avoid; font-size: 8.3pt; }
.fl-ligne { display: flex; align-items: center; gap: 8pt; }
.fl-box { border: 0.8pt solid #2f6f9f; background: #f3f7fb; border-radius: 3pt; padding: 2.5pt 6pt; min-width: 58mm;
  text-align: center; }
.fl-box.decision { background: #fff6e5; border-color: #c08a2c; }
.fl-cotes { color: #9b2f35; font-size: 7.8pt; } .fl-refus::before { content: "✗ "; }
.fl-bas { color: #3a4757; font-size: 7.6pt; padding-left: 26mm; line-height: 1.25; }
.flux.colonnes { display: flex; align-items: stretch; gap: 4pt; }
.fl-col { flex: 1; border: 0.6pt solid #cfd7e0; border-radius: 3pt; padding: 4pt; background: #fafbfc; }
.fl-col .fl-box { min-width: 0; margin: 3pt 0; font-size: 7.6pt; }
.fl-titre { font-weight: 700; color: #18324c; font-size: 8pt; text-align: center; }
.fl-fleche { align-self: center; font-size: 14pt; color: #2f6f9f; }
.legende { font-size: 7.8pt; color: #6b7785; }
figure { margin: 0 0 12pt; break-inside: avoid; } figure img { width: 100%; border: 0.6pt solid #cfd7e0; }
figcaption { font-size: 8.3pt; color: #3a4757; margin-top: 3pt; }
"""


def construire_html(root: Path = ROOT) -> str:
    ev = json.loads((root / EVALUATION.relative_to(ROOT)).read_text(encoding="utf-8"))
    info = json.loads((root / MODEL_INFO_V3.relative_to(ROOT)).read_text(encoding="utf-8"))
    corps, sommaire = [], []
    for titre, chemin, garder in PARTIES:
        texte = sections((root / chemin).read_text(encoding="utf-8"), garder)
        sous = [inline(m) for m in re.findall(r"(?m)^## (.+)$", texte)]
        sommaire.append(f"<li><strong>{html.escape(titre)}</strong> <span class='source'>({chemin})</span>"
                        f"<ul>{''.join(f'<li>{s}</li>' for s in sous)}</ul></li>")
        corps.append(f'<section class="partie"><h1>{html.escape(titre)}</h1>{markdown(texte)}</section>')
    figures = []
    for nom, legende in FIGURES:
        img = root / CAPTURES.relative_to(ROOT) / nom
        if img.exists():
            figures.append(f'<figure><img src="{img.resolve().as_uri()}" alt=""/>'
                           f"<figcaption>{html.escape(legende)}</figcaption></figure>")
    if figures:
        sommaire.append("<li><strong>Annexe — Captures de l'application</strong></li>")
        corps.append('<section class="partie"><h1>Annexe — Captures de l\'application</h1>' + "".join(figures) + "</section>")
    jour = date.today()
    mois = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
            "novembre", "décembre"][jour.month - 1]
    couverture = f"""
<section class="couverture">
 <div class="bandeau"><div class="nom">SMARTPARKING</div>
  <div class="sous">Surveillance intelligente des places de stationnement</div>
  <div class="titre">Rapport final<br/>Détection des places libres et occupées<br/>par vision par ordinateur
   (HOG + LBP + SVM linéaire)</div></div>
 <table class="meta">
  <tr><th>Versions</th><td>V1 (version initiale de l'équipe), V2 (améliorée), V3 (256 régions, version finale)</td></tr>
  <tr><th>Données</th><td>PKLot, caméra PUCPR (Almeida et al., 2015, licence CC BY 4.0)</td></tr>
  <tr><th>Évaluation</th><td>Test unique : {ev['donnees']['images_test']} images, {nombre(ev['donnees']['decisions_evaluees'])}
   décisions, V1 / V2 / V3 sur les mêmes étiquettes</td></tr>
  <tr><th>Document</th><td>Généré le {jour.day} {mois} {jour.year} par <code>python -m smartparking.rapport_pdf</code>
   à partir des documents Markdown et des fichiers de résultats du dépôt</td></tr>
 </table>
</section>"""
    som = f'<section class="sommaire"><h1>Sommaire</h1><ol><li><strong>Synthèse</strong></li>{"".join(sommaire)}</ol></section>'
    return (f'<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"/><title>SmartParking — rapport final</title>'
            f"<style>{CSS}</style></head><body>{couverture}{som}{synthese(ev, info)}{''.join(corps)}</body></html>")


# --------------------------------------------------------------------------------------------- impression
def trouver_chrome() -> Path | None:
    candidats = [os.environ.get("SMARTPARKING_CHROME", "")]
    for var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        base = os.environ.get(var)
        if base:
            candidats += [os.path.join(base, "Google", "Chrome", "Application", "chrome.exe"),
                          os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe")]
    return next((Path(c) for c in candidats if c and Path(c).is_file()), None)


def imprimer(html_path: Path, pdf_path: Path, chrome: Path) -> None:
    with tempfile.TemporaryDirectory() as profil:
        cmd = [str(chrome), "--headless=new", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
               f"--user-data-dir={profil}", f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    if not pdf_path.is_file() or pdf_path.read_bytes()[:5] != b"%PDF-":
        raise RuntimeError(f"Chrome n'a pas produit de PDF valide : {pdf_path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sortie", type=Path, default=SORTIE)
    ap.add_argument("--html", type=Path, help="garder aussi le HTML intermédiaire à ce chemin")
    a = ap.parse_args(argv)
    chrome = trouver_chrome()
    if chrome is None:
        print("Chrome ou Edge introuvable : définir SMARTPARKING_CHROME.", file=sys.stderr)
        return 1
    contenu = construire_html()
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(a.html) if a.html else Path(tmp) / "rapport.html"
        page.write_text(contenu, encoding="utf-8")
        a.sortie.parent.mkdir(parents=True, exist_ok=True)
        imprimer(page, a.sortie, chrome)
    print(f"PDF écrit : {a.sortie} ({a.sortie.stat().st_size / 1024:.0f} Ko)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
