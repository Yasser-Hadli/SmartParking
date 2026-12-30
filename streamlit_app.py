"""SmartParking: accessible local interface over the existing vision pipeline."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from smartparking import final_demo, pipeline_ufpr04 as backend, pipeline_v3 as pipeline
from smartparking import ufpr04_sectors as sectors, web_data as data, web_ui as ui

st.set_page_config(page_title='SmartParking', page_icon='P', layout='wide', initial_sidebar_state='expanded')
st.markdown(ui.CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_model(signature):
    return backend.load_model()


@st.cache_data(show_spinner=False)
def fingerprints(signature):
    return final_demo.fingerprints()


@st.cache_data(show_spinner=False)
def read_demo_thumbnail(path, mtime, bounds):
    return data.thumbnail(Path(path).read_bytes(), size=(240, 135))


def go_to_analysis():
    st.session_state.page = 'Analyser'


def display_date(value):
    try:
        return datetime.fromisoformat(value).strftime('%d/%m/%Y à %H:%M')
    except (ValueError, TypeError):
        return str(value)


def image_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def overview():
    top, action = st.columns([4, 1.15], vertical_alignment='center')
    with top:
        ui.header('Vue d’ensemble', 'Suivez les places de votre parking en un coup d’œil.')
    with action:
        st.button('Nouvelle analyse', type='primary', on_click=go_to_analysis, width='stretch')
    records = data.history()
    if not records:
        st.markdown('<div class="empty-state"><div class="empty-icon">▧</div><h2>Votre première analyse commence ici</h2><p>Choisissez une photo du parking pour voir les places disponibles et retrouver vos résultats ici.</p></div>', unsafe_allow_html=True)
        return
    record = records[0]
    report = record['report']
    st.caption('Dernière analyse · ' + display_date(record['date']))
    if report['statut'] != 'analysee':
        st.warning('La dernière photo n’a pas pu être analysée. Choisissez une photo du parking configuré.')
        with st.expander('Plus de détails'):
            st.write(report.get('message', ''))
        return
    counts = report['bilan']['toutes']
    ui.metrics(counts)
    st.write('')
    left, right = st.columns([1.05, 1.3], gap='large')
    with left, st.container(border=True):
        ui.card_marker()
        st.subheader('Occupation du parking')
        labels = ['Disponibles', 'Occupées', 'Incertaines', 'Non analysées']
        values = [counts['libre'], counts['occupee'], counts.get('incertaine', 0), counts.get('non_fiable', 0)]
        if sum(values):
            fig = px.pie(names=labels, values=values, hole=.72, color=labels,
                         color_discrete_map=dict(zip(labels, ['#1D9A78', '#DF655D', '#DFAD42', '#A0ACBA'])))
            fig.update_traces(textinfo='none', marker_line_color='white', marker_line_width=2)
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='#46566b',
                              margin=dict(l=12, r=12, t=10, b=10), height=270,
                              legend_title_text='', showlegend=True)
            st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
        else:
            st.caption('Aucune place classée pour cette analyse.')
    with right, st.container(border=True):
        ui.card_marker()
        st.subheader('Aperçu du parking')
        image = record.get('result_image') or record.get('thumbnail')
        if image:
            preview_width = 360 if record.get('result_image') and counts['total'] == 9 else 'stretch'
            st.image(image, caption='Zone surveillée lors de la dernière analyse', width=preview_width)
        else:
            st.caption('Aperçu indisponible pour cette analyse.')
        if not record.get('result_image'):
            st.caption('Cette analyse ancienne ne contient que la photo d’origine.')


def select_example(index):
    st.session_state.example_index = index


def upload_changed(key):
    file = st.session_state.get(key)
    st.session_state.saved_upload = (file.getvalue(), file.name) if file is not None else None


def clear_upload():
    st.session_state.saved_upload = None
    st.session_state.upload_version = st.session_state.get('upload_version', 0) + 1


def select_photo(config):
    options = ['Photos de démonstration', 'Importer une photo']
    previous = st.session_state.get('photo_source', options[0])
    source = st.radio('Choisir une photo', options, index=options.index(previous), horizontal=True,
                      label_visibility='collapsed')
    st.session_state.photo_source = source
    if source == options[1]:
        key = f"photo_upload_{st.session_state.get('upload_version', 0)}"
        st.file_uploader('Importer une photo depuis votre ordinateur', type=['jpg', 'jpeg', 'png'],
                         key=key, on_change=upload_changed, args=(key,))
        saved = st.session_state.get('saved_upload')
        if saved:
            st.caption('Photo choisie : ' + saved[1])
            st.button('Retirer la photo', on_click=clear_upload)
            return saved[0], saved[1], False
        return None, None, False
    try:
        manifest = final_demo.load_manifest()
        bounds = final_demo.crop_bounds(config)
        if manifest['crop_xyxy'] != bounds or manifest['places'] != final_demo.sector(config)['regions']:
            raise ValueError('Les photos de démonstration doivent être vérifiées à nouveau.')
        if manifest['empreintes_ressources'] != fingerprints(data.signature()):
            raise ValueError('Les photos de démonstration doivent être vérifiées à nouveau.')
        cases = manifest['images']
    except (OSError, ValueError, KeyError) as exc:
        st.error(f'Photos de démonstration indisponibles. {exc}')
        return None, None, True
    st.caption('Ces exemples ont été sélectionnés pour la présentation. Ils ne représentent pas tous les résultats possibles.')
    chosen = min(st.session_state.get('example_index', 0), max(0, len(cases) - 1))
    if not cases:
        st.warning('Aucune photo de démonstration disponible.')
        return None, None, True
    for start in range(0, len(cases), 5):
        cols = st.columns(5)
        for i, col in enumerate(cols, start):
            if i >= len(cases):
                break
            case = cases[i]
            path = final_demo.DIRECTORY / case['fichier']
            if not path.is_file():
                col.caption('Photo indisponible')
                continue
            col.image(read_demo_thumbnail(str(path), path.stat().st_mtime_ns, tuple(bounds)), width='stretch')
            col.button(f"Photo {i + 1}", key=f'example_{i}', on_click=select_example, args=(i,),
                       type='primary' if i == chosen else 'secondary', width='stretch')
    case = cases[chosen]
    try:
        raw = (final_demo.DIRECTORY / case['fichier']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != case['sha256']:
            raise ValueError('La photo a été modifiée.')
    except (OSError, ValueError) as exc:
        st.error(f'Cette photo est indisponible. {exc}')
        return None, None, True
    st.caption(f"Photo {chosen + 1} sélectionnée · {case['date']}")
    return raw, case['source'], True


def analysis():
    ui.header('Analyser le parking', 'Choisissez une photo, lancez l’analyse et découvrez les places disponibles.')
    try:
        config = sectors.load_config()
    except (OSError, ValueError, KeyError):
        st.error('La configuration du parking est indisponible. Vérifiez les fichiers de l’application.')
        return
    sector_name = final_demo.sector(config)['nom']
    choices = {'Secteur principal · 9 places': sector_name, 'Zone élargie · 28 places': sectors.ALL}
    default = st.session_state.get('zone_choice', next(iter(choices)))
    if default not in choices:
        default = next(iter(choices))
    with st.container(border=True):
        st.markdown('<div class="step card-start">Étape 1</div>', unsafe_allow_html=True)
        st.subheader('Choisir une photo')
        raw, name, is_demo = select_photo(config)
        st.divider()
        zone = st.selectbox('Zone surveillée', list(choices), index=list(choices).index(default))
        st.session_state.zone_choice = zone
        scope_name = choices[zone]
        st.caption('Seules les places délimitées dans la zone choisie sont prises en compte.')
    image = None
    if raw is not None and not raw:
        st.error('Cette photo est vide. Choisissez un fichier image valide.')
    if raw:
        try:
            image = data.decode(raw)
        except Exception:
            st.error('Cette photo ne peut pas être ouverte. Choisissez un fichier image valide.')
    key = (hashlib.sha256(raw).hexdigest(), scope_name) if raw else None
    if st.session_state.get('active_photo_key') != key:
        st.session_state.active_photo_key = key
        st.session_state.current_result = None
    st.write('')
    st.markdown('<div class="step">Étape 2</div>', unsafe_allow_html=True)
    action, description = st.columns([1.2, 2.8], vertical_alignment='center')
    with action:
        run = st.button('Analyser le parking', type='primary', disabled=image is None, width='stretch')
    with description:
        st.caption(f'{zone} · La photo complète sera vérifiée avant l’analyse.')
    if run:
        st.session_state.current_result = None
        try:
            with st.spinner('Analyse en cours. Cela peut prendre quelques secondes…', show_time=True):
                progress = st.progress(10, text='Vérification de la photo')
                full = backend.analyse(image, load_model(data.signature()))
                result = sectors.scope(full, config, scope_name)
                progress.progress(80, text='Préparation du résultat')
                report = pipeline.report(result, name)
                report['perimetre'] = scope_name
                report['couverture_complete'] = False
                report['galerie_preselectionnee'] = is_demo
                rendered = sectors.render(result, scope_name, show_ids=False) if result.statut == 'analysee' else None
                if rendered is not None and scope_name != sectors.ALL:
                    rendered = final_demo.crop(rendered, final_demo.crop_bounds(config))
                png = data.png(rendered) if rendered is not None else None
                data.save(report, name, raw, result_image=png)
                st.session_state.current_result = {'result': result, 'report': report, 'png': png, 'scope': scope_name}
                progress.empty()
        except Exception as exc:
            st.error('L’analyse n’a pas pu être réalisée. Veuillez réessayer.')
            with st.expander('Plus de détails'):
                st.write(str(exc))
    current = st.session_state.get('current_result')
    if not current:
        if image is not None:
            with st.expander('Aperçu de la photo choisie'):
                st.image(image_rgb(image), width='stretch')
        return
    result = current['result']
    if result.statut != 'analysee':
        st.error('Cette photo ne correspond pas au parking configuré ou ne permet pas une analyse fiable.')
        with st.expander('Pourquoi cette photo a-t-elle été refusée ?'):
            st.write(result.message)
        return
    st.divider()
    st.markdown('<div class="step">Étape 3</div>', unsafe_allow_html=True)
    st.subheader('Résultat de l’analyse')
    st.success('Analyse terminée.')
    for warning in result.avertissements:
        st.warning(warning)
    ui.metrics(result.bilan()['toutes'], result.temps_ms.get('total', 0))
    st.write('')
    left, right = st.columns(2, gap='medium')
    before = result.image
    display_width = 'stretch'
    if current['scope'] != sectors.ALL:
        before = final_demo.crop(before, final_demo.crop_bounds(config))
        display_width = 400
    with left:
        st.image(image_rgb(before), caption='Avant', width=display_width)
    with right:
        st.image(current['png'], caption='Après · zone surveillée', width=display_width)
    st.caption('Vert : disponible · rouge : occupée · jaune : incertaine · gris : non analysée. Les zones assombries ne sont pas surveillées.')
    st.download_button('Télécharger le résultat', current['png'], 'smartparking-resultat.png', 'image/png', type='primary')
    with st.expander('Voir la photo originale complète'):
        st.image(image_rgb(image), width='stretch')


def history_page():
    ui.header('Historique', 'Retrouvez vos analyses précédentes et leurs résultats.')
    records = data.history()
    if not records:
        st.markdown('<div class="empty-state"><div class="empty-icon">◷</div><h2>Aucune analyse pour le moment</h2><p>Vos prochaines analyses apparaîtront ici.</p></div>', unsafe_allow_html=True)
        return
    query = st.text_input('Rechercher une photo', placeholder='Nom de fichier', label_visibility='collapsed').strip().lower()
    rows = [r for r in records if query in r['source'].lower()]
    if not rows:
        st.info('Aucune analyse ne correspond à votre recherche.')
        return
    for record in rows:
        report = record['report']
        counts = (report.get('bilan') or {}).get('toutes', {})
        with st.container(border=True):
            ui.card_marker()
            thumb, details = st.columns([1, 4], gap='medium')
            with thumb:
                if record['thumbnail']:
                    st.image(record['thumbnail'], width='stretch')
            with details:
                st.markdown('**' + display_date(record['date']) + '**')
                st.caption(Path(record['source']).name)
                if report['statut'] == 'analysee':
                    rate = counts.get('taux_occupation')
                    formatted = f'{rate:.0%}' if rate is not None else '—'
                    st.write(f"{counts.get('libre', 0)} disponibles · {counts.get('occupee', 0)} occupées · {formatted} d’occupation")
                    if record.get('result_image'):
                        with st.expander('Consulter le résultat'):
                            st.image(record['result_image'], width=360 if counts.get('total') == 9 else 'stretch')
                            st.download_button('Télécharger le résultat', record['result_image'],
                                               f"smartparking-{record['id']}.png", 'image/png', key=f"download_{record['id']}")
                    else:
                        st.caption('Image de résultat non enregistrée pour cette ancienne analyse.')
                else:
                    st.write('Photo non analysée')
                    with st.expander('Plus de détails'):
                        st.write(report.get('message', ''))


def help_page():
    ui.header('Aide', 'Tout ce qu’il faut savoir pour utiliser SmartParking.')
    with st.container(border=True):
        ui.card_marker()
        st.subheader('Comment analyser une photo ?')
        st.markdown('1. Dans **Analyser**, importez une photo ou choisissez un exemple.\n2. Choisissez la zone à surveiller.\n3. Cliquez sur **Analyser le parking**, puis consultez le résultat.')
    with st.container(border=True):
        ui.card_marker()
        st.subheader('Que signifient les couleurs ?')
        st.write('Vert : place disponible. Rouge : place occupée. Jaune : état incertain. Gris : place non analysée.')
        st.caption('Le taux d’occupation est calculé uniquement à partir des places disponibles ou occupées.')
    with st.container(border=True):
        ui.card_marker()
        st.subheader('Pourquoi ma photo est-elle refusée ?')
        st.write('La photo doit montrer le parking configuré, sous le même angle, avec une lumière et une netteté suffisantes. Essayez une autre photo si nécessaire.')
        st.write('Seules les places délimitées dans la zone choisie sont surveillées. Les autres places visibles ne sont pas comptées.')
    with st.expander('Informations techniques et évaluation'):
        path = data.ROOT / 'models/ufpr04/evaluation_demo_summary.json'
        try:
            stats = json.loads(path.read_text(encoding='utf-8'))
            cls = stats['classification']
            st.write(f"Exactitude : {cls['accuracy']:.2%} · Précision moyenne : {cls['macro avg']['precision']:.2%} · Rappel moyen : {cls['macro avg']['recall']:.2%} · F1 moyen : {cls['macro avg']['f1-score']:.2%}")
            st.caption('Évaluation UFPR04 : 364 places sur 13 images acceptées parmi 15. Les images refusées sont exclues de ces métriques.')
            st.write('Le traitement utilise OpenCV, HOG, LBP et SVM. Les photos de démonstration sont présélectionnées et ne constituent pas une mesure de performance.')
            st.dataframe(pd.DataFrame(stats['matrice'], index=['Réel 0', 'Réel 1'], columns=['Prédit 0', 'Prédit 1']))
            comparison = json.loads((data.ROOT / 'docs/figures/etude_comparative/resultats.json').read_text(encoding='utf-8'))
            selected = [r for r in comparison['resultats'] if (r['groupe'] == 'descripteur' and r['descripteur'] in ('hog', 'lbp')) or r['groupe'] == 'reference']
            st.caption('Comparaison distincte sur 3 000 vignettes de validation.')
            st.dataframe(pd.DataFrame([{'Descripteur': r['descripteur'].upper().replace('_', ' + '),
                                        'Exactitude (%)': r['accuracy'], 'F1 (%)': r['f1'],
                                        'Temps par image (ms)': r['ms_par_image']} for r in selected]), hide_index=True)
        except (OSError, KeyError, ValueError):
            st.caption('Les informations d’évaluation sont indisponibles.')


PAGES = ['Vue d’ensemble', 'Analyser', 'Historique', 'Aide']
if st.session_state.get('page') not in PAGES:
    st.session_state.page = PAGES[0]
with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-icon">P</span>SmartParking</div>', unsafe_allow_html=True)
    st.radio('Navigation', PAGES, key='page', label_visibility='collapsed')
    st.divider()
    st.caption('Vos analyses sont enregistrées sur cet appareil.')

if st.session_state.page == 'Vue d’ensemble':
    overview()
elif st.session_state.page == 'Analyser':
    analysis()
elif st.session_state.page == 'Historique':
    history_page()
else:
    help_page()
