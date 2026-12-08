"""Build the IEEE paper (A4 conference template) from the project's results.

usage: python build_paper.py            -> paper/IEEE_paper_v8.docx

Every number in the tables and in the running text is read from results/*.csv, so the
paper always matches what the code produced. Template styles, numbering, page setup and
the first-page footer come untouched from the official IEEE template (ieee_template_a4/).
"""
import sys, os, re, shutil, zipfile, tempfile, json
from xml.sax.saxutils import escape as esc
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TPL = os.path.join(HERE, 'ieee_template_a4')
FIGS = os.path.join(ROOT, 'figures')
RES = os.path.join(ROOT, 'results')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'IEEE_paper_v8.docx')

# ----------------------------------------------------------------- results -> values used in the text
cv = pd.read_csv(os.path.join(RES, 'table3_cv_results.csv')).set_index('Model')
ho = pd.read_csv(os.path.join(RES, 'table4_holdout_confusion.csv')).set_index('Model')
ab = pd.read_csv(os.path.join(RES, 'table5_ablation_xgboost.csv'))
pl = pd.read_csv(os.path.join(RES, 'table2_plausibility.csv')).set_index('Indicator')['Dataset']
shap_rank = pd.read_csv(os.path.join(RES, 'shap_global_ranking.csv'))['attribute'].tolist()
summ = json.load(open(os.path.join(RES, 'summary.json')))
f4 = lambda x: '%.4f' % x
f3 = lambda x: '%.3f' % x
n0 = lambda x: format(int(x), ',')
LR, RF, SVM, XGB, DT = 'Logistic Regression', 'Random Forest', 'SVM (Linear)', 'XGBoost', 'Decision Tree'
auc = cv['ROC-AUC'].round(4); abl = ab['ROC-AUC'].round(4)

# the narrative below states these qualitative findings; stop if a re-run no longer supports them
assert cv['Recall'].idxmax() == LR and cv['Recall'].idxmin() == RF and cv['Accuracy'].idxmax() == RF
assert f4(auc[LR]) == f4(auc[SVM]) == f4(auc.max()) and auc.idxmin() == DT
SD_MAX = cv['ROC-AUC SD'].drop(DT).max()
SD_RATIO = (auc.drop(DT).max() - auc.drop(DT).min()) / SD_MAX
assert SD_RATIO < 3   # the four strongest models are not sharply separated
assert abl[0] > abl[1] > abl[2] and abl[0] > abl[3] and (abl[1] - abl[2]) > (abl[0] - abl[1])   # family history is the largest step
assert shap_rank[:5] == ['age', 'family_history_diabetes', 'hypertension', 'waist_cm', 'bmi']
assert ho.loc[RF, 'FN'] > ho.loc[LR, 'FN'] and ho.loc[RF, 'FP'] < ho.loc[LR, 'FP']

V = {
    'PREV': '%.2f' % summ['prevalence_pct'],
    'LR_REC': f4(cv.loc[LR, 'Recall']), 'TOP_AUC': f4(auc.max()), 'RF_ACC': f4(cv.loc[RF, 'Accuracy']),
    'RF_REC': f4(cv.loc[RF, 'Recall']), 'AUC_MIN': f4(auc.min()), 'AUC_SPAN': f4(auc.max() - auc.min()),
    'TOP4_MIN': f4(auc.drop(DT).min()), 'TOP4_SPAN': f4(auc.drop(DT).max() - auc.drop(DT).min()),
    'ACC_GAP': '%.1f' % (100 * (cv.loc[RF, 'Accuracy'].round(4) - cv.loc[LR, 'Accuracy'].round(4))),
    'ABL_B': f4(abl[0] - abl[1]), 'ABL_FAM': f4(abl[1] - abl[2]), 'ABL_WAIST': f4(abl[2] - abl[3]),
    'ABL_TOTAL': f4(abl[0] - abl[3]), 'ABL_REL': '%.1f' % (100 * (abl[0] - abl[3]) / abl[0]),
    'HO_N': n0(summ['holdout_n']), 'HO_POS': n0(summ['holdout_positive']),
    'LR_TP': n0(ho.loc[LR, 'TP']), 'LR_FN': n0(ho.loc[LR, 'FN']), 'LR_FP': n0(ho.loc[LR, 'FP']),
    'RF_TP': n0(ho.loc[RF, 'TP']), 'RF_FN': n0(ho.loc[RF, 'FN']), 'RF_FP': n0(ho.loc[RF, 'FP']),
    'RF_PREC': f3(ho.loc[RF, 'TP'] / (ho.loc[RF, 'TP'] + ho.loc[RF, 'FP'])),
    'RF_HOACC': f3((ho.loc[RF, 'TP'] + ho.loc[RF, 'TN']) / summ['holdout_n']),
    'FN_DIFF': n0(ho.loc[RF, 'FN'] - ho.loc[LR, 'FN']),
    'MISS_PCT': '%.0f' % (100 * (ho.loc[RF, 'FN'] / ho.loc[LR, 'FN'] - 1)),
    'HO_LR': f4(ho.loc[LR, 'ROC-AUC']), 'HO_RF': f4(ho.loc[RF, 'ROC-AUC']), 'HO_XGB': f4(ho.loc[XGB, 'ROC-AUC']),
    'HO_DT': f4(ho.loc[DT, 'ROC-AUC']),
}
_lr = pd.read_csv(os.path.join(RES, 'table5_ablation_logistic.csv'))['ROC-AUC'].round(4)
assert _lr[0] > _lr[3]
V['SD_MAX'] = f4(SD_MAX)
V['SD_RATIO'] = '%.1f' % SD_RATIO
V['ABL_LR'] = f4(_lr[0] - _lr[3])
V['HO_SVM'] = f4(ho.loc[SVM, 'ROC-AUC'])
assert ho['ROC-AUC'].idxmax() in (LR, SVM) and abs(ho.loc[LR, 'ROC-AUC'] - ho.loc[SVM, 'ROC-AUC']) < 0.001
# Configuration C -> D: state honestly whether dropping waist/hip costs anything
if abl[3] >= abl[2]:
    V['WAIST_SENTENCE'] = ('Configuration D performs no worse than C (' + f4(abl[3]) + ' against ' + f4(abl[2]) +
                           ', a difference well inside the fold-to-fold variation) despite using fewer attributes')
else:
    V['WAIST_SENTENCE'] = 'Moving from Configuration C to D costs a further ' + f4(abl[2] - abl[3]) + ' only'

# ----------------------------------------------------------------- helpers
def run(text, i=False, b=False, sz=None, sup=False, font=None):
    rpr = ''
    if font: rpr += '<w:rFonts w:ascii="%s" w:hAnsi="%s" w:cs="%s"/>' % (font, font, font)
    if b: rpr += '<w:b/><w:bCs/>'
    if i: rpr += '<w:i/><w:iCs/>'
    if sz: rpr += '<w:sz w:val="%d"/><w:szCs w:val="%d"/>' % (sz, sz)
    if sup: rpr += '<w:vertAlign w:val="superscript"/>'
    rpr = '<w:rPr>%s</w:rPr>' % rpr if rpr else ''
    return '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>' % (rpr, esc(text))


class Raw(str):
    """Pre-built XML that must not be escaped."""


def T(content, **kw):
    """Text with *italic* markup, or a list mixing such strings and Raw XML."""
    if isinstance(content, (list, tuple)):
        return ''.join(c if isinstance(c, Raw) else T(c, **kw) for c in content)
    out = []
    for n, part in enumerate(content.split('*')):
        if part:
            out.append(run(part, i=(n % 2 == 1), **kw))
    return ''.join(out)


def p(style, content='', ppr='', **kw):
    st = '<w:pStyle w:val="%s"/>' % style if style else ''
    return '<w:p><w:pPr>%s%s</w:pPr>%s</w:p>' % (st, ppr, T(content, **kw))


def body(content, before=0, keep=False):
    return p('BodyText', content, ('<w:keepNext/>' if keep else '') + ('<w:spacing w:before="%d"/>' % before if before else ''))


H1 = lambda t: p('Heading1', t)
H2 = lambda t: p('Heading2', t)
bullet = lambda t: p('bulletlist', t)

# ----------------------------------------------------------------- math (OMML)
MF = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'


def mr(t, upright=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if upright else ''
    return '<m:r>%s%s<m:t xml:space="preserve">%s</m:t></m:r>' % (sty, MF, esc(t))


CTRL = '<m:ctrlPr>%s</m:ctrlPr>' % MF.replace('<w:rPr>', '<w:rPr>').replace('</w:rPr>', '<w:i/></w:rPr>')
frac = lambda n, d: '<m:f><m:fPr>%s</m:fPr><m:num>%s</m:num><m:den>%s</m:den></m:f>' % (CTRL, n, d)
sub = lambda e, s: '<m:sSub><m:sSubPr>%s</m:sSubPr><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>' % (CTRL, e, s)
sup = lambda e, s: '<m:sSup><m:sSupPr>%s</m:sSupPr><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>' % (CTRL, e, s)
paren = lambda e: '<m:d><m:dPr>%s</m:dPr><m:e>%s</m:e></m:d>' % (CTRL, e)
hat = lambda e: '<m:acc><m:accPr><m:chr m:val="&#x0302;"/>%s</m:accPr><m:e>%s</m:e></m:acc>' % (CTRL, e)


def nsum(lo, hi, e):
    return ('<m:nary><m:naryPr><m:chr m:val="&#x2211;"/><m:limLoc m:val="undOvr"/>%s</m:naryPr>'
            '<m:sub>%s</m:sub><m:sup>%s</m:sup><m:e>%s</m:e></m:nary>') % (CTRL, lo, hi, e)


def imath(inner):
    """Inline equation inside running text."""
    return Raw('<m:oMath>%s</m:oMath>' % inner)


_eq_no = [0]


def equation(inner):
    """Display equation, centred, with the number flush right (Word '#' equation-array form)."""
    _eq_no[0] += 1
    num = '<m:r>%s<m:t>#</m:t></m:r>' % MF + mr('(%d)' % _eq_no[0], upright=True)
    return ('<w:p><w:pPr><w:pStyle w:val="equation"/><w:spacing w:before="120" w:after="120"/></w:pPr>'
            '<m:oMathPara><m:oMath><m:eqArr><m:eqArrPr><m:maxDist m:val="1"/>%s</m:eqArrPr>'
            '<m:e>%s%s</m:e></m:eqArr></m:oMath></m:oMathPara></w:p>') % (CTRL, inner, num)


# ----------------------------------------------------------------- tables
BORDERS = ''.join('<w:%s w:val="single" w:sz="2" w:space="0" w:color="auto"/>' % s
                  for s in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'))


def cell(width, content, style='tablecopy', jc='center'):
    lines = content if isinstance(content, list) else [content]
    runs = ''
    for k, line in enumerate(lines):
        if k: runs += '<w:r><w:br/></w:r>'
        runs += T(line)
    return ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            '<w:p><w:pPr><w:pStyle w:val="%s"/><w:keepNext/><w:jc w:val="%s"/></w:pPr>%s</w:p></w:tc>') % (width, style, jc, runs)


def table(caption, widths, header, rows, first_left=True, footnote=None):
    x = [p('tablehead', caption, '<w:keepNext/>')]
    grid = ''.join('<w:gridCol w:w="%d"/>' % w for w in widths)
    t = ('<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>%s</w:tblBorders>'
         '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="50" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tblCellMar>'
         '<w:tblLook w:val="0000" w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="0"/>'
         '</w:tblPr><w:tblGrid>%s</w:tblGrid>') % (sum(widths), BORDERS, grid)
    t += ('<w:tr><w:trPr><w:cantSplit/><w:trHeight w:val="240"/><w:tblHeader/><w:jc w:val="center"/></w:trPr>%s</w:tr>'
          % ''.join(cell(w, h, 'tablecolhead') for w, h in zip(widths, header)))
    for r in rows:
        cells = ''.join(cell(w, c, jc=('left' if (k == 0 and first_left) else 'center'))
                        for k, (w, c) in enumerate(zip(widths, r)))
        t += '<w:tr><w:trPr><w:cantSplit/><w:trHeight w:val="240"/><w:jc w:val="center"/></w:trPr>%s</w:tr>' % cells
    k = t.rfind('<w:keepNext/>') if not footnote else -1
    if k >= 0: t = t[:k] + t[k:].replace('<w:keepNext/>', '')  # last row need not keep with next
    x.append(t + '</w:tbl>')
    if footnote:
        x.append(p('tablefootnote', footnote))
    return ''.join(x)


# ----------------------------------------------------------------- figures
IMAGES = []  # (rId, filename)


def figure(fname, width_in, caption):
    rid = 'rId%d' % (100 + len(IMAGES))
    IMAGES.append((rid, fname))
    w, h = Image.open(os.path.join(FIGS, fname)).size
    cx = int(width_in * 914400); cy = int(cx * h / w)
    n = len(IMAGES)
    drawing = (
        '<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="%d" cy="%d"/>'
        '<wp:docPr id="%d" name="Figure %d" descr="%s"/><wp:cNvGraphicFramePr>'
        '<a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr>'
        '<pic:cNvPr id="%d" name="%s"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="%s"/>'
        '<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
        '<a:ext cx="%d" cy="%d"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
    ) % (cx, cy, n, n, esc(caption[:120], {'"': '&quot;'}), n, fname, rid, cx, cy)
    pic = '<w:p><w:pPr><w:keepNext/><w:spacing w:before="120"/><w:jc w:val="center"/></w:pPr>%s</w:p>' % drawing
    return pic + p('figurecaption', caption)


# ----------------------------------------------------------------- page setup (verbatim from the IEEE A4 template)
PG = '<w:pgSz w:w="11906" w:h="16838" w:code="9"/>'
SECT_TITLE = ('<w:sectPr><w:footerReference w:type="first" r:id="rId8"/>' + PG +
              '<w:pgMar w:top="540" w:right="893" w:bottom="1440" w:left="893" w:header="720" w:footer="720" w:gutter="0"/>'
              '<w:cols w:space="720"/><w:titlePg/><w:docGrid w:linePitch="360"/></w:sectPr>')
SECT_AUTH = ('<w:sectPr><w:type w:val="continuous"/>' + PG +
             '<w:pgMar w:top="450" w:right="893" w:bottom="1440" w:left="893" w:header="720" w:footer="720" w:gutter="0"/>'
             '<w:cols w:num="%d" w:space="720"/><w:docGrid w:linePitch="360"/></w:sectPr>')
SECT_BODY = ('<w:sectPr><w:type w:val="continuous"/>' + PG +
             '<w:pgMar w:top="1080" w:right="907" w:bottom="1440" w:left="907" w:header="720" w:footer="720" w:gutter="0"/>'
             '<w:cols w:num="2" w:space="360"/><w:docGrid w:linePitch="360"/></w:sectPr>')


def author_cell(lines, width):
    """One author block: [name, dept, organisation lines..., city, email]; dept/organisation in italics as in the template."""
    r, last = '', len(lines) - 1
    for k, line in enumerate(lines):
        if k: r += '<w:r><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr><w:br/></w:r>'
        r += run(line, i=(0 < k < last - 1), sz=18)
    ppr = ('<w:pStyle w:val="Author"/><w:keepLines/><w:spacing w:before="0" w:after="0"/>'
           '<w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>')
    return ('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr><w:p><w:pPr>%s</w:pPr>%s</w:p></w:tc>') % (width, ppr, r)


def author_row(authors):
    """A row of author blocks as a borderless full-width table, so every block stays whole and
    the blocks line up identically in every version of Word (columns can re-flow; cells cannot)."""
    total = 11906 - 2 * 893
    w = total // len(authors)
    none = ''.join('<w:%s w:val="nil"/>' % s for s in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'))
    return ('<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>%s</w:tblBorders>'
            '<w:tblLayout w:type="fixed"/><w:tblLook w:val="0000"/></w:tblPr><w:tblGrid>%s</w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>%s</w:tr></w:tbl>') % (
        w * len(authors), none, ''.join('<w:gridCol w:w="%d"/>' % w for _ in authors),
        ''.join(author_cell(a, w) for a in authors))


def gap(points, sect=''):
    """Thin spacer paragraph (also used to carry a section break)."""
    return ('<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="0" w:after="0" w:line="%d" w:lineRule="exact"/>'
            '<w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr>%s</w:pPr></w:p>') % (points * 20, sect)


# ================================================================= CONTENT
B = []
B.append('<w:p><w:pPr><w:pStyle w:val="papertitle"/><w:spacing w:before="100" w:beforeAutospacing="1" w:after="100" w:afterAutospacing="1"/>'
         '<w:rPr><w:kern w:val="48"/></w:rPr></w:pPr><w:r><w:rPr><w:kern w:val="48"/></w:rPr><w:t>'
         'Early Diabetes Prediction Using Machine Learning on Non-Invasive Questionnaire Attributes: '
         'A Comparative Study on an NFHS-5-Schema Synthetic Cohort</w:t></w:r></w:p>')

AFFIL = ['Nitte Meenakshi Institute of Technology (NMIT),', 'Nitte (Deemed to be University)', 'Bangalore, Karnataka, India']
STUDENT = ['Dept. of Computer Science & Eng.'] + AFFIL
B.append(gap(6))
B.append(author_row([                                   # row 1: three blocks
    ['Chaitra Nayak J', 'Dept. of CS&E'] + AFFIL + ['chaitranayak1012@gmail.com'],
    ['Mohnish Mathur'] + STUDENT + ['mathur.mohnish.2005@gmail.com'],
    ['Subrahm Mogavira'] + STUDENT + ['subrahm729@gmail.com'],
]))
B.append(gap(16))
B.append(author_row([                                   # row 2: two blocks, centred in the two halves of the page
    ['Rudraksh Tiwari'] + STUDENT + ['rudraksh78779@gmail.com'],
    ['Muhammad Azhaan Shariq'] + STUDENT + ['azhaanshariq355@gmail.com'],
]))
B.append(gap(14, SECT_TITLE))                           # ends the single-column title/author section

B.append('<w:p><w:pPr><w:pStyle w:val="Abstract"/><w:rPr><w:i/><w:iCs/></w:rPr></w:pPr>' + run('Abstract', i=True) + run(
    '—Diabetes mellitus requires timely identification, yet many cases in India remain undiagnosed because conventional screening depends on laboratory blood tests. This paper presents and demonstrates a comparative machine learning framework for early diabetes risk prediction that uses only non-invasive attributes: demographic, anthropometric, lifestyle and self-reported history variables, with no blood glucose, serum insulin or pregnancy-related input. Because access to real National Family Health Survey (NFHS-5) microdata is pending, the framework is demonstrated on a synthetic dataset of 100,000 records generated on the NFHS-5 variable schema and calibrated to published Indian epidemiological parameters; the reported figures therefore characterise the framework on this cohort and are not clinical estimates. Five supervised classifiers, namely Logistic Regression, Decision Tree, Random Forest, Support Vector Machine (SVM) and Extreme Gradient Boosting (XGBoost), are trained under stratified five-fold cross-validation and compared using accuracy, precision, recall, F1-score and the area under the Receiver Operating Characteristic curve (ROC-AUC). Because the prevalence is ⟦PREV⟧%, model selection is based on recall rather than accuracy. Logistic Regression achieves the highest recall (⟦LR_REC⟧) and shares the highest ROC-AUC (⟦TOP_AUC⟧) with the linear SVM, whereas Random Forest attains the highest accuracy (⟦RF_ACC⟧) but the lowest recall (⟦RF_REC⟧). SHapley Additive exPlanations (SHAP) provide global and per-instance explanation, and a progressive feature ablation measures the cost of removing clinically derived attributes, which is ⟦ABL_TOTAL⟧ ROC-AUC on this cohort. The pipeline is fully reproducible and accepts real survey microdata without modification.') + '</w:p>')
B.append(p('Keywords', 'Keywords—diabetes prediction, machine learning, non-invasive screening, synthetic data, NFHS-5, '
           'logistic regression, random forest, XGBoost, explainable AI, SHAP, feature ablation, class imbalance, ROC-AUC'))

# ---- I
B.append(H1('Introduction'))
B.append(body('Diabetes mellitus is one of the major chronic diseases affecting individuals worldwide. It is characterized by elevated blood glucose levels and can result in severe complications when not identified and managed appropriately. Early detection is important because timely intervention and lifestyle modification can reduce the progression and impact of diabetes-related complications. The ICMR-INDIAB national cross-sectional study reports a diabetes prevalence of approximately 11.4% among Indian adults [1], and analysis of the NFHS-5 national survey indicates that a substantial share of these cases remains undiagnosed [2].'))
B.append(body('Diagnosis relies on clinical evaluation and laboratory investigation, which are reliable but require access to healthcare facilities. Many published models are trained on datasets whose dominant predictors are laboratory measurements such as plasma glucose and serum insulin; a patient who has already had the blood test needed to supply those inputs has effectively been diagnosed, which reduces the incremental value of the prediction and confines screening to individuals who already reach a clinic.'))
B.append(body('This study therefore asks how much predictive discrimination can be retained using only non-invasive attributes that a respondent can provide through a short questionnaire and basic self-measurement. Twenty-four such attributes are used, spanning demographics, anthropometry, lifestyle, diet, sleep, family history and self-reported hypertension; none requires a blood sample, a laboratory procedure or pregnancy-related information, so the model applies to patients of either sex.'))
B.append(body('Because access to real NFHS-5 microdata was pending, the experiments use a synthetic dataset of 100,000 records generated on the NFHS-5 variable schema and calibrated to published Indian epidemiological parameters, an established practice in health informatics when access is restricted [3]. Real microdata can later replace the input file without altering the analysis pipeline.'))
B.append(body('Five algorithms are investigated: Logistic Regression (an interpretable linear baseline), Decision Tree (rule-based), Random Forest (an ensemble of decision trees [4]), Support Vector Machine (SVM; an optimal separating boundary) and Extreme Gradient Boosting (XGBoost; sequential gradient boosting [5]).'))
B.append(body('The main contributions of this study are:'))
B.append(bullet('A diabetes risk prediction framework that requires no blood-test or laboratory-derived input attribute.'))
B.append(bullet('Construction and validation of a 100,000-record synthetic dataset on the NFHS-5 variable schema, calibrated to Indian epidemiological parameters.'))
B.append(bullet('Comparative evaluation of five supervised classifiers under stratified five-fold cross-validation (mean ± standard deviation), with model selection on recall and ROC-AUC rather than accuracy.'))
B.append(bullet('Explainability using SHAP, and a progressive feature ablation quantifying the ROC-AUC cost of removing clinically derived attributes in stages.'))

# ---- II
B.append(H1('Related Work'))
B.append(body('Machine learning has been widely investigated for diabetes prediction. A recent systematic review of 155 AI-based diabetes prediction studies summarises the dominant algorithms, evaluation practices and explainability techniques in this field [6].'))
B.append(body('Logistic Regression is a common interpretable baseline, although its linear decision boundary limits nonlinear modelling. Decision Trees provide rule-based nonlinear classification but overfit easily. Random Forest addresses this by aggregating many trees [4], and a combined Random Forest classifier has been applied to diabetes classification with attention to class imbalance and feature redundancy [7]. XGBoost builds trees sequentially, using regularisation to control model complexity [5].'))
B.append(body('Several studies compare multiple classifiers under a common protocol. An end-to-end pipeline comparing nine classifiers with resampling and SHapley Additive exPlanations (SHAP) explainability has been reported [8], and bagging, boosting and ensemble classifiers have been evaluated with synthetic minority oversampling for diabetes risk prediction [9]. Reduced and interpretable feature sets have also been investigated as a route to scalable prediction [10].'))
B.append(body('Explainability has become a standard component of recent work. Calibrated risk prediction combining Random Forest, XGBoost and LightGBM with SHAP explanations has been proposed [11], and eighteen machine learning models have been benchmarked on national survey data with stratified cross-validation and SHAP interpretation [12]. Deployment-oriented systems have also appeared, including IoT-enabled prediction architectures [13], a Streamlit-deployed pipeline built on the DiaHealth dataset [14], and an online risk prediction framework with a conversational assistant [15]. A two-stage approach for early type 2 diabetes risk prediction using symptom-based and demographic information has recently been reported [16]. An earlier machine learning approach to early detection and intervention in diabetes has been presented by some of the present authors [17].'))
B.append(body('Three supporting techniques recur in this literature and are used here. Synthetic minority over-sampling (SMOTE) [18] balances the classes by interpolating minority samples. The Indian Diabetes Risk Score is a simplified non-laboratory screening instrument for undiagnosed diabetes in India [19], whose performance has been evaluated on the national ICMR-INDIAB population [20]. SHAP [21] attributes a model’s output to its input features and underlies the explainability analyses cited above.'))
B.append(body('Two observations motivate the present study. First, much of this literature retains laboratory-derived or physician-diagnosed attributes throughout, so the resulting models still depend on clinical contact. Second, although explainability is now common, the predictive cost of removing clinically derived attributes is rarely quantified. This study addresses both points through a strictly non-invasive attribute set and a progressive ablation experiment.'))

# ---- III
B.append(H1('Dataset Description'))
B.append(H2('Nature and Provenance of the Data'))
B.append(body('The dataset used in this study is synthetic. It consists of 100,000 records generated on the variable schema of the Indian National Family Health Survey (NFHS-5) using published Indian epidemiological parameters. It is not real NFHS-5 microdata. Synthetic generation was adopted because the formal data request for real NFHS-5 microdata was pending during the study period; this practice is well established in health informatics when access to real records is restricted [3].'))
B.append(H2('Attribute Groups'))
B.append(body('The 24 input attributes comprise demographic variables (age, sex, residence, education, wealth index); anthropometric variables (height, weight, body mass index, waist and hip circumference, waist–hip ratio); lifestyle variables (physical activity, smoked and smokeless tobacco, alcohol, sleep duration); dietary frequency (fried food, aerated drinks, vegetables, fruits, pulses, milk and curd); and history (family history of diabetes, self-reported hypertension).'))
B.append(body('No attribute requires a blood sample, a laboratory procedure or pregnancy-related information. Self-reported hypertension is recorded separately because it is the only clinically derived attribute, which allows it to be withdrawn during the ablation experiment described in Section VII-E.'))
B.append(H2('Generation Procedure'))
B.append(body('Risk was constructed from established epidemiology using a latent logistic model containing deliberate nonlinearity and interaction, so that the classification task is realistically difficult rather than trivially separable. Specifically, the age effect accelerates beyond 40 years, Asian-specific central-obesity cut-offs (waist > 90 cm for men, > 80 cm for women) introduce threshold effects, a BMI × family-history term introduces non-additive risk, and an unobserved frailty term plus 4% symmetric label noise prevent perfect separability. All bounded variables were produced by rejection sampling rather than clipping, so no variable accumulates an artificial spike at its minimum or maximum. Generation used a fixed random seed, making the dataset fully reproducible. Table I summarises the dataset and the experimental setup.'))
B.append(table('Dataset Summary and Experimental Setup', [1900, 2900], ['Parameter', 'Description'], [
    ['Data source', 'Synthetic (NFHS-5 variable schema)'],
    ['Total records', '100,000'],
    ['Input attributes', '24 (all non-invasive)'],
    ['Age range', '18–79 years'],
    ['Diabetes prevalence', '⟦PREV⟧%'],
    ['Validation', 'Stratified 5-fold cross-validation'],
    ['Random seed', '42'],
]))
B.append(H2('Dataset Validation'))
B.append(body('Before modelling, the generated file was audited for integrity and plausibility. A round-trip reload confirmed that no categorical label was reinterpreted, and the audit found zero missing values, zero duplicate records and no constant columns, with body mass index consistent with weight and height. Marginal distributions were compared against published Indian figures (Table II).'))
B.append(table('Epidemiological Plausibility of the Synthetic Cohort', [2600, 1100, 1100],
               ['Indicator', 'Dataset', 'Published'], [
    ['Diabetes prevalence (%)', '%.2f' % pl['Diabetes prevalence (%)'], '11.4 [1]'],
    ['Hypertension prevalence (%)', '%.1f' % pl['Hypertension prevalence (%)'], '35.5 [1]'],
    ['Family history of diabetes (%)', '%.1f' % pl['Family history of diabetes (%)'], '21.0'],
    ['Mean body mass index (kg/m²)', '%.1f' % pl['Mean body mass index (kg/m2)'], '23.0'],
    ['Urban residence (%)', '%.1f' % pl['Urban residence (%)'], '35.0'],
]))

# ---- IV
B.append(H1('Data Preprocessing'))
B.append(body('Categorical variables were one-hot encoded, producing 27 encoded features from the 24 raw attributes, and numerical features were standardised to zero mean and unit variance, which matters particularly for Logistic Regression and SVM because their optimisation and margin calculations depend on feature magnitude.'))
B.append(body('The target class is imbalanced (⟦PREV⟧% positive). Synthetic minority oversampling [18] alters the training distribution and hence the calibration of predicted probabilities, so class weighting was used instead: each classifier received balanced class weights, and XGBoost a corresponding positive-class scaling factor. This preserves the empirical class prior while penalising errors on the minority class.'))
B.append(body('Evaluation used stratified five-fold cross-validation, which preserves the class ratio in every fold, with results reported as mean ± standard deviation so that differences smaller than the fold-to-fold variation are not claimed as improvements. A separate stratified 80:20 hold-out split produced the confusion matrices in Section VII-B.'))

# ---- V
B.append(H1('Proposed Methodology'))
B.append(body('The proposed framework is shown in Fig. 1. The synthetic NFHS-5-schema dataset is first validated for integrity and plausibility (Section III-D) and then preprocessed: categorical attributes are one-hot encoded and numerical attributes are standardised. The processed data enter a stratified five-fold cross-validation loop in which the five classifiers are trained independently under identical conditions, with class weighting to handle the ⟦PREV⟧% prevalence, and are evaluated on accuracy, precision, recall, F1-score and ROC-AUC. SHAP explainability and a progressive ablation of clinically derived attributes are then applied, and the operating model is finally selected on recall.'))
B.append(figure('fig1_methodology.png', 3.3, 'Proposed methodology: validation and preprocessing, stratified five-fold cross-validation of five classifiers, performance evaluation, SHAP explainability, progressive ablation and recall-based model selection.'))

B.append(H2('Logistic Regression'))
B.append(body('Logistic Regression is used as a baseline binary classification algorithm. It estimates the probability that an observation belongs to the positive class using the sigmoid function', keep=True))
B.append(equation(mr('P') + paren(mr('Y=1') + mr('∣') + mr('X')) + mr('=') +
                  frac(mr('1'), mr('1+') + sup(mr('e'), mr('−z')))))
X = lambda s: sub(mr('X'), mr(s))
Bt = lambda s: sub(mr('β'), mr(s))
B.append(p('BodyText', [
    'where ', imath(mr('z=') + Bt('0') + mr('+') + Bt('1') + X('1') + mr('+⋯+') + Bt('n') + X('n')),
    ' is the linear predictor, ', imath(X('1') + mr(',…,') + X('n')), ' are the input features and ',
    imath(Bt('0') + mr(',…,') + Bt('n')),
    ' are the learned coefficients. The predicted probability in (1) is converted into a binary class using a classification threshold. Logistic Regression provides an interpretable baseline against which the nonlinear and ensemble models can be compared.'],
    '<w:ind w:firstLine="0"/>'))
B.append(H2('Decision Tree'))
B.append(body('Decision Tree performs classification by recursively dividing the dataset into smaller subsets based on feature values. At each internal node, the feature and splitting condition that minimise the Gini impurity of the resulting subsets are selected, which maximises the separation between the target classes. Tree depth and minimum leaf size were constrained to limit overfitting.'))
B.append(H2('Random Forest'))
B.append(body('Random Forest is an ensemble algorithm that combines multiple Decision Trees, each trained on a randomly selected subset of observations and features [4]. For classification, the final prediction is the majority vote of the individual trees.'))
B.append(H2('Support Vector Machine'))
B.append(body('Support Vector Machine identifies an optimal decision boundary separating the classes: a hyperplane defined by a weight vector and a bias, chosen so that the margin between the hyperplane and the support vectors is maximised.'))
B.append(body('A kernel SVM scales between O(n²) and O(n³) in the number of observations, which is intractable at 100,000 records, so a linear kernel was used; this constrains the SVM to a linear decision boundary.'))
B.append(H2('XGBoost'))
B.append(body('XGBoost constructs decision trees sequentially, each new tree reducing the residual error of the existing ensemble [5]. Its regularised objective is', keep=True))
yi = sub(mr('y'), mr('i')); yhat = sub(hat(mr('y')), mr('i')); fk = sub(mr('f'), mr('k'))
B.append(equation(mr('Obj', True) + mr('=') + nsum(mr('i=1'), mr('n'), mr('L') + paren(yi + mr(',') + yhat)) +
                  mr('+') + nsum(mr('k=1'), mr('K'), mr('Ω') + paren(fk))))
B.append(p('BodyText', [
    'where ', imath(mr('L')), ' is the loss between the true label ', imath(yi), ' and the prediction ', imath(yhat),
    ' over the ', imath(mr('n')), ' training records, and ', imath(mr('Ω')),
    ' is the regularisation term controlling the complexity of each of the ', imath(mr('K')), ' trees ', imath(fk), '.'],
    '<w:ind w:firstLine="0"/>'))

# ---- VI
B.append(H1('Evaluation Metrics'))
B.append(H2('Confusion Matrix'))
B.append(body('The confusion matrix tabulates predicted against actual classes: true positives (TP) and true negatives (TN) are correctly classified diabetic and non-diabetic cases, while false positives (FP) and false negatives (FN) are non-diabetic cases classified as diabetic and diabetic cases classified as non-diabetic, respectively. All metrics in this section are derived from these four counts.'))
B.append(H2('Accuracy, Precision, Recall and F1-Score'))
B.append(body('Accuracy is the proportion of correct predictions, (TP + TN)/(TP + TN + FP + FN), and precision is the proportion of predicted positives that are truly diabetic, TP/(TP + FP). Recall is the proportion of diabetic cases detected, and the F1-score is the harmonic mean of precision and recall:', keep=True))
up = lambda s: mr(s, True)
B.append(equation(up('Recall') + mr('=') + frac(up('TP'), up('TP') + mr('+') + up('FN'))))
B.append(equation(up('F1') + mr('=2×') + frac(up('Precision') + mr('×') + up('Recall'),
                                                   up('Precision') + mr('+') + up('Recall'))))
B.append(body('Recall, given by (3), is the deciding metric: in screening, a false negative leaves a diabetic individual undiagnosed, whereas a false positive results only in a confirmatory test, so accuracy alone is inadequate at ⟦PREV⟧% prevalence.'))
B.append(H2('ROC Curve and AUC'))
B.append(body('The Receiver Operating Characteristic (ROC) curve plots the true positive rate, which is identical to recall in (3), against the false positive rate, FP/(FP + TN), as the classification threshold is varied. The Area Under the Curve (AUC) summarises the curve into a single threshold-independent value, allowing the five models to be compared without committing to one operating point.'))

# ---- VII
B.append(H1('Experimental Results'))
B.append(H2('Cross-Validated Model Comparison'))
B.append(body('Table III reports the cross-validated performance of the five classifiers, using the metrics defined in Section VI. All values are means over five stratified folds, with standard deviations.'))
pm = lambda m, s: [m, '± ' + s]
B.append(table('Model Comparison, Stratified 5-Fold Cross-Validation (Mean ± SD)', [1480, 830, 830, 830, 890],
               ['Model', 'Accuracy', 'Recall', 'F1-Score', 'ROC-AUC'], [
    [m] + [pm(f4(cv.loc[m, c]), f4(cv.loc[m, c + ' SD'])) for c in ('Accuracy', 'Recall', 'F1-Score', 'ROC-AUC')]
    for m in (LR, DT, SVM, RF, XGB)
]))
B.append(body('Two results stand out. First, ROC-AUC spans only ⟦AUC_MIN⟧ to ⟦TOP_AUC⟧, and apart from the Decision Tree the models lie within ⟦TOP4_SPAN⟧ of one another (⟦TOP4_MIN⟧ to ⟦TOP_AUC⟧), only about ⟦SD_RATIO⟧ times the largest fold-to-fold standard deviation among them (⟦SD_MAX⟧), so the models are not sharply separated on ranking ability. Second, accuracy and recall move in opposite directions: Random Forest attains the highest accuracy (⟦RF_ACC⟧) with the lowest recall (⟦RF_REC⟧), because at ⟦PREV⟧% prevalence a model can raise accuracy simply by predicting the majority class more often.', before=160))
B.append(body('For reference, the Indian Diabetes Risk Score, a validated non-invasive clinical instrument, reports an ROC-AUC of approximately 0.698 for detecting undiagnosed diabetes [19], with subsequent national evaluation confirming comparable performance [20]. That figure was measured on real patients and is quoted only as context: the values in Table III come from a synthetic cohort and are not directly comparable with it.'))
B.append(H2('Confusion Matrix Analysis'))
B.append(body('Table IV reports the confusion matrices obtained on the stratified 20% hold-out partition, which contains ⟦HO_N⟧ observations of which ⟦HO_POS⟧ (⟦PREV⟧%) are diabetic.'))
B.append(table('Confusion Matrices on the Hold-Out Set (%s Observations)' % V['HO_N'], [1480, 640, 640, 640, 640, 820],
               ['Model', 'TN', 'FP', 'FN', 'TP', 'Precision'], [
    [m] + [n0(ho.loc[m, c]) for c in ('TN', 'FP', 'FN', 'TP')] + [f3(ho.loc[m, 'TP'] / (ho.loc[m, 'TP'] + ho.loc[m, 'FP']))]
    for m in (LR, DT, SVM, RF, XGB)
]))
B.append(body('The trade-off is explicit in the false-negative column of Table IV. Fig. 2 shows the hold-out confusion matrix of Logistic Regression, the selected model: it detects ⟦LR_TP⟧ of the ⟦HO_POS⟧ diabetic individuals and misses ⟦LR_FN⟧, at the cost of ⟦LR_FP⟧ false positives. Fig. 3 shows the same matrix for Random Forest, which issues far fewer positive predictions (⟦RF_FP⟧ false positives) and therefore reaches a precision of ⟦RF_PREC⟧ and an accuracy of ⟦RF_HOACC⟧, but detects only ⟦RF_TP⟧ diabetic individuals and misses ⟦RF_FN⟧, which is ⟦FN_DIFF⟧ more undetected cases than Logistic Regression in a cohort of ⟦HO_N⟧. In a screening application this is the less desirable behaviour.', before=160))
B.append(figure('fig2_cm_logreg.png', 2.3, 'Confusion matrix of Logistic Regression (selected model) on the 20% hold-out partition of the synthetic cohort.'))
B.append(figure('fig3_cm_rf.png', 2.3, 'Confusion matrix of Random Forest on the same partition: ⟦RF_FN⟧ diabetic cases missed against ⟦LR_FN⟧ for Logistic Regression.'))
B.append(H2('ROC-AUC Comparison'))
B.append(body('The ROC curves of the five classifiers are plotted on common axes in Fig. 4, using the hold-out partition. The legend reports the ROC-AUC obtained on that single partition (Logistic Regression ⟦HO_LR⟧, the linear SVM ⟦HO_SVM⟧, Random Forest ⟦HO_RF⟧, XGBoost ⟦HO_XGB⟧, Decision Tree ⟦HO_DT⟧). These are hold-out values and therefore differ slightly from the five-fold cross-validated means in Table III, which remain the figures quoted throughout the text.'))
B.append(figure('fig4_roc.png', 3.3, 'ROC curves of the five classifiers on the hold-out partition (legend: hold-out ROC-AUC).'))
B.append(body('The curves lie close together, confirming that ranking ability does not separate the models sharply on this non-invasive attribute set. This supports selecting the operating model on screening-relevant criteria rather than on AUC alone.'))
B.append(H2('Explainability Using SHAP'))
B.append(body('SHAP [21] was applied to the trained gradient-boosted model to obtain a global feature ranking and per-instance attributions; each feature receives a contribution to the difference between a prediction and the expected model output, decomposing a risk score into interpretable components.'))
B.append(body('The global ranking in Fig. 5 places age first, followed by family history of diabetes, self-reported hypertension, waist circumference and body mass index, with physical activity, wealth index and residence next and dietary frequency, sleep duration and tobacco use contributing smaller effects; this is consistent with the risk structure of the cohort and clinically plausible. At the individual level SHAP gives a signed contribution for every attribute of a respondent, turning an opaque score into a feature-level explanation. A SHAP ranking describes the trained model on this cohort and is not an estimate of causal effect.'))
B.append(figure('fig5_shap_ranking.png', 3.3, 'Global SHAP ranking of the twelve most influential attributes for the XGBoost model (mean absolute SHAP value on a 5,000-record hold-out sample).'))
B.append(H2('Progressive Feature Ablation'))
B.append(body('The principal experiment of this study quantifies how much predictive performance survives as clinically derived attributes are progressively withdrawn. Four configurations were evaluated with the XGBoost model under the same five-fold protocol, and the results are reported in Table V:'))
B.append(bullet('Configuration A: full attribute set.'))
B.append(bullet('Configuration B: self-reported hypertension removed.'))
B.append(bullet('Configuration C: family history additionally removed.'))
B.append(bullet('Configuration D: waist, hip and waist–hip ratio additionally removed, leaving only attributes obtainable without any measuring instrument or clinical contact.'))
B.append(table('Progressive Feature Ablation (Stratified 5-Fold Cross-Validation)', [1700, 740, 860, 680, 880],
               ['Configuration', 'Features', 'ROC-AUC', 'Recall', 'ROC-AUC Loss'], [
    [r['Configuration'], str(int(r['Features'])), f4(r['ROC-AUC']), f4(r['Recall']), ('—' if k == 0 else f4(abl[0] - abl[k]))]
    for k, r in ab.iterrows()
], footnote='ROC-AUC loss is the decrease relative to Configuration A.'))
B.append(body('Three findings emerge from Table V. Removing self-reported hypertension costs only ⟦ABL_B⟧ ROC-AUC; removing family history produces the largest single decrement, ⟦ABL_FAM⟧ relative to Configuration B; and the total cost of moving from the full attribute set to a configuration requiring no clinical contact and no physical measurement is only ⟦ABL_TOTAL⟧ ROC-AUC, about ⟦ABL_REL⟧% in relative terms.', before=160))
B.append(body('⟦WAIST_SENTENCE⟧, so on this cohort waist and hip measurements add little beyond body mass index, which suggests, subject to confirmation on real data, that a screening instrument may not need a measuring tape. The same pattern holds for the selected Logistic Regression model, whose ROC-AUC falls by ⟦ABL_LR⟧ between Configurations A and D.'))

# ---- VIII
B.append(H1('\u00a0Discussion and Limitations'))
B.append(body('Model choice is secondary to metric choice. The five classifiers span only ⟦AUC_SPAN⟧ ROC-AUC, and the four strongest only ⟦TOP4_SPAN⟧ (about ⟦SD_RATIO⟧ cross-validation standard deviations), whereas Random Forest leads on accuracy by ⟦ACC_GAP⟧ percentage points while missing ⟦MISS_PCT⟧% more diabetic cases. Logistic Regression is therefore selected on recall (⟦LR_REC⟧): it shares the highest ROC-AUC (⟦TOP_AUC⟧) with the linear SVM and remains interpretable through its coefficients, and its lower precision is accepted because a false positive leads only to a confirmatory test. On this cohort, withdrawing every clinically derived attribute costs only ⟦ABL_TOTAL⟧ ROC-AUC; whether the same holds for real respondents is the question the framework is built to answer once survey microdata are available.'))
B.append(body('The study has four limitations. First, and most significantly, the dataset is synthetic: although it is generated on the NFHS-5 variable schema and calibrated to published Indian epidemiological parameters, it is not real survey data, and the absolute figures must be re-established on real NFHS-5 microdata before any clinical claim is made. In particular, the outcome was generated from a latent logistic model, which favours linear classifiers and fixes the contribution of each attribute by construction, so the model ranking and the ablation result demonstrate the framework rather than establish facts about diabetes. Second, the SVM was restricted to a linear kernel for tractability at 100,000 records. Third, the probabilities were not formally calibrated and no subgroup analysis across sex, residence or wealth was performed. Fourth, all classifiers were compared at their default decision threshold; recall differences between models partly reflect where that threshold falls, and an operating point should be fixed at a matched specificity before deployment. A positive prediction is an indication for confirmatory laboratory testing, not a clinical diagnosis.'))

# ---- IX
B.append(H1('Conclusion'))
B.append(body('This study presented a comparative machine learning framework for early diabetes risk prediction using exclusively non-invasive attributes, and demonstrated it on a synthetic dataset of 100,000 records generated on the NFHS-5 variable schema.'))
B.append(body('Under stratified five-fold cross-validation, Random Forest achieved the highest accuracy (⟦RF_ACC⟧) but the lowest recall (⟦RF_REC⟧), whereas Logistic Regression achieved the highest recall (⟦LR_REC⟧) and shared the highest ROC-AUC (⟦TOP_AUC⟧); it was selected because a missed diabetic case is costlier than a false alarm. SHAP identified age, family history, self-reported hypertension and waist circumference as the dominant contributors.'))
B.append(body('In the progressive ablation, removing every clinically derived attribute reduced ROC-AUC by only ⟦ABL_TOTAL⟧ on this cohort, which motivates testing on real survey data whether useful diabetes-risk discrimination can be retained from questionnaire-style information alone.'))
B.append(body('Future work will replace the synthetic records with real NFHS-5 microdata once access is granted, benchmark the model directly against the Indian Diabetes Risk Score [19], [20], evaluate cross-population transfer between Indian and non-Indian cohorts, and integrate the selected model into a deployable service with probability calibration and subgroup evaluation.'))

# ---- References
B.append(p('Heading5', 'References'))
REFS = [
    'R. M. Anjana, R. Unnikrishnan, M. Deepa, et al., “Metabolic non-communicable disease health report of India: The ICMR-INDIAB national cross-sectional study (ICMR-INDIAB-17),” *The Lancet Diabetes & Endocrinology*, vol. 11, no. 7, pp. 474–489, 2023, doi: 10.1016/S2213-8587(23)00119-5.',
    'P. Sahadevan, V. K. Kamal, A. Sasidharan, B. S. Bagepally, D. Kumari, and A. Pal, “Prevalence and risk factors associated with undiagnosed diabetes in India: Insights from NFHS-5 national survey,” *Journal of Global Health*, vol. 13, Art. no. 04135, 2023, doi: 10.7189/jogh.13.04135.',
    'M. Rujas, R. M. Gomez del Moral Herranz, G. Fico, and B. Merino-Barbancho, “Synthetic data generation in healthcare: A scoping review of reviews on domains, motivations, and future applications,” *International Journal of Medical Informatics*, vol. 195, Art. no. 105763, 2025.',
    'L. Breiman, “Random forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.',
    'T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.',
    'S. Masood, M. A. Al-Bashrawi, M. A. Khan, and Y. K. Dwivedi, “From data to diagnosis: A systematic review on AI-driven approaches to diabetes prediction,” *Artificial Intelligence Review*, 2026, doi: 10.1007/s10462-025-11485-3.',
    'X. Wang, M. Zhai, Z. Ren, et al., “Exploratory study on classification of diabetes mellitus through a combined random forest classifier,” *BMC Medical Informatics and Decision Making*, vol. 21, Art. no. 105, 2021, doi: 10.1186/s12911-021-01471-4.',
    'Y. Barzegar, A. Barzegar, F. Bellini, F. D’Ascenzo, I. Gorelova, and P. Pisani, “Machine learning pipeline for early diabetes detection: A comparative study with explainable AI,” *Future Internet*, vol. 17, no. 11, Art. no. 513, 2025, doi: 10.3390/fi17110513.',
    'R. Asif, D. Upadhyay, M. Zaman, and S. Sampalli, “Enhancing diabetes risk prediction: A comparative evaluation of bagging, boosting, and ensemble classifiers with SMOTE oversampling,” *Informatics in Medicine Unlocked*, 2025.',
    'R. Shetty, A. Paul, A. P. Kumar, et al., “Early prediction of diabetes using a reduced and interpretable feature set with a scalable machine learning framework,” *Discover Artificial Intelligence*, vol. 6, Art. no. 400, 2026.',
    'D. Rossi, A. A. Citarella, F. De Marco, et al., “D.R.E.A.M: Diabetes risk via explainable AI modeling,” *Multimedia Tools and Applications*, 2026, doi: 10.1007/s11042-026-21240-7.',
    'D. Majcherek, A. Ciesielski, and P. Sobczak, “AI-driven analysis of diabetes risk determinants in U.S. adults: Exploring disease prevalence and health factors,” *PLOS ONE*, vol. 20, no. 9, Art. no. e0328655, 2025, doi: 10.1371/journal.pone.0328655.',
    'S. Mohsen, M. M. Abo-Zahhad, and A. S. Ibrahim, “An intelligent IoT-enabled healthcare system for diabetes prediction using machine learning algorithms,” *Discover Applied Sciences*, 2025, doi: 10.1007/s42452-025-08026-6.',
    'S. Adeyemi, M. Z. Iqbal, and M. G. M. Talukder, “Machine learning-based diabetes risk prediction via DiaHealth dataset with explainable AI and Streamlit deployment,” *Future Internet*, vol. 18, no. 6, Art. no. 331, 2026, doi: 10.3390/fi18060331.',
    'E. Maimaitijiang, M. Aihaiti, and Y. Mamatjan, “An explainable AI framework for online diabetes risk prediction with a personalized chatbot assistant,” *Electronics*, vol. 14, no. 18, Art. no. 3738, 2025, doi: 10.3390/electronics14183738.',
    'S. Majyambere, T. Lindgren, C. Twizere, and I. Ntakirutimana, “Early type 2 diabetes risk prediction using explainable machine learning in a two-stage approach,” *Frontiers in Digital Health*, vol. 8, Art. no. 1743619, 2026, doi: 10.3389/fdgth.2026.1743619.',
    'Chaitra Nayak J., R. Mohanty, and S. N. Prasad, “Revolutionizing diabetes prediction: A machine learning approach to early detection and intervention,” in *Proc. 2nd Asia Pacific Conf. Innovation in Technology (APCIT)*, 2025, doi: 10.1109/APCIT65661.2025.11411148.',
    'N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic minority over-sampling technique,” *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002, doi: 10.1613/jair.953.',
    'V. Mohan, R. Deepa, M. Deepa, S. Somannavar, and M. Datta, “A simplified Indian Diabetes Risk Score for screening for undiagnosed diabetic subjects,” *Journal of the Association of Physicians of India*, vol. 53, pp. 759–763, 2005.',
    'M. Deepa, N. Elangovan, U. Venkatesan, et al., “Evaluation of Madras Diabetes Research Foundation-Indian Diabetes Risk Score in detecting undiagnosed diabetes in the Indian population: Results from the ICMR-INDIAB population-based study (INDIAB-15),” *Indian Journal of Medical Research*, vol. 157, no. 4, pp. 239–249, 2023.',
    'S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017, pp. 4765–4774.',
]
for k, r in enumerate(REFS):
    # the last reference closes the two-column section, so Word balances the columns on the final page
    B.append(p('references', r, '<w:ind w:left="354" w:hanging="354"/>' + ('<w:jc w:val="left"/>' if 'APCIT' in r else '')
               + (SECT_BODY if k == len(REFS) - 1 else '')))
B.append('<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/><w:rPr><w:sz w:val="2"/></w:rPr></w:pPr></w:p>')

# ================================================================= PACKAGE
work = tempfile.mkdtemp(prefix='ieee_')
pkg = os.path.join(work, 'pkg')
shutil.copytree(TPL, pkg)

doc_path = os.path.join(pkg, 'word', 'document.xml')
d = open(doc_path, encoding='utf-8').read()
head = d[:d.index('<w:body>') + len('<w:body>')]
if 'xmlns:pic=' not in head:
    pass  # pic/a namespaces are declared locally on the drawing elements
xml = ''.join(B)
for k, v in V.items():
    xml = xml.replace('⟦%s⟧' % k, v)
assert '⟦' not in xml, 'unfilled placeholder'
SECT_END = SECT_BODY.replace('<w:cols w:num="2" w:space="360"/>', '<w:cols w:space="720"/>')
open(doc_path, 'w', encoding='utf-8').write(head + xml + SECT_END + '</w:body></w:document>')

os.makedirs(os.path.join(pkg, 'word', 'media'), exist_ok=True)
rels_path = os.path.join(pkg, 'word', '_rels', 'document.xml.rels')
rels = open(rels_path, encoding='utf-8').read()
rels = re.sub(r'<Relationship [^>]*Type="[^"]*/hyperlink"[^>]*/>', '', rels)  # template sample links
add = ''
for rid, fname in IMAGES:
    shutil.copy(os.path.join(FIGS, fname), os.path.join(pkg, 'word', 'media', fname))
    add += ('<Relationship Id="%s" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="media/%s"/>') % (rid, fname)
open(rels_path, 'w', encoding='utf-8').write(rels.replace('</Relationships>', add + '</Relationships>'))

ct_path = os.path.join(pkg, '[Content_Types].xml')
ct = open(ct_path, encoding='utf-8').read()
if 'Extension="png"' not in ct:
    ct = ct.replace('<Default ', '<Default Extension="png" ContentType="image/png"/><Default ', 1)
open(ct_path, 'w', encoding='utf-8').write(ct)

if os.path.exists(OUT):
    os.remove(OUT)
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(ct_path, '[Content_Types].xml')
    for root, _, files in os.walk(pkg):
        for f in files:
            full = os.path.join(root, f)
            arc = os.path.relpath(full, pkg).replace(os.sep, '/')
            if arc != '[Content_Types].xml':
                z.write(full, arc)
shutil.rmtree(work)
print('wrote', OUT, 'equations:', _eq_no[0], 'figures:', len(IMAGES))
