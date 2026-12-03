"""Verify the seven-minute exports against their notes, figures and research evidence."""
import ast
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
import unicodedata
from zipfile import ZipFile

import pymupdf
import numpy as np
from original_slides import verify_original_fidelity
from pptx import Presentation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'runs'
PARTS = ['Problem and Motivation', 'Hardening', 'Interpretation', 'Perturbation']
sources = {}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source(path):
    sources[str(path.relative_to(ROOT))] = digest(path)
    return json.loads(path.read_text())


def normalise(value):
    return ''.join(unicodedata.normalize('NFKC', value).split())


def check_text(page, strings):
    page_text = normalise(page.get_text())
    for text in strings:
        assert normalise(text) in page_text, (page.number + 1, text)


plan = source(HERE / 'storyline.json')
slides = source(HERE / 'slide-manifest.json')
assert len(slides) == len(plan['seconds']) == plan['main_slides'] == 26
assert sum(plan['seconds']) == 420 and min(plan['seconds']) > 0
assert [row['title'] for row in slides] == plan['order']
assert all('?' not in row['title'] for row in slides if row['kind'] != 'original')
assert [row['number'] for row in slides if row['kind']=='divider'] == [2,8,13,22]
assert slides[0]['title'] == 'Learning Neurally-Interpreted Programmatic Primitives'
assert [row['title'] for row in slides if row['kind'] == 'divider'] == plan['parts'] == PARTS
assert Counter(row['kind'] for row in slides) == {'cover': 1, 'divider': 4, 'content': 18, 'original': 3}
expected_content_pages = [[3],[4,5,6],[7],[9],[10],[11,12],[14],[15,16],[17],[18,19],[20],[21],[23],[24],[25],[26]]
assert [item['slides'] for item in plan['outline']] == expected_content_pages
assert [row['original_slide'] for row in slides if row['kind']=='original'] == [11,14,37]
fidelity = verify_original_fidelity(HERE/'presentation.pdf', HERE/'presentation.pptx', slides)
assert fidelity == source(HERE/'presentation.original-fidelity.json')
notes = (HERE/'speaker-notes.md').read_text()
assert '7:00' in notes

pptx = Presentation(HERE/'presentation.pptx')
assert len(pptx.slides) == len(slides)
assert pptx.core_properties.title == slides[0]['title']
with ZipFile(HERE/'presentation.pptx') as archive:
    assert not any(b'TargetMode="External"' in archive.read(rel)
                   for rel in archive.namelist() if rel.endswith('.rels'))
with pymupdf.open(HERE/'presentation.pdf') as pdf:
    assert len(pdf) == len(slides)
    assert pdf.metadata['title'] == slides[0]['title']
    assert [name for _, name, _ in pdf.get_toc()] == PARTS
    active_part = None
    for page, editable, row in zip(pdf, pptx.slides, slides, strict=True):
        if row['kind'] != 'original':
            assert tuple(page.rect)[2:] == (960.0, 540.0)
            assert 'NLI talk' not in page.get_text()
        check_text(page, [row['title']])
        assert row['notes'] in notes
        assert editable.notes_slide.notes_text_frame.text == row['notes']
        assert normalise(row['title']) in normalise(' '.join(
            shape.text for shape in editable.shapes if shape.has_text_frame))
        if row['kind'] == 'divider':
            active_part = row['title']
            check_text(page, [f'Part {PARTS.index(active_part) + 1}'])
        assert row['section'] == active_part
    counts = source(HERE/'assets/talk/numbers.json')['hardening_correct']
    factorial = source(RUN/'nli-hardening-factorial-20261116-v1/figures-20261117-v2/final-validation.json')
    modes = ('soft_program_soft_state', 'hard_program_soft_state', 'soft_program_hard_state', 'hard_program_hard_state')
    for i, group in enumerate(('baseline', 'program_hardening', 'state_hardening', 'all_hardening')):
        cells = factorial[group]['conditions']
        for j, mode in enumerate(modes):
            n = cells[mode]['correct']
            assert n == counts[group][j] and cells[mode]['queries'] == 15000
            # Inspect the individual table cell to guard against transposed modes.
            x = 289 + 149 * j
            y = 145 + 56 * (i + 1)
            value = pdf[9].get_textbox(pymupdf.Rect(x, y - 7, x + 147, y + 32))
            assert f'{100*n/15000:.2f}' in value, (group, mode, value)
    dictionary = RUN/'nli-minimum-phrase-vocabulary-20261202-v1'
    entries = source(dictionary/'dictionary.json')['phrases']
    assert source(dictionary/'rank-certificate.json')['rank'] == len(entries) == 16
    assert [entries[i] for i in (0, 3, 5, 13)] == [[0], [56], [84], [433]]
    probe = RUN/'primitive-semantics-phrasebook-20261203-v1'
    assert source(probe/'independent-score-audit.json')['all_saved_metrics_reproduced']
    scores = source(probe/'summary.json')['conditions']
    for pair, truth, expected in [('D13_D3','rotate2',1024), ('D13_D5','adjacent_swap',1022)]:
        score = scores[pair]['soft_state'][truth]
        assert score['lists'] * score['list_accuracy'] == expected
    rewrites = source(RUN/'nli-joint-library-20261203-v1/depth2/summary.json')
    assert rewrites['mapping']['18'] == [189,189] and rewrites['mapping']['134'] == [202,318]
    assert rewrites['vocabulary_including_skip'] == 13 and rewrites['partitions']['test_id']['lost_correct'] == 1
    probe = source(RUN/'primitive-semantics-executable-phrasebook-20261203-v1/independent-score-audit.json')
    assert probe['all_saved_scores_reproduced']
    rows = [r for r in probe['counts'].values() if r['binary']['agreement'] == 24]
    assert len(rows) == 1 and rows[0]['iid']['agreement'] == 1024
    assert (rows[0]['binary']['original_correct'], rows[0]['binary']['replacement_correct']) == (17,158)
    retained = []
    shown_rules = {}
    for x,count in [(74,8),(425,5)]:
        for i in range(count):
            y = 174 + 31*i
            cell = pdf[17].get_textbox(pymupdf.Rect(x,y-3,x+68,y+25)).strip()
            symbol, = ast.literal_eval(cell)
            retained.append(symbol)
            if x == 425:
                rule = pdf[17].get_textbox(pymupdf.Rect(681,y-3,886,y+25)).strip()
                if rule:
                    original,replacement = rule.split('→')
                    old, = ast.literal_eval(original.strip())
                    shown_rules[str(old)] = ast.literal_eval(replacement.strip())
                    assert symbol == shown_rules[str(old)][0]
    assert len(retained) == 13
    assert sorted(retained) == [0,*rewrites['retained_non_skip_ids']]
    assert shown_rules == {k:v for k,v in rewrites['mapping'].items() if int(k) not in retained}
    for split in ('val_id','test_id'):
        result = rewrites['partitions'][split]
        total = result['queries']
        check_text(pdf[17], [f"{total-result['changed_predictions']:,}/{total:,}"])
    length_fit = source(RUN/'nli-minimum-encoded-length-seed0-20261203-v1/summary.json')['conditions']
    header = pdf[18].get_textbox(pymupdf.Rect(356,122,886,153)).strip()
    assert header == 'Average program length'
    for row,variant in enumerate(('four_slots','skips_removed'),1):
        for left,right,budget in [(356,545,'0'),(545,715,'4'),(715,886,'8')]:
            result = length_fit[variant][budget]['partitions']['test_id']
            y = 157 + 48*row
            value = pdf[18].get_textbox(pymupdf.Rect(left,y-6,right,y+34)).strip()
            assert value == f"{result['mean_entries']:.3f}" and result['exact_reconstructions']==10000
    for variant,y in [('four_slots',358),('skips_removed',431)]:
        macros = [p for p in length_fit[variant]['8']['phrases'] if len(p)>1]
        assert len(macros) == 8
        for i,phrase in enumerate(macros):
            x,top = 252+158*(i%4), y+29*(i//4)
            cell = pdf[18].get_textbox(pymupdf.Rect(x,top-3,x+153,top+25)).strip()
            assert ast.literal_eval(cell) == phrase
    boundary_run = RUN/'nli-phrase-boundary-all-programs-seed0-20261203-v1'
    boundary_scores = source(boundary_run/'summary.json')['splits']
    task_data = RUN/'nli-paper-control-20261103-v1/dataset'
    functions = source(task_data/'functions.evaluator.json')
    check_text(pdf[19], ['Supervised operation boundary','Inferred programs','All 529 pairs'])
    def boundary_cell(left,right,row):
        y = 161 + 49*row
        return pdf[19].get_textbox(pymupdf.Rect(left,y-3,right,y+26)).strip()
    for split,left,right in [('val_id',337,436),('test_id',436,540),('test_ood',540,653)]:
        cells = boundary_scores[split]
        with np.load(boundary_run/f'{split}.npz') as saved:
            for name,metrics in cells.items():
                correct = (saved[name] == saved['targets']).all(-1)
                assert metrics['correct'] == correct.sum() and metrics['queries'] == correct.size
        label_path = task_data/f'{split}.evaluator.npy'
        sources[str(label_path.relative_to(ROOT))] = digest(label_path)
        labels = np.load(label_path)
        assert len(labels)*3 == cells['relaxed']['queries']
        depths = {len(functions[int(k)]['witness']) for k in np.unique(labels)}
        assert depths == ({2,3,4} if split == 'test_ood' else {1})
        for i,name in enumerate(['relaxed','every_symbol','relaxed','skips_removed-8'],1):
            m = cells[name]
            value = 100*m['correct']/m['queries']
            expected = f'{value:.2f}%' if split != 'test_ood' else ('—' if i==3 else f'{value:.3f}%')
            assert boundary_cell(left,right,i) == expected
    for i,name in enumerate(['relaxed','every_symbol',None,'skips_removed-8'],1):
        expected = '—'
        if name:
            counts = [cells[name] for cells in boundary_scores.values()]
            expected = f"{100*sum(m['correct'] for m in counts)/sum(m['queries'] for m in counts):.2f}%"
        assert boundary_cell(653,756,i) == expected
    supplied = RUN/'nli-phrase-all-supplied-pairs-seed0-20261203-v1'
    pair_scores = source(supplied/'summary.json')
    with np.load(supplied/'pairs.npz') as saved:
        pairs = [tuple(row) for row in saved['pairs'].tolist()]
        ops = {a for a,_ in pairs}
        assert len(ops)==23 and set(pairs)=={(a,b) for a in ops for b in ops}
        assert len(pairs) == pair_scores['pairs'] == 529
        for i,mode in enumerate(['soft','every_token_hard','boundary_hard','learned'],1):
            hits = (saved[mode]==saved['targets']).all(-1)
            assert hits.shape == (529,128) and hits.sum() == pair_scores['correct'][mode]
            assert boundary_cell(756,886,i) == f'{100*hits.mean():.2f}%'
    focus = boundary_scores['val_id']['skips_removed-8']
    assert focus['queries_with_internal_active_cut'] == focus['lost_vs_relaxed'] == 12
    contextual = source(RUN/'primitive-semantics-seven-minute-audit-20261203-v1/summary.json')
    assert contextual['weights_unchanged'] and contextual['saved_metrics_exact']
    assert len(contextual['full_checkpoint_replays']) == 13
    assert all(r['differing_positions'] == 0 for r in contextual['full_checkpoint_replays'])
    witness = next(r for r in contextual['counterfactuals'] if r['kind']=='single_transplant' and r['changed']==[10])
    assert witness['bare_output'] == 36 and witness['output'] == 57
    assert contextual['context_metrics']['tagged']['changed_context_count'] == 445
    single_edit = RUN/'symbol80-single-edit-20261203-v1'
    edit_report = source(single_edit/'results.json')
    with np.load(single_edit/'predictions.npz') as runs:
        before, after = runs['tagged_before'][:,4], runs['tagged_after'][:,4]
        assert len(before) == edit_report['pairs'] == 2048
        assert (runs['one_hot_before'][:,4] == 36).all() and (runs['one_hot_after'][:,4] == 36).all()
        changes = [before != after, (before == 59) & (after == 57), (before == 36) & (after == 57)]
        sweep = runs['sweep_outputs']
        assert sweep.shape == (128,100)
        check_text(pdf[16], ['Program [80]', '2,048 fresh list pairs',
                             *[f'{100*mask.mean():.1f}%' for mask in changes],
                             *[f'for {v} in {(sweep[:,v]==v).sum()}/128' for v in (52,56,57)]])
    cases = contextual['counterfactuals']
    with np.load(RUN/'primitive-semantics-seven-minute-audit-20261203-v1/counterfactuals.npz') as probes:
        for case, input_y, output_y in [(next(r for r in cases if r['kind']=='original'), 165, 192),
                                         (witness, 226, 253)]:
            for field, y in [('inputs', input_y), ('predictions', output_y)]:
                for j,value in enumerate(probes[field][cases.index(case)]):
                    x = 185 + j*35
                    cell = pdf[16].get_textbox(pymupdf.Rect(x,y-3.5,x+35,y+23))
                    assert cell.strip() == str(value), (field,j,cell,value)
    composition = source(HERE/'semantic-replication-audit.json')
    assert composition['passed'] and composition['matched_composition_inputs_identical']
    for mode in ('soft','boundary_hard','every_token_hard'):
        rows = [r for r in composition['matched_original_composition'] if r['condition']==mode]
        assert len(rows)==529 and all(r['lists']==128 for r in rows)
        assert sum(r['correct'] for r in rows)==pair_scores['correct'][mode]
    with (RUN/'nli-4x512-gen01-int05-20261117-v1/figures-four-accuracy-20261117-v1/four-validation-accuracies.csv').open() as stream:
        checkpoint = {r['condition']: float(r['exact_accuracy_percent']) for r in csv.DictReader(stream) if r['update']=='63000'}
    check_text(pdf[11], ['Exact validation accuracy (%)','Generator temperature','Interpreter temperature',
                         'Relaxed program / relaxed state','Hard program / relaxed state',
                         'Relaxed program / hard state','Hard program / hard state'])
    assert '71.61%' not in pdf[10].get_text()
    for i, mode in enumerate(('soft_program_soft_state', 'hard_program_soft_state')):
        program, state = ('Hard' if mode.startswith('hard_program') else 'Relaxed',
                          'Hard' if mode.endswith('hard_state') else 'Relaxed')
        y = 147 + (i + 1) * 59
        for left, right, expected_cell in [(74,298,program), (298,504,state), (504,886,f'{checkpoint[mode]:.2f}%')]:
            assert pdf[10].get_textbox(pymupdf.Rect(left,y-7,right,y+35)).strip() == expected_cell
    with np.load(RUN/'primitive-semantics-phrasebook-20261203-v1/predictions.npz') as pred:
        assert np.array_equal(pred['D1_iid'], pred['iid'][:,::-1])
        assert np.array_equal(pred['D3_iid'], (pred['iid'] + 5) % 100)
        assert np.array_equal(pred['D13_D3_soft_state'], np.roll(pred['iid'], -2, axis=1))
        for example in (0,1):
            for index,key in enumerate(('iid','D13_iid','D13_D3_soft_state')):
                y = 150 + 157*example + 39*index
                for j,value in enumerate(pred[key][example]):
                    x = 188 + 35*j
                    cell = pdf[15].get_textbox(pymupdf.Rect(x,y-6,x+35,y+30))
                    assert cell.strip() == str(value), (key,j,cell,value)
        for key in ['iid','D1_iid','D3_iid']:
            seq = pred[key][0]
            check_text(pdf[13], [','.join(map(str,seq[:4])), ','.join(map(str,seq[-4:]))])
    check_text(pdf[6], ['Hardening','Interpretation','Perturbation'])
    heatmap = 'interpreter-self-consistency.pdf'
    assert digest(HERE/'assets/talk'/heatmap) == digest(RUN/'nli-checkpoint-consistency-20261202-v1'/heatmap)
    check_text(pdf[20], ['Identical complete output lists (%)','85.38','52.15','2,121'])

    check_text(pdf[22], ['231','476','[318]','[433, 56]'])
    check_text(pdf[23], ['[433, 56]','[144]','[31, 31]','[88]'])
    check_text(pdf[25], ['0% exact','16 paired interpreters'])
    for stream in (0,1):
        records = source(RUN/f'seven-minute-nli-meta-20261203-v1/seed{stream}/results.json')
        for task, first_row in [('I5',1),('R2',2+3*stream)]:
            rows = [r for r in records if r['task']==[task]]
            assert [r['age'] for r in rows]==[0,8,16,32]
            counts = [Counter(tuple(c) for c in r['codes']) for r in rows]
            assert all(sum(counter.values())==32 for counter in counts)
            programs = sorted(set().union(*counts),key=lambda c:(-counts[0][c],c))
            for offset,program in enumerate(programs):
                y=148+31*(first_row+offset)
                for left,right,value in zip([248,426,517,634,759],[426,517,634,759,886],
                                             [str(list(program)),*[str(c[program]) for c in counts]],strict=True):
                    assert pdf[25].get_textbox(pymupdf.Rect(left,y-5,right,y+24)).strip()==value
    audit = RUN/'meta-structure-nli-quick-audit-20261203-v1'
    assert source(audit/'report-v2/verification.json')['all96_prediction_arrays_reconstruct_metrics']
    endpoints = [r for r in source(audit/'metrics.json') if r['updates']==4]
    assert len(endpoints)==48 and all(r['query_accuracy']==0 for r in endpoints)
    assert len({r['seed'] for r in endpoints}) == 16

figures = {}
for name in ['acquisition','episode-agreement','partial-tag','annealing-accuracy','shape-acquisition-curves']:
    assets = HERE/'assets/talk'
    figures[name] = {suffix:digest(assets/(name+suffix)) for suffix in ('.csv','.pdf','.titled.pdf')}
    with (assets/f'{name}.csv').open() as file:
        assert list(csv.DictReader(file))
with (HERE/'assets/talk/episode-agreement.csv').open() as file:
    rows = [r for r in csv.DictReader(file) if int(r['step']) == 63000]
    assert [(int(r['matched']),int(r['total'])) for r in rows]==[(5522,5564),(650,125252)]
with (HERE/'assets/talk/partial-tag.csv').open() as file:
    rows = [r for r in csv.DictReader(file) if r['tagged_count']=='10' and r['at_tagged_position']=='False']
    assert len(rows) == 1 and (int(rows[0]['rotate']),int(rows[0]['n']))==(9460,10129)
with (HERE/'assets/talk/shape-acquisition-curves.csv').open() as stream:
    curves = list(csv.DictReader(stream))
assert len(curves)==2*2*3*9
with (HERE/'assets/talk/acquisition.csv').open() as stream:
    for row in csv.DictReader(stream):
        pair = {r['generator']:float(r['accuracy_percent']) for r in curves
                if r['parent']==row['parent'] and r['updates']==row['updates']
                and r['learner_seed']==row['consumer_seed']}
        assert np.isclose(pair['Meta-trained generator']-pair['Original generator'],float(row['delta_pp']))
mapping = source(RUN/'primitive-semantics-phrasebook-20261203-v1/annotated-phrasebook.json')
with (HERE/'assets/talk/phrasebook.csv').open() as file:
    rows = list(csv.DictReader(file))
assert len(rows) == len(mapping) == 16
for row, full in zip(rows, mapping, strict=True):
    assert (int(row['compact_id']),int(row['original_symbol'])) == (full['dictionary_id'],full['expansion'][0])
    for prefix, part in [('uniform','iid'),('binary','binary')]:
        m = full['scores'][part]
        assert (int(row[prefix+'_exact']),int(row[prefix+'_lists'])) == (round(m['list_accuracy']*m['lists']),m['lists'])
drift = source(RUN/'nli-checkpoint-consistency-20261202-v1/summary.json')
assert drift['fixed_bank_pairs']==2121 and drift['interpreter_temperature']==1
assert [round(r['consistency_percent'],2) for r in drift['fixed_bank_cells']
        if (r['reference_interpreter_update'],r['comparison_interpreter_update']) in [(60000,70000),(80000,90000)]] == [85.38,52.15]
expected = {f'slide-{n:02d}.png' for n in range(1,len(slides)+1)}
assert {p.name for p in (HERE/'previews').glob('slide-*.png')} == expected
outputs = ['presentation.pdf', 'presentation.pptx', 'speaker-notes.md', 'previews/contact-sheet.png']
scripts = ['build.py','slides.py','deck.py','make_talk_figures.py','original_slides.py','verify_release.py']
report = {'passed':True,'pdf_pages':len(slides),'powerpoint_slides':len(pptx.slides),'embedded_notes':len(slides),
          'parts':PARTS,'outline_bullets':len(plan['outline']),'original_page_matches':fidelity['originals'],'seconds':sum(plan['seconds']),'spoken_words':sum(len(r['notes'].split()) for r in slides),
          'exports_sha256':{name:digest(HERE/name) for name in outputs},
          'source_sha256':{name:digest(HERE/name) for name in scripts},'evidence_sha256':sources,
          'figures':figures,'scope':'Export, timing, source and measurement checks. Individual speaker pace can vary.'}
(HERE/'release-verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(f"{report['pdf_pages']} pages, four matching parts, {report['spoken_words']} scripted words, 7:00. Verification passed.")
