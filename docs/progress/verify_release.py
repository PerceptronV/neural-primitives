"""Check the exported presentation, assets and completed evidence ledgers."""
from datetime import datetime, timezone
import hashlib,json,re,unicodedata
from pathlib import Path
from zipfile import ZipFile
import fitz
HERE=Path(__file__).resolve().parent

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normalise(s):return ''.join(unicodedata.normalize('NFKC',s).split())
plan=json.loads((HERE/'storyline.json').read_text());manifest=json.loads((HERE/'slide-manifest.json').read_text());assert len(plan['order'])==len(manifest)==82 and plan['main_slides']==47
assert [r['title'] or r['section'] for r in manifest]==plan['order']
with fitz.open(HERE/'presentation.pdf') as pdf:
 assert len(pdf)==82
 for row,page in zip(manifest,pdf):
  assert normalise(row['title'] or row['section']) in normalise(page.get_text()),row['title'] or row['section']
  assert page.rect.width>page.rect.height
with ZipFile(HERE/'presentation.pptx') as z:
 names=z.namelist();assert len([n for n in names if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)])==82
 notes_count=len([n for n in names if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',n)])
 assert notes_count==sum(bool(r['notes']) for r in manifest)
 external=[n for n in names if n.endswith('.rels') and b'TargetMode="External"' in z.read(n)]
 assert not external,external
for i in range(1,83):assert (HERE/'previews'/f'slide-{i:02}.png').is_file()
audits={}
for p in sorted(HERE.glob('*audit.json')):
 a=json.loads(p.read_text());assert a.get('passed',a.get('complete',False)),p.name
 audits[p.name]=digest(p)
assert len(audits)==7
figures={}
for p in sorted((HERE/'assets/figures').glob('*.csv')):
 assert p.with_suffix('.pdf').is_file() and p.with_suffix('.titled.pdf').is_file(),p.name
 figures[p.name]=digest(p)
sources={p.name:digest(p) for p in sorted(HERE.glob('*.py'))}
sources.update({name:digest(HERE/name) for name in ['storyline.json','slide-manifest.json','references.json']})
result={'passed':True,'verified_utc':datetime.now(timezone.utc).isoformat(),'main_slides':47,'appendix_slides':35,'pdf_pages':82,'pptx_slides':82,'pptx_notes':notes_count,'all_titles_match':True,'no_external_pptx_dependencies':True,'scientific_figures_with_csv_and_two_pdfs':len(figures),'audits_sha256':audits,'figure_csv_sha256':figures,'source_sha256':sources,'exports_sha256':{n:digest(HERE/n) for n in ['presentation.pdf','presentation.pptx']},'scope':'Export/integrity verification, plus seven complete independent saved-data audit ledgers. This does not rerun training or certify publication novelty.'}
(HERE/'release-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')}))
