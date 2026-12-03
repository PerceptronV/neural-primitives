"""Build the seven-minute talk from the measured results and original diagrams."""
from pathlib import Path
import json
from deck import Deck, TITLE, BLUE, GREEN, YELLOW, MUTED, ARROW

HERE = Path(__file__).resolve().parent
A = HERE/'assets/talk'
F = HERE/'assets/figures'
values = json.loads((A/'numbers.json').read_text())
d = Deck()
timings = []
parts = []
outline = []
def topic(label):
    outline.append({'part': parts[-1], 'item': label, 'slides': []})

def register(seconds):
    assert outline[-1]['part'] == parts[-1]
    outline[-1]['slides'].append(len(d.records))
    timings.append(seconds)

def original(number, title, seconds, narration):
    d.original(number, title, narration, parts[-1])
    register(seconds)

def part(name, narration):
    parts.append(name)
    d.section(len(parts), name, narration)
    timings.append(2)


def page(title, seconds, source, narration):
    d.slide(title, source=source, notes=narration, section=parts[-1])
    register(seconds)

def line(text, y, size=25, colour='111111'):
    d.text(text,74,y,812,56,size=size,color=colour)

def table(headers, rows, widths, y, row_height=55, font=24):
    for i,row in enumerate([headers,*rows]):
        x=74
        for j,(value,width) in enumerate(zip(row,widths)):
            d.text(str(value),x+4,y+i*row_height,width-8,row_height-3,
                   size=font-2 if i==0 else font,bold=i==0,align='left' if j==0 else 'center')
            x+=width
        if i==0:
            d.line(74,y+row_height-8,x,y+row_height-8,color='BCCDC7',width=1)

exec(compile((HERE/'slides.py').read_text(),str(HERE/'slides.py'),'exec'))
assert sum(timings)==420 and len(timings)==26
plan={'main_slides':len(timings),'parts':parts,'outline':outline,'order':[r['title'] for r in d.records],'seconds':timings}
assert len(outline) == 16
assert [len(item['slides']) for item in outline] == [1, 3, 1, 1, 1, 2, 1, 2] + [1]*7 + [2]
assert [n for item in outline for n in item['slides']] == [
    row['number'] for row in d.records if row['kind'] in ('content', 'original')]
plan['vector_assets'] = sorted({str(path.relative_to(HERE)) for _,path,_ in d.overlays})
(HERE/'storyline.json').write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n')
def timestamp(seconds):
    return f'{seconds // 60}:{seconds % 60:02d}'

elapsed = 0
notes = [f'# {TITLE}', '', 'Seven-minute speaking script.', '']
for row, seconds in zip(d.records, timings, strict=True):
    notes.extend([f"## {timestamp(elapsed)}–{timestamp(elapsed + seconds)}  ·  {row['title']}", '', row['notes'], ''])
    elapsed += seconds
(HERE/'speaker-notes.md').write_text('\n'.join(notes))
d.save()
