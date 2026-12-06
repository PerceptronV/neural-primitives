"""Exact original PDF pages and native, editable OOXML slide dependency imports.

Numbers refer to visible source PDF pages, not native PPTX slide ordinals. Hidden
PPTX slides are omitted from that mapping. Native slide XML, layouts, masters,
themes and media are copied byte-for-byte; only relationship targets are rebased.
Speaker notes come from the generated deck. PowerPoint has one global canvas, so
an incompatible source canvas is rejected rather than silently scaled.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import posixpath as pp
import re
import zipfile

from lxml import etree as ET
import pymupdf as fitz

HERE = Path(__file__).resolve().parent
SOURCE_PDF = HERE.parent / 'NLI/presentation.pdf'
SOURCE_PPTX = HERE.parent / 'NLI/presentation.pptx'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG = 'http://schemas.openxmlformats.org/package/2006/relationships'
CT = 'http://schemas.openxmlformats.org/package/2006/content-types'


def _xml(blob):
    return ET.fromstring(blob)


def _bytes(element):
    return ET.tostring(element, xml_declaration=True, encoding='UTF-8', standalone=True)


def _rels(part):
    return pp.join(pp.dirname(part), '_rels', pp.basename(part) + '.rels')


def _target(part, target):
    return pp.normpath(pp.join(pp.dirname(part), target)) if not target.startswith('/') else target[1:]


def _relationships(parts, part):
    path = _rels(part)
    return _xml(parts[path]) if path in parts else ET.Element(f'{{{PKG}}}Relationships', nsmap={None: PKG})


def _parts(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _slide_parts(parts):
    rels = {r.get('Id'): _target('ppt/presentation.xml', r.get('Target'))
            for r in _relationships(parts, 'ppt/presentation.xml')}
    return [rels[s.get(f'{{{R}}}id')] for s in _xml(parts['ppt/presentation.xml']).find(f'{{{P}}}sldIdLst')]


def source_slide(number, source_pdf=SOURCE_PDF, source_pptx=SOURCE_PPTX):
    """Resolve a one-based PDF page to the corresponding non-hidden PPTX slide."""
    parts = _parts(source_pptx)
    slides = _slide_parts(parts)
    visible = [(i + 1, part) for i, part in enumerate(slides)
               if _xml(parts[part]).get('show', '1') not in ('0', 'false')]
    with fitz.open(source_pdf) as pdf:
        if len(pdf) != len(visible):
            raise ValueError('Source PDF pages do not match visible PPTX slides; explicit mapping required')
        if not 1 <= number <= len(pdf):
            raise ValueError(f'Invalid original PDF page: {number}')
        native, part = visible[number - 1]
        return {'original_slide': number, 'original_pptx_slide': native,
                'source_slide_part': part, 'original_pdf_dimensions': list(pdf[number - 1].rect),
                'source_pdf_sha256': hashlib.sha256(Path(source_pdf).read_bytes()).hexdigest(),
                'source_pptx_sha256': hashlib.sha256(Path(source_pptx).read_bytes()).hexdigest()}


def insert_original_page(destination, source, page_number):
    """Copy a PDF page, retaining its transparency group omitted by insert_pdf."""
    page = source[page_number]
    destination.insert_pdf(source, from_page=page_number, to_page=page_number)
    kind, group = source.xref_get_key(page.xref, 'Group')
    if kind != 'null':
        # These source pages use a direct DeviceRGB transparency group. Never copy
        # an unresolved foreign object reference into another PDF document.
        if kind != 'dict' or re.search(r'\b\d+\s+\d+\s+R\b', group):
            raise ValueError('Original PDF transparency group needs object-graph copying')
        destination.xref_set_key(destination[-1].xref, 'Group', group)


def import_native_slides(destination, records, source_pptx=SOURCE_PPTX):
    """Replace generated placeholders with native source slides and their graphs."""
    originals = [r for r in records if r.get('kind') == 'original']
    if not originals:
        return
    dst, src = _parts(destination), _parts(source_pptx)
    dp, sp = _xml(dst['ppt/presentation.xml']), _xml(src['ppt/presentation.xml'])
    if dict(dp.find(f'{{{P}}}sldSz').attrib) != dict(sp.find(f'{{{P}}}sldSz').attrib):
        # The optional type name need not agree if the actual dimensions do.
        if any(dp.find(f'{{{P}}}sldSz').get(k) != sp.find(f'{{{P}}}sldSz').get(k) for k in ('cx', 'cy')):
            raise ValueError('Native PPTX reuse requires identical global slide dimensions')
    destination_slides = _slide_parts(dst)
    source_slides = _slide_parts(src)
    source_types = _xml(src['[Content_Types].xml'])
    overrides = {x.get('PartName').lstrip('/'): x.get('ContentType') for x in source_types if ET.QName(x).localname == 'Override'}
    defaults = {x.get('Extension'): x.get('ContentType') for x in source_types if ET.QName(x).localname == 'Default'}
    target_types = _xml(dst['[Content_Types].xml'])
    registered = {x.get('PartName') for x in target_types if ET.QName(x).localname == 'Override'}
    prefix = 'ppt/original-nli/'
    copied = {}

    def copy_part(part):
        if part in copied:
            return copied[part]
        target = prefix + part
        if target in dst:
            raise ValueError(f'Original import namespace already exists: {target}')
        copied[part] = target  # Register before following cyclic master/layout links.
        dst[target] = src[part]
        content_type = overrides.get(part, defaults.get(pp.splitext(part)[1][1:]))
        if content_type is None:
            raise ValueError(f'Missing source content type: {part}')
        if '/' + target not in registered:
            ET.SubElement(target_types, f'{{{CT}}}Override', PartName='/' + target, ContentType=content_type)
            registered.add('/' + target)
        source_rels = _relationships(src, part)
        if len(source_rels):
            new = deepcopy(source_rels)
            for rel in new:
                if rel.get('TargetMode') != 'External':
                    child = copy_part(_target(part, rel.get('Target')))
                    rel.set('Target', pp.relpath(child, pp.dirname(target)))
            dst[_rels(target)] = _bytes(new)
        return target

    for row in originals:
        part = source_slides[row['original_pptx_slide'] - 1]
        target = destination_slides[row['number'] - 1]
        generated_notes = [deepcopy(r) for r in _relationships(dst, target) if r.get('Type').endswith('/notesSlide')]
        new_rels = deepcopy(_relationships(src, part))
        old_notes_id = None
        for rel in list(new_rels):
            if rel.get('Type').endswith('/notesSlide'):
                old_notes_id = rel.get('Id')
                new_rels.remove(rel)
            elif rel.get('TargetMode') != 'External':
                child = copy_part(_target(part, rel.get('Target')))
                rel.set('Target', pp.relpath(child, pp.dirname(target)))
        used_ids = {r.get('Id') for r in new_rels}
        for note in generated_notes:
            n = 1
            while f'rId{n}' in used_ids:
                n += 1
            note.set('Id', old_notes_id or f'rId{n}')
            new_rels.append(note)
        dst[target] = src[part]
        dst[_rels(target)] = _bytes(new_rels)

    presentation_rels = _relationships(dst, 'ppt/presentation.xml')
    used_ids = {r.get('Id') for r in presentation_rels}
    def add_presentation_relationship(kind, target):
        n = 1
        while f'rId{n}' in used_ids:
            n += 1
        rid = f'rId{n}'
        used_ids.add(rid)
        ET.SubElement(presentation_rels, f'{{{PKG}}}Relationship', Id=rid, Type=R + '/' + kind,
                      Target=pp.relpath(target, 'ppt'))
        return rid

    masters = dp.find(f'{{{P}}}sldMasterIdLst')
    maximum = max([int(x.get('id')) for x in masters] + [2147483647])
    for original, imported in list(copied.items()):
        if overrides.get(original, '').endswith('slideMaster+xml'):
            maximum += 1
            entry = ET.SubElement(masters, f'{{{P}}}sldMasterId', id=str(maximum))
            entry.set(f'{{{R}}}id', add_presentation_relationship('slideMaster', imported))
    # This source has no embedded fonts. Reject rather than silently lose them.
    if sp.find(f'{{{P}}}embeddedFontLst') is not None:
        raise ValueError('Source embedded-font imports are not implemented')
    # Presentation-level fallback typography is not part of a slide's dependency
    # graph. Generated slide text has explicit fonts; preserve the source fallback.
    source_default = sp.find(f'{{{P}}}defaultTextStyle')
    target_default = dp.find(f'{{{P}}}defaultTextStyle')
    if source_default is not None:
        if target_default is not None:
            dp.replace(target_default, deepcopy(source_default))
        else:
            dp.append(deepcopy(source_default))
    for rel in _relationships(src, 'ppt/presentation.xml'):
        if rel.get('Type').endswith('/tableStyles'):
            imported = copy_part(_target('ppt/presentation.xml', rel.get('Target')))
            existing = [x for x in presentation_rels if x.get('Type').endswith('/tableStyles')]
            if existing:
                existing[0].set('Target', pp.relpath(imported, 'ppt'))
            else:
                add_presentation_relationship('tableStyles', imported)
    dst['ppt/presentation.xml'] = _bytes(dp)
    dst['ppt/_rels/presentation.xml.rels'] = _bytes(presentation_rels)
    dst['[Content_Types].xml'] = _bytes(target_types)
    temporary = Path(destination).with_suffix('.native-import.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, blob in dst.items():
            archive.writestr(name, blob)
    temporary.replace(destination)


def verify_original_fidelity(pdf_path, pptx_path, records, source_pdf=SOURCE_PDF, source_pptx=SOURCE_PPTX):
    """Assert exact slide XML/dependencies, native notes, PDF boxes and pixel renders."""
    src, dst = _parts(source_pptx), _parts(pptx_path)
    source_slides, destination_slides = _slide_parts(src), _slide_parts(dst)
    # Every package relationship must resolve, including notes and registered
    # master/layout cycles; a visually intact but corrupt package is not enough.
    for name, blob in dst.items():
        if name.endswith('.rels'):
            owner = pp.join(pp.dirname(pp.dirname(name)), pp.basename(name)[:-5])
            for rel in _xml(blob):
                if rel.get('TargetMode') != 'External':
                    assert _target(owner, rel.get('Target')) in dst, (name, rel.get('Target'))
    presentation = _xml(dst['ppt/presentation.xml'])
    source_presentation = _xml(src['ppt/presentation.xml'])
    source_default = source_presentation.find(f'{{{P}}}defaultTextStyle')
    if any(r.get('kind') == 'original' for r in records) and source_default is not None:
        assert ET.tostring(presentation.find(f'{{{P}}}defaultTextStyle')) == ET.tostring(source_default)
    presentation_rels = {r.get('Id'): r for r in _relationships(dst, 'ppt/presentation.xml')}
    registered_masters = {_target('ppt/presentation.xml', presentation_rels[x.get(f'{{{R}}}id')].get('Target'))
                          for x in presentation.find(f'{{{P}}}sldMasterIdLst')}
    source_hashes = {'source_pdf_sha256': hashlib.sha256(Path(source_pdf).read_bytes()).hexdigest(),
                     'source_pptx_sha256': hashlib.sha256(Path(source_pptx).read_bytes()).hexdigest()}
    verified, seen = [], set()
    def graph(a, b, root=False):
        if (a, b) in seen:
            return
        seen.add((a, b))
        assert src[a] == dst[b], (a, b, 'part bytes changed')
        ar = {r.get('Id'): r for r in _relationships(src, a) if not (root and r.get('Type').endswith('/notesSlide'))}
        br = {r.get('Id'): r for r in _relationships(dst, b) if not (root and r.get('Type').endswith('/notesSlide'))}
        assert ar.keys() == br.keys(), (a, 'relationship ids')
        for rid, rel in ar.items():
            other = br[rid]
            assert rel.get('Type') == other.get('Type') and rel.get('TargetMode') == other.get('TargetMode')
            if rel.get('TargetMode') == 'External':
                assert rel.get('Target') == other.get('Target')
            else:
                graph(_target(a, rel.get('Target')), _target(b, other.get('Target')))
    from pptx import Presentation
    prs = Presentation(pptx_path)
    with fitz.open(source_pdf) as original, fitz.open(pdf_path) as result:
        assert len(result) == len(records) == len(prs.slides)
        for row in records:
            if row.get('kind') != 'original':
                continue
            assert all(row[k] == value for k, value in source_hashes.items()), 'Original source changed after registration'
            i, j = row['original_pptx_slide'] - 1, row['number'] - 1
            graph(source_slides[i], destination_slides[j], root=True)
            assert prs.slides[j].notes_slide.notes_text_frame.text == (row.get('notes') or '')
            a, b = original[row['original_slide'] - 1], result[j]
            assert a.rect == b.rect and a.mediabox == b.mediabox and a.cropbox == b.cropbox and a.rotation == b.rotation
            assert a.get_text() == b.get_text()
            for scale in (1, 2):
                ap = a.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                bp = b.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                assert (ap.width, ap.height, ap.samples) == (bp.width, bp.height, bp.samples), (j, scale, 'PDF pixels changed')
            verified.append({'slide': j + 1, 'original_pdf_page': row['original_slide'],
                             'original_pptx_slide': i + 1, 'exact_native_graph': True,
                             'pdf_exact_pixels_scales': [1, 2], 'notes_preserved': True})
    imported_masters = {b for a, b in seen if '/slideMasters/' in a}
    assert imported_masters <= registered_masters
    return {'passed': True, 'originals': verified, 'unchanged_native_parts_checked': len(seen),
            'scope': 'PDF render/boxes exact; native PPTX slide and visual dependency bytes exact. No claim of renderer-independent PowerPoint font availability.'}


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--pptx', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_original_fidelity(args.pdf, args.pptx,
                                             json.loads(args.manifest.read_text())), indent=2))
