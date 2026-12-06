"""Small dual PDF/PPTX slide renderer. Coordinates are points on a 960x540 canvas."""
from __future__ import annotations
import hashlib
from pathlib import Path
import textwrap

from original_slides import SOURCE_PDF, source_slide, import_native_slides, insert_original_page, verify_original_fidelity

import pymupdf as fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

HERE=Path(__file__).resolve().parent
TITLE = 'Learning Neurally-Interpreted Programmatic Primitives'
W,H=960,540
INK='111111'; MUTED='666666'; GREEN='E8F5EF'; BLUE='E8F0F6'; YELLOW='FCF3DF'; BORDER='AFC5BB'; ARROW='335B74'; RED='A54343'
for alias,file in [('Garamond','Regular'),('GaramondBold','Bold'),('GaramondItalic','Italic')]:
    pdfmetrics.registerFont(TTFont(alias,str(HERE/f'assets/fonts/EBGaramond-{file}.ttf')))


def wrap(text,width,size,font):
    lines=[]
    for paragraph in text.split('\n'):
        line=''
        for word in paragraph.split():
            candidate=(line+' '+word).strip()
            if line and pdfmetrics.stringWidth(candidate,font,size)>width:
                lines.append(line);line=word
            else:line=candidate
        lines.append(line)
    return lines


class Deck:
    def __init__(self,filename='presentation'):
        self.filename=filename
        self.prs=Presentation();self.prs.slide_width=Pt(W);self.prs.slide_height=Pt(H)
        self.pdf=canvas.Canvas(str(HERE/f'{filename}.base.pdf'),pagesize=(W,H))
        self.pdf.setTitle(TITLE)
        self.pdf.setAuthor('Language regularisation research')
        self.prs.core_properties.title = TITLE
        self.prs.core_properties.author = 'Language regularisation research'
        self.overlays=[];self.records=[];self.s=None;self.page=-1
    def slide(self,title,subtitle=None,source=None,notes=None,section=None,kind="content"):
        if self.page>=0:self.pdf.showPage()
        self.page+=1;self.s=self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.records.append({'number':self.page+1,'title':title,'source':source,'notes':notes,'section':section,'kind':kind})
        if kind=='content':self.text(title,72,35,820,48,size=40)
        if subtitle:self.text(subtitle,74,91,812,48,size=23,color=MUTED)
        if source:self.text(source,74,508,790,20,size=10,color=MUTED)
        if kind=='content':self.text(str(self.page+1),892,507,25,20,size=12,color=MUTED,align='right')
        if notes:self.s.notes_slide.notes_text_frame.text=notes
        return self
    def original(self, number, title, notes=None, section=None):
        """Reuse one visible source PDF page and its native editable PPTX slide.

        Original numbering follows docs/NLI/presentation.pdf. Hidden PowerPoint
        slides are resolved automatically and recorded separately in the manifest.
        No new title, footer, page number or other visual is added to this slide.
        """
        metadata = source_slide(number)
        self.slide(title, notes=notes, section=section, kind='original')
        self.records[-1].update(metadata)
        self.records[-1]['source'] = 'Exact original slide from docs/NLI/presentation'
        return self

    def text(self,text,x,y,w,h,size=26,color=INK,bold=False,italic=False,align='left',linespace=1.12):
        font='GaramondBold' if bold else ('GaramondItalic' if italic else 'Garamond')
        lines=wrap(text,w,size,font)
        if len(lines)*size*linespace>h+3:
            raise ValueError(f'Text overflow slide{self.page+1}: {text[:75]} ({len(lines)*size*linespace:.1f}>{h})')
        self.pdf.setFillColor(HexColor('#'+color));self.pdf.setFont(font,size)
        for i,line in enumerate(lines):
            xx=x
            if align=='center':xx=x+(w-pdfmetrics.stringWidth(line,font,size))/2
            elif align=='right':xx=x+w-pdfmetrics.stringWidth(line,font,size)
            self.pdf.drawString(xx,H-y-size*.84-i*size*linespace,line)
        box=self.s.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h));tf=box.text_frame
        tf.clear();tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
        for i,line in enumerate(lines):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.space_before=Pt(0);p.space_after=Pt(0);p.line_spacing=1.0
            p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[align]
            for r in p.runs:r.font.name='Garamond';r.font.size=Pt(size);r.font.bold=bold;r.font.italic=italic;r.font.color.rgb=RGBColor.from_string(color)
        return box
    def box(self,x,y,w,h,fill=GREEN,border=BORDER,rounded=True):
        self.pdf.setFillColor(HexColor('#'+fill));self.pdf.setStrokeColor(HexColor('#'+border));self.pdf.setLineWidth(1)
        self.pdf.roundRect(x,H-y-h,w,h,9 if rounded else 0,fill=1,stroke=1)
        s=self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
        s.fill.solid();s.fill.fore_color.rgb=RGBColor.from_string(fill);s.line.color.rgb=RGBColor.from_string(border);s.line.width=Pt(1)
        if rounded:s.adjustments[0]=.09
        return s
    def line(self,x1,y1,x2,y2,color=ARROW,width=1.5,arrow=False):
        self.pdf.setStrokeColor(HexColor('#'+color));self.pdf.setLineWidth(width);self.pdf.line(x1,H-y1,x2,H-y2)
        from pptx.enum.shapes import MSO_CONNECTOR
        s=self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(x1),Pt(y1),Pt(x2),Pt(y2));s.line.color.rgb=RGBColor.from_string(color);s.line.width=Pt(width)
        if arrow:
            import math
            angle=math.atan2(y2-y1,x2-x1);a=7
            pts=[(x2,y2),(x2-a*math.cos(angle-.4),y2-a*math.sin(angle-.4)),(x2-a*math.cos(angle+.4),y2-a*math.sin(angle+.4))]
            path=self.pdf.beginPath();path.moveTo(pts[0][0],H-pts[0][1]);path.lineTo(pts[1][0],H-pts[1][1]);path.lineTo(pts[2][0],H-pts[2][1]);path.close();self.pdf.setFillColor(HexColor('#'+color));self.pdf.drawPath(path,fill=1,stroke=0)
            end=OxmlElement('a:tailEnd');end.set('type','triangle');s.line._get_or_add_ln().append(end)
    def image(self,path,x,y,w,h=None):
        path=Path(path)
        from PIL import Image
        with Image.open(path) as im:iw,ih=im.size
        if h is None:h=w*ih/iw
        scale=min(w/iw,h/ih);dw,dh=iw*scale,ih*scale;xx=x+(w-dw)/2;yy=y+(h-dh)/2
        self.pdf.drawImage(str(path),xx,H-yy-dh,dw,dh,mask='auto')
        self.s.shapes.add_picture(str(path),Pt(xx),Pt(yy),width=Pt(dw),height=Pt(dh))
    def vector(self,path,x,y,w,h):
        path=Path(path);doc=fitz.open(path);r=doc[0].rect
        scale=min(w/r.width,h/r.height);ww,hh=r.width*scale,r.height*scale;xx=x+(w-ww)/2;yy=y+(h-hh)/2
        from io import BytesIO
        raster=BytesIO(doc[0].get_pixmap(matrix=fitz.Matrix(2.4,2.4),alpha=False).tobytes('png'))
        doc.close()
        self.s.shapes.add_picture(raster,Pt(xx),Pt(yy),width=Pt(ww),height=Pt(hh))
        self.overlays.append((self.page,path,fitz.Rect(xx,yy,xx+ww,yy+hh)))
    def math(self,tex,x,y,w,h,size=32):
        key=hashlib.sha256((tex+str(size)).encode()).hexdigest()[:15]
        p=HERE/'assets/math'/f'{key}.pdf'
        if not p.exists():
            with plt.rc_context({'mathtext.fontset':'stix','font.family':'STIXGeneral'}):
                fig=plt.figure(figsize=(12,2));fig.text(.5,.5,'$'+tex+'$',ha='center',va='center',fontsize=size)
                fig.savefig(p,bbox_inches='tight',pad_inches=.03,transparent=True);plt.close(fig)
        self.vector(p,x,y,w,h)
    def section(self, number, name, notes):
        self.slide(name, section=name, notes=notes, kind='divider')
        self.text(f'Part {number}', 74, 216, 812, 85, size=60, align='center')
        self.text(name, 74, 303, 812, 45, size=24, align='center')

    def save(self):
        import json
        self.pdf.save();self.prs.save(HERE/f'{self.filename}.pptx')
        import_native_slides(HERE/f'{self.filename}.pptx', self.records)
        doc=fitz.open(HERE/f'{self.filename}.base.pdf')
        for page,path,rect in self.overlays:
            asset=fitz.open(path);doc[page].show_pdf_page(rect,asset,0,overlay=True);asset.close()
        if any(row['kind'] == 'original' for row in self.records):
            assembled = fitz.open()
            with fitz.open(SOURCE_PDF) as original:
                for i, row in enumerate(self.records):
                    if row['kind'] == 'original':
                        page = row['original_slide'] - 1
                        insert_original_page(assembled, original, page)
                    else:
                        assembled.insert_pdf(doc, from_page=i, to_page=i)
            doc.close()
            doc = assembled
        doc.set_toc([[1, row['title'], row['number']] for row in self.records if row['kind']=='divider'])
        doc.set_metadata({'title':TITLE,'author':'Language regularisation research','subject':'Evidence, methods and limitations; 3 December 2026'})
        doc.save(HERE/f'{self.filename}.pdf',garbage=4,deflate=True);doc.close()
        (HERE/f'{self.filename}.base.pdf').unlink()
        if any(row['kind'] == 'original' for row in self.records):
            audit = verify_original_fidelity(HERE/f'{self.filename}.pdf', HERE/f'{self.filename}.pptx', self.records)
            (HERE/f'{self.filename}.original-fidelity.json').write_text(json.dumps(audit, indent=2)+'\n')
        (HERE/'slide-manifest.json').write_text(json.dumps(self.records,indent=2)+'\n')
        doc=fitz.open(HERE/f'{self.filename}.pdf')
        from PIL import Image,ImageOps,ImageDraw
        thumbs=[]
        for i,p in enumerate(doc):
            pix=p.get_pixmap(matrix=fitz.Matrix(.5,.5));pix.save(str(HERE/f'previews/slide-{i+1:02d}.png'))
            im=Image.open(HERE/f'previews/slide-{i+1:02d}.png').convert('RGB');thumbs.append(im)
        for path in (HERE/'previews').glob('slide-*.png'):
            number=path.stem.removeprefix('slide-')
            if number.isdecimal() and int(number)>len(thumbs):
                path.unlink()
        cols=3;rows=(len(thumbs)+cols-1)//cols;sheet=Image.new('RGB',(cols*480,rows*292),'#dddddd');draw=ImageDraw.Draw(sheet)
        for i,im in enumerate(thumbs):
            xx=(i%cols)*480;yy=(i//cols)*292;sheet.paste(im,(xx,yy));draw.text((xx+8,yy+271),f'{i+1}: {self.records[i]["title"][:60]}',fill='black')
        sheet.save(HERE/'previews/contact-sheet.png')
        print(f'Wrote {len(self.records)} slides: {HERE/self.filename}')
