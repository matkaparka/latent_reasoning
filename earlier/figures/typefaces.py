"""Load the two TeX Base 35 Helvetica substitutes with embedded Type 1 outlines."""
from pathlib import Path
from subprocess import check_output
from reportlab.pdfbase import pdfmetrics

def texfile(name):
    return check_output(['kpsewhich',name], encoding='utf8').strip()

def register(face, label):
    if label not in pdfmetrics.getRegisteredFontNames():
        f = pdfmetrics.EmbeddedType1Face(texfile(face+'.afm'),texfile(face+'.pfb'))
        pdfmetrics.registerTypeFace(f)
        pdfmetrics.registerFont(pdfmetrics.Font(label,f.name,'WinAnsiEncoding'))

register('uhvr8a','Sans')
register('uhvb8a','SansBd')
HERE = Path(__file__).resolve().parent
SUPPLEMENT = next((d for d in (HERE.parent/'supplement',HERE.parent.parent/'supplement')
                   if d.is_dir()),HERE.parent/'supplement')
