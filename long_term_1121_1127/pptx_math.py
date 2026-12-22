"""
pptx_math: native PowerPoint equations (the same Office Math / OMML that Insert > Equation makes) for slides built with
python-pptx.

The LaTeX of an equation is turned into OMML by pandoc (LaTeX math -> Word document -> the <m:oMath> element), then
put into the slide the way PowerPoint stores an equation: the shape sits in mc:AlternateContent, mc:Choice
(Requires="a14") holds the text box whose paragraphs carry <a14:m> equations, mc:Fallback holds what programs without
Office Math show (a picture of the equation or the text with plain symbols).

Text with equations inside: write a marker in the text of any run, ⟦latex|plain⟧ (plain = the fallback text); the run
is split there and the equation takes the size and colour of the run.
"""
import copy
import os
import re
import subprocess
import tempfile
import zipfile

from lxml import etree
from pptx.util import Emu, Inches, Pt

NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
      "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
      "a14": "http://schemas.microsoft.com/office/drawing/2010/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
A, M, MC, A14 = ("{%s}" % NS[k] for k in ("a", "m", "mc", "a14"))
MARK = re.compile(r"⟦(.*?)⟧", re.S)
_CACHE = {}
MATH_FONT = ("Cambria Math", "02040503050406030204")


def omml(latex):
    """the <m:oMath> element of one LaTeX formula, made by pandoc"""
    if latex not in _CACHE:
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "e.md"), os.path.join(d, "e.docx")
            with open(src, "w", encoding="utf-8") as f:
                f.write("$" + latex + "$\n")
            subprocess.run(["pandoc", src, "-o", out], check=True)
            xml = zipfile.ZipFile(out).read("word/document.xml").decode("utf-8")
        found = re.findall(r"<m:oMath>.*?</m:oMath>", xml, re.S)
        if len(found) != 1:
            raise ValueError(f"pandoc gave {len(found)} equations for {latex!r}")
        _CACHE[latex] = found[0].replace("<m:oMath>", f'<m:oMath xmlns:m="{NS["m"]}">', 1)
    return etree.fromstring(_CACHE[latex])


def _math_rpr(sz, color, upright, bold):
    r = etree.Element(A + "rPr", nsmap={"a": NS["a"]})
    r.set("lang", "en-US")
    r.set("altLang", "ja-JP")
    if sz:
        r.set("sz", str(sz))
    r.set("b", "1" if bold else "0")
    r.set("i", "0" if upright else "1")
    if color is not None:
        r.append(copy.deepcopy(color))
    lat = etree.SubElement(r, A + "latin")
    lat.set("typeface", MATH_FONT[0])
    lat.set("panose", MATH_FONT[1])
    lat.set("pitchFamily", "18")
    lat.set("charset", "0")
    return r


def styled(latex, sz=None, color=None, display=False):
    """<a14:m> holding the formula, every math run given the size, colour and Cambria Math"""
    om = omml(latex)
    for mr in om.iter(M + "r"):
        rpr = mr.find(M + "rPr")
        sty = rpr.find(M + "sty") if rpr is not None else None
        val = sty.get(M + "val") if sty is not None else None
        a_rpr = _math_rpr(sz, color, upright=val in ("p", "b"), bold=val in ("b", "bi"))
        mr.insert(1 if rpr is not None else 0, a_rpr)
    wrap = etree.Element(A14 + "m", nsmap={"a14": NS["a14"]})
    if display:
        para = etree.SubElement(wrap, M + "oMathPara", nsmap={"m": NS["m"]})
        ppr = etree.SubElement(para, M + "oMathParaPr")
        jc = etree.SubElement(ppr, M + "jc")
        jc.set(M + "val", "left")
        para.append(om)
    else:
        wrap.append(om)
    return wrap


def _split(text):
    """[(is_math, latex_or_text, plain)]"""
    out, k = [], 0
    for mt in MARK.finditer(text):
        if mt.start() > k:
            out.append((False, text[k:mt.start()], text[k:mt.start()]))
        body = mt.group(1)
        latex, plain = body.split("|", 1) if "|" in body else (body, body)
        out.append((True, latex, plain))
        k = mt.end()
    if k < len(text):
        out.append((False, text[k:], text[k:]))
    return out


def _run_props(run):
    rpr = run.find(A + "rPr")
    sz = int(rpr.get("sz")) if rpr is not None and rpr.get("sz") else None
    color = rpr.find(A + "solidFill") if rpr is not None else None
    return sz, color


def mathify(shape, display=False, fallback_pic=None):
    """turn the ⟦latex|plain⟧ markers of the shape's text into equations; wrap the shape as PowerPoint does.
    fallback_pic: a picture shape (already on the slide) to show instead in programs without Office Math"""
    sp = shape._element
    parent = sp.getparent()
    idx = parent.index(sp)
    fallback = copy.deepcopy(sp)
    for r in fallback.iter(A + "r"):
        t = r.find(A + "t")
        if t is not None and t.text and "⟦" in t.text:
            t.text = "".join(pl for _, _, pl in _split(t.text))
    n_math = 0
    for r in list(sp.iter(A + "r")):
        t = r.find(A + "t")
        if t is None or not t.text or "⟦" not in t.text:
            continue
        sz, color = _run_props(r)
        p = r.getparent()
        pos = p.index(r)
        new = []
        for is_math, body, _ in _split(t.text):
            if is_math:
                new.append(styled(body, sz, color, display=display and len(_split(t.text)) == 1))
                n_math += 1
            else:
                rr = copy.deepcopy(r)
                rr.find(A + "t").text = body
                new.append(rr)
        p.remove(r)
        for k, e in enumerate(new):
            p.insert(pos + k, e)
    if not n_math:
        return
    ac = etree.Element(MC + "AlternateContent", nsmap={"mc": NS["mc"]})
    ch = etree.SubElement(ac, MC + "Choice", nsmap={"a14": NS["a14"]})
    ch.set("Requires", "a14")
    fb = etree.SubElement(ac, MC + "Fallback")
    parent.remove(sp)
    ch.append(sp)
    if fallback_pic is not None:
        pe = fallback_pic._element
        pe.getparent().remove(pe)
        fb.append(pe)
    else:
        fb.append(fallback)
    parent.insert(idx, ac)


def equation_box(slide, latex, x, y, size=18, png=None, w=6.0, h=0.6):
    """one display equation, top-left at (x, y) inches, no wrapping, the box fitted to the equation; png: picture of
    the same equation at its natural size (300 dpi) for the fallback"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = False
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Emu(0))
    body = tf._txBody.find(A + "bodyPr")
    if body.find(A + "spAutoFit") is None:
        body.append(etree.Element(A + "spAutoFit"))
    r = tf.paragraphs[0].add_run()
    r.text = "⟦" + latex + "⟧"
    r.font.size = Pt(size)
    pic = None
    if png:
        from PIL import Image
        wpx, hpx = Image.open(png).size
        pic = slide.shapes.add_picture(png, Inches(x), Inches(y), Inches(wpx / 300), Inches(hpx / 300))
    mathify(tb, display=True, fallback_pic=pic)
    return tb


def omml_docx(latexes, path):
    """a Word document with the formulas one per line, to look at the OMML in a program that renders it"""
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "e.md")
        with open(src, "w", encoding="utf-8") as f:
            for k, v in latexes:
                f.write(f"{k}\n\n$${v}$$\n\n")
        subprocess.run(["pandoc", src, "-o", path], check=True)
