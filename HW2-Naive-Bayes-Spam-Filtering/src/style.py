"""One font family and palette for charts, slides and report."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import CondPageBreak, Image, KeepTogether, ListFlowable, Paragraph, SimpleDocTemplate, Spacer, Table

ROOT = Path(__file__).resolve().parents[1]
BLACK, GOLD, GREY, LIGHT = "#111111", "#887149", "#9a9a9a", "#f4efe2"
PALETTE = [BLACK, GOLD, GREY]
FONT = "Arial"


def both_sizes(name, draw, rows=1, cols=1, **kw):
    """Draw a chart twice: figures/ (report, README) and figures/slides/ (large text)."""
    for folder, size, base in [(ROOT / "figures", (7.0, 3.5), 10), (ROOT / "figures/slides", (12.0, 5.3), 16)]:
        folder.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": [FONT, "Liberation Sans", "DejaVu Sans"],
                             "font.size": base, "axes.titlesize": base, "legend.fontsize": base - 1, "legend.frameon": False,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "axes.prop_cycle": plt.cycler(color=PALETTE)}):
            fig, ax = plt.subplots(rows, cols, figsize=size, **kw)
            draw(ax, base)
            fig.tight_layout()
            fig.savefig(folder / name, dpi=200)
            plt.close(fig)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)

    def _text(self, s, text, left, top, width, height, size, color=BLACK, bold=False, center=False):
        tf = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
        tf.word_wrap = True
        for i, line in enumerate(text if isinstance(text, list) else [text]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line
            p.space_after = Pt(10)
            p.alignment = PP_ALIGN.CENTER if center else PP_ALIGN.LEFT
            p.font.size, p.font.name, p.font.bold = Pt(size), FONT, bold
            p.font.color.rgb = RGBColor.from_string(color[1:])

    def slide(self, title):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[5])
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(.6), Inches(.3), Inches(12.1), Inches(.9)
        t.text = title
        p = t.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        p.font.size, p.font.name, p.font.bold = Pt(32), FONT, True
        p.font.color.rgb = RGBColor.from_string(BLACK[1:])
        bar = s.shapes.add_shape(1, Inches(.7), Inches(1.25), Inches(1.4), Inches(.08))
        bar.fill.solid()
        bar.fill.fore_color.rgb = RGBColor.from_string(GOLD[1:])
        bar.line.fill.background()
        return s

    def picture(self, s, path, top, max_h, max_w=12.2):
        pic = s.shapes.add_picture(str(path), 0, Inches(top))
        k = min(Inches(max_w) / pic.width, Inches(max_h) / pic.height)
        pic.width, pic.height = int(pic.width * k), int(pic.height * k)
        pic.left = int((self.prs.slide_width - pic.width) / 2)

    def title_slide(self, subtitle):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.picture(s, ROOT / "assets/banner.png", .6, 5.1, 13.0)
        self._text(s, subtitle, .6, 6.2, 12.1, .6, 20, center=True)

    def bullets(self, title, items, numbers=()):
        s = self.slide(title)
        self._text(s, ["•  " + i for i in items], .7, 1.7, 11.9, 3.0, 20)
        w = 11.9 / max(len(numbers), 1)
        for i, (value, label) in enumerate(numbers):
            self._text(s, value, .7 + i * w, 4.7, w, 1.1, 54 if len(value) < 9 else 36, GOLD, True, True)
            self._text(s, label, .7 + i * w, 5.8, w, .9, 18, center=True)

    def chart(self, title, figure, note=None):
        s = self.slide(title)
        self.picture(s, ROOT / "figures/slides" / figure, 1.55, 5.2)
        if note:
            self._text(s, note, .7, 6.85, 11.9, .5, 16, GREY, center=True)

    def image(self, title, path):
        self.picture(self.slide(title), path, 1.7, 5.4, 12.4)

    def table(self, title, rows, note=None):
        s = self.slide(title)
        t = s.shapes.add_table(len(rows), len(rows[0]), Inches(.7), Inches(1.9), Inches(11.9), Inches(.5 * len(rows))).table
        t.columns[0].width = Inches(3.9)
        for j in range(1, len(rows[0])):
            t.columns[j].width = int(Inches(8.0) / (len(rows[0]) - 1))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                c = t.cell(i, j)
                c.text = value
                c.fill.solid()
                c.fill.fore_color.rgb = RGBColor.from_string((BLACK if i == 0 else LIGHT if i % 2 else "#ffffff")[1:])
                p = c.text_frame.paragraphs[0]
                p.font.size, p.font.name, p.font.bold = Pt(16), FONT, i == 0
                p.font.color.rgb = RGBColor.from_string("FFFFFF" if i == 0 else BLACK[1:])
        if note:
            self._text(s, note, .7, 2.3 + .5 * len(rows), 11.9, 1.0, 18)

    def save(self, path):
        self.prs.save(path)


def report(path, title, byline, sections):
    """sections: (heading, [bullets], table rows or None, [figure names])."""
    st = getSampleStyleSheet()
    st["Heading2"].textColor = colors.HexColor(GOLD)
    story = [Paragraph(title, st["Title"]), Paragraph(byline, st["Normal"])]
    for heading, items, rows, figs in sections:
        block = [Paragraph(heading, st["Heading2"]),
                 ListFlowable([Paragraph(i, st["BodyText"]) for i in items], bulletType="bullet", start="•")]
        if rows:
            cell = st["BodyText"].clone("cell", fontSize=8.5, leading=10)
            head = cell.clone("head", textColor=colors.white, fontName="Helvetica-Bold")
            data = [[Paragraph(v, head if i == 0 else cell) for v in r] for i, r in enumerate(rows)]
            block += [Spacer(1, 6), Table(data, colWidths=[150] + [310 / (len(rows[0]) - 1)] * (len(rows[0]) - 1), style=[
                ("GRID", (0, 0), (-1, -1), .4, colors.HexColor(GREY)), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BLACK)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(LIGHT), colors.white])])]
        images = []
        for name in figs:
            img = Image(str(ROOT / "figures" / name))
            width = 250 if name == "confusion.png" else 370
            img.drawHeight, img.drawWidth = img.imageHeight * width / img.imageWidth, width
            images.append(img)
        story.append(KeepTogether(block + ([Spacer(1, 8), images[0]] if images else [])))
        for img in images[1:]:
            story += [Spacer(1, 8), img]
    SimpleDocTemplate(str(path), title=title).build(story)


def md_table(rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [rows[0], ["---"] * len(rows[0])] + rows[1:])
