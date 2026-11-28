"""Writes fig_model_family.drawio (Figure 2, the BhashaSRL model family) in the style of Figure 1.

    python make_fig_model_family.py
    draw.io -x -f png -s 3 -b 12 -o fig_model_family.png fig_model_family.drawio
"""
import os
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
GREY, BLUE, ORANGE = ("#f5f5f5", "#666666"), ("#dae8fc", "#6c8ebf"), ("#ffe6cc", "#d79b00")
W, H = 220, 54
NODES = [  # id, name, detail, colors, x, y
    ("xlmr", "XLM-R-base", "pretrained, 100 languages", GREY, 0, 200),
    ("mbert", "mBERT-base", "pretrained, 104 languages", GREY, 0, 480),
    ("zs", "BhashaSRL-ZS", "zero-shot, 43 labels", BLUE, 420, 90),
    ("pm", "BhashaSRL-PM", "marked input: &lt;p&gt; led &lt;/p&gt;", BLUE, 420, 320),
    ("mz", "mBERT-ZS", "baseline, 15 labels", ORANGE, 420, 480),
    ("fs", "BhashaSRL-FS", "85 labels (B- and I-)", BLUE, 850, 40),
    ("ctl", "Control", "same recipe, no target data", ORANGE, 850, 140),
    ("pmk", "BhashaSRL-PM (k)", "k = 100, 300, 1,000, all", BLUE, 850, 240),
    ("jt", "BhashaSRL-Joint", "UP 2.0 HI + TA + ZH", BLUE, 850, 320),
    ("jen", "BhashaSRL-Joint+EN", "+ 10k English instances", BLUE, 850, 400),
]
EDGES = [("xlmr", "zs", "EWT,<br>first predicate"), ("xlmr", "pm", "EWT,<br>all predicates"), ("mbert", "mz", "EWT"),
         ("zs", "fs", "+ 20 TA + 20 AS<br>sentences"), ("zs", "ctl", "EWT only"),
         ("pm", "pmk", "k sentences,<br>one language"), ("pm", "jt", "all HI, TA, ZH<br>training data"),
         ("pm", "jen", "same + 10k<br>EWT instances")]
POS = {n[0]: (n[4], n[5]) for n in NODES}
cells = []


def cell(id_, value, style, x, y, w, h):
    cells.append(f'<mxCell id="{id_}" value="{escape(value, {chr(34): "&quot;"})}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


TEXT = "text;align={a};verticalAlign={v};fontSize={s};fontFamily=Helvetica;html=1;"
for i, (label, (fill, stroke)) in enumerate([("Pretrained encoder", GREY), ("BhashaSRL variant", BLUE), ("Baseline or control", ORANGE)]):
    cell(f"lg{i}", "", f"rounded=1;arcSize=20;fillColor={fill};strokeColor={stroke};html=1;", i * 230, 4, 28, 16)
    cell(f"lt{i}", label, TEXT.format(a="left", v="middle", s=14), i * 230 + 36, 0, 180, 24)
for id_, name, detail, (fill, stroke), x, y in NODES:
    value = f"<b>{name}</b><br><font style='font-size:14px' color='#595959'>{detail}</font>"
    cell(id_, value, f"rounded=1;arcSize=12;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};fontSize=17;fontFamily=Helvetica;html=1;", x, y, W, H)
EDGE = ("edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#4D4D4D;strokeWidth=1.3;endArrow=block;endFill=1;endSize=7;"
        "exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;html=1;")
for k, (s, t, label) in enumerate(EDGES):
    cells.append(f'<mxCell id="e{k}" style="{EDGE}" edge="1" parent="1" source="{s}" target="{t}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    sx, tx, ty = POS[s][0] + W, POS[t][0], POS[t][1] + H / 2  # label sits above the last horizontal segment
    trunk = (sx + tx) / 2
    lines = label.count("<br>") + 1
    h = 18 * lines
    if s == "mbert":
        cell(f"l{k}", label, TEXT.format(a="center", v="bottom", s=13), sx + 30, ty - h - 3, tx - sx - 60, h)
    else:
        cell(f"l{k}", label, TEXT.format(a="center", v="bottom", s=13), trunk + 2, ty - h - 3, tx - trunk - 4, h)
xml = ('<mxfile host="drawio"><diagram name="BhashaSRL model family" id="family">'
       '<mxGraphModel adaptiveColors="none" grid="0" page="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>\n")
open(os.path.join(HERE, "fig_model_family.drawio"), "w", encoding="utf-8").write(xml)
print("wrote fig_model_family.drawio")
