"""
make_pipeline_drawio.py — Figure 1 (BhashaSRL pipeline) as an editable draw.io file.

The subword pieces and role tags in panel (b) are the output of BhashaSRL-ZS
(cheralathan-m/cross-lingual-srl-v2) for the example sentence.

    python experiments/make_pipeline_drawio.py experiments/figures/fig_architecture.drawio
    draw.io -x -f png -s 3 -b 10 -o experiments/figures/fig_architecture.png experiments/figures/fig_architecture.drawio
"""
import sys
from xml.sax.saxutils import quoteattr

out = sys.argv[1]
FONT = "fontFamily=Helvetica;"
cells = []
_id = [10]


def nid():
    _id[0] += 1
    return f"c{_id[0]}"


def vertex(value, x, y, w, h, style, parent="1", cid=None):
    cid = cid or nid()
    cells.append(f'<mxCell id="{cid}" value={quoteattr(value)} style="{style}{FONT}html=1;" '
                 f'vertex="1" parent="{parent}"><mxGeometry x="{x}" y="{y}" width="{w}" '
                 f'height="{h}" as="geometry"/></mxCell>')
    return cid


def edge(src, tgt, style, parent="1", value="", extra=""):
    cid = nid()
    cells.append(f'<mxCell id="{cid}" value={quoteattr(value)} style="{style}{FONT}html=1;'
                 f'labelBackgroundColor=default;{extra}" edge="1" parent="{parent}" source="{src}" '
                 f'target="{tgt}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    return cid


STEP = "rounded=1;arcSize=12;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=13;"
DATA = "rounded=1;arcSize=12;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=13;"
FALL = "rounded=1;arcSize=12;whiteSpace=wrap;fillColor=#ffe6cc;strokeColor=#d79b00;fontSize=12;"
FLOW = "edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#4D4D4D;strokeWidth=1.3;endArrow=block;endFill=1;endSize=6;fontSize=11;"
THIN = "strokeColor=#9A9A9A;strokeWidth=1;endArrow=block;endFill=1;endSize=4;"
PANEL = ("swimlane;startSize=28;fillColor=#F2F2F2;swimlaneFillColor=#FFFFFF;strokeColor=#B3B3B3;"
         "fontStyle=1;fontSize=13;align=left;spacingLeft=10;container=1;collapsible=0;")
ROLE = {"ARG0": ("#dae8fc", "#6c8ebf"), "ARG1": ("#d5e8d4", "#82b366"), "ARG2": ("#ffe6cc", "#d79b00"),
        "ARGM-TMP": ("#e1d5e7", "#9673a6"), "V": ("#eeeeee", "#666666"), "O": ("#ffffff", "#BFBFBF")}

# (a) end-to-end pipeline
pa = vertex("(a) BhashaSRL pipeline", 0, 0, 1040, 210, PANEL, cid="pa")
s = [vertex("Passage + question<br><font style='font-size:11px'>EN · HI · TA · AS · ZH</font>", 20, 50, 140, 60, DATA, pa),
     vertex("Sentence selection<br><font style='font-size:11px'>script, overlap score</font>", 190, 50, 140, 60, STEP, pa),
     vertex("SRL tagging<br><font style='font-size:11px'>XLM-R token classifier</font>", 360, 50, 140, 60, STEP, pa),
     vertex("Span reconstruction<br><font style='font-size:11px'>character offsets</font>", 530, 50, 140, 60, STEP, pa),
     vertex("Question → role<br><font style='font-size:11px'>multilingual keyword table</font>", 700, 50, 140, 60, STEP, pa),
     vertex("Answer span", 870, 50, 140, 60, DATA, pa)]
for a, b in zip(s, s[1:]):
    edge(a, b, FLOW, pa)
fb = vertex("Rule-based fallback<br><font style='font-size:10px'>word order, case, cue words</font>",
            700, 150, 140, 46, FALL, pa)
edge(s[4], fb, FLOW, pa, "no token with role", "verticalAlign=middle;")
edge(fb, s[5], FLOW, pa)

# (b) worked example with real BhashaSRL-ZS output
pb = vertex("(b) Worked example: SRL tagging, span reconstruction and role mapping (BhashaSRL-ZS output)",
            0, 230, 1040, 400, PANEL, cid="pb")
LBL = "text;align=right;verticalAlign=middle;fontSize=11;fontColor=#595959;fontStyle=2;"
for txt, y, h in (("Question → answer", 40, 40), ("Merged spans", 112, 34), ("Role tags", 178, 30),
                  ("Encoder", 238, 44), ("Subword input", 312, 30)):
    vertex(txt, 8, y, 130, h, LBL, pb)

toks = ["▁The", "▁capta", "in", "▁led", "▁the", "▁team", "▁to", "▁victor", "y", "▁yesterday"]
tags = ["O", "ARG0", "ARG0", "V", "O", "ARG1", "O", "ARG2", "ARG2", "ARGM-TMP"]
X = lambda i: 150 + i * 86
enc = vertex("<b>XLM-RoBERTa-base encoder</b> (12 layers) + linear token classifier", 150, 238, 852, 44,
             "rounded=1;arcSize=8;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=12;", pb)
tag_ids = []
for i, (t, r) in enumerate(zip(toks, tags)):
    tid = vertex(t, X(i), 312, 78, 30, "rounded=1;arcSize=15;whiteSpace=wrap;fillColor=#FFFFFF;"
                 "strokeColor=#808080;fontSize=12;fontFamily=Courier New;", pb)
    edge(tid, enc, THIN, pb, extra="entryX=" + f"{(X(i) + 39 - 150) / 852:.3f}" + ";entryY=1;")
    fill, stroke = ROLE[r]
    lab = r if r in ("O",) else ("B-V" if r == "V" else "B-" + r)
    g = vertex(lab, X(i), 178, 78, 30, f"rounded=1;arcSize=15;whiteSpace=wrap;fillColor={fill};"
               f"strokeColor={stroke};fontSize=11;" + ("fontColor=#8C8C8C;" if r == "O" else "fontStyle=1;"), pb)
    edge(enc, g, THIN, pb, extra="exitX=" + f"{(X(i) + 39 - 150) / 852:.3f}" + ";exitY=0;")
    tag_ids.append(g)

spans = [((1, 2), "captain", "ARG0"), ((3,), "led", "V"), ((5,), "team", "ARG1"),
         ((7, 8), "victory", "ARG2"), ((9,), "yesterday", "ARGM-TMP")]
span_ids = {}
for idx, word, r in spans:
    fill, stroke = ROLE[r]
    x0 = X(idx[0])
    w = X(idx[-1]) + 78 - x0
    sid = vertex(word, x0, 112, w, 34, f"rounded=1;arcSize=15;whiteSpace=wrap;fillColor={fill};"
                 f"strokeColor={stroke};fontSize=12;fontStyle=1;", pb)
    span_ids[word] = sid
    for i in idx:
        edge(tag_ids[i], sid, THIN, pb, extra="entryX=" + f"{(X(i) + 39 - x0) / w:.3f}" + ";entryY=1;")

q = vertex("Q: <i>Who led the team to victory?</i>", 150, 40, 300, 40,
           "rounded=1;arcSize=12;whiteSpace=wrap;fillColor=#FFFFFF;strokeColor=#808080;fontSize=12;", pb)
m = vertex("who → ARG0", 500, 40, 140, 40, STEP.replace("fontSize=13", "fontSize=12"), pb)
ans = vertex("Answer: <b>captain</b>", 690, 40, 180, 40, DATA.replace("fontSize=13", "fontSize=12"), pb)
edge(q, m, FLOW, pb)
edge(m, ans, FLOW, pb)
edge(span_ids["captain"], ans, FLOW, pb, extra="exitX=0.5;exitY=0;entryX=0.5;entryY=1;")
vertex("Passage: <i>The captain led the team to victory yesterday.</i>   "
       "Pieces of one word share a role and are merged by character offsets (capta + in → captain).",
       150, 352, 852, 30, "text;align=left;verticalAlign=middle;fontSize=11;fontColor=#404040;whiteSpace=wrap;", pb)

model = ('<mxGraphModel adaptiveColors="none" grid="0" page="0"><root><mxCell id="0"/>'
         '<mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel>")
with open(out, "w", encoding="utf-8") as f:
    f.write('<mxfile host="drawio"><diagram name="BhashaSRL pipeline" id="pipeline">' + model +
            "</diagram></mxfile>")
print(len(cells), "cells")
