"""VRDD_Q1_framework.drawio - Q1-style framework figure of VRDD (final validated components only)."""
from xml.sax.saxutils import escape
C=[]; n=[0]
F="fontFamily=Helvetica;html=1;whiteSpace=wrap;"
def v(val,x,y,w,h,st):
    n[0]+=1; i=f"v{n[0]}"; C.append(f'<mxCell id="{i}" value="{escape(val,{chr(34):"&quot;"})}" style="{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'); return i
def e(s,t,st,lab="",pts=None):
    n[0]+=1; i=f"e{n[0]}"; arr=("<Array as=\"points\">"+"".join(f'<mxPoint x="{a}" y="{b}"/>' for a,b in pts)+"</Array>") if pts else ""
    C.append(f'<mxCell id="{i}" value="{escape(lab,{chr(34):"&quot;"})}" style="{st}" edge="1" parent="1" source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>'); return i
def ln(x1,y1,x2,y2,st,lab=""):
    n[0]+=1; C.append(f'<mxCell id="l{n[0]}" value="{escape(lab)}" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/></mxGeometry></mxCell>')
# palette
GRAY="fillColor=#F2F2F2;strokeColor=#7F7F7F;"; PROMPT="fillColor=#E8710A;strokeColor=#A04E05;fontColor=#FFFFFF;"
BLUE="fillColor=#DCE9F7;strokeColor=#2F6DB5;"; BLUEB="#2F6DB5"; ORG="fillColor=#FDEBD7;strokeColor=#D47A1E;"; ORGB="#D47A1E"
PURP="fillColor=#EDE4F6;strokeColor=#7A4FB5;"; GREEN="#2E8B57"; RED="#C0392B"
A=lambda col,w=2,extra="": f"endArrow=blockThin;endFill=1;html=1;strokeWidth={w};strokeColor={col};fontFamily=Helvetica;fontSize=11;{extra}"
T=lambda s=12,extra="": "text;"+F+f"fontSize={s};"+extra
badge=lambda num,x,y: v(num,x,y,26,26,"ellipse;"+F+"fillColor=#1F1F1F;strokeColor=none;fontColor=#FFFFFF;fontStyle=1;fontSize=13;")
# title + stage headers
v("<b>VRDD: Variance-Reduced Decoupled Detection for Open-Set Continual Test-Time Adaptation</b>",250,8,1500,30,T(18))
for x,w,lab in ((30,170,"① Input stream"),(240,320,"② Frozen encoder (shared)"),(600,300,"③ Routing (per path)"),(930,440,"④ Prompt update (per path)"),(1400,370,"⑤ Prediction &amp; scoring"),(1800,200,"⑥ Evaluation")):
    v(lab,x,44,w,24,"rounded=1;"+F+"fillColor=#404040;strokeColor=none;fontColor=#FFFFFF;fontSize=12;fontStyle=1;")
# lanes
v("",590,82,1190,420,"rounded=1;arcSize=3;"+F+"fillColor=#F5F9FE;strokeColor=#2F6DB5;dashed=1;")
v("<b>Classification path</b> (×K, prompt seeds differ)",600,86,360,22,T(12,f"align=left;fontColor={BLUEB};"))
v("",590,548,1190,420,"rounded=1;arcSize=3;"+F+"fillColor=#FFF9F2;strokeColor=#D47A1E;dashed=1;")
v("<b>Detection path</b> (single prompt)",600,552,360,22,T(12,f"align=left;fontColor={ORGB};"))
ln(590,525,1780,525,"endArrow=none;dashed=1;dashPattern=8 6;strokeWidth=2;strokeColor=#555555;")
v("<i>no information exchange between paths</i>",1150,506,320,18,T(11,"fontColor=#555555;"))
# input
B1=v("<b>Test batch</b> $$\\mathcal{B}_t$$<br><br><font color='#2E8B57'>★ ★ ★ ★</font> shifted-known<br><font color='#C0392B'>✕ ✕ ✕ ✕</font> unknown<br><br><font style='font-size:10px'>64 images · domains change<br>without reset · no labels</font>",30,380,170,200,"rounded=1;"+F+"fillColor=#FFFFFF;strokeColor=#333333;strokeWidth=2;fontSize=12;")
B2=v("<b>Source statistics</b> 🔒<br>$$\\boldsymbol{\\mu}_S,\\ \\boldsymbol{\\sigma}_S\\in\\mathbb{R}^{768}$$<font style='font-size:10px'>computed once (300 ImageNet images)</font>",30,640,170,100,"rounded=1;"+F+GRAY+"fontSize=11;")
# encoder
VIT=v("",250,230,300,520,"rounded=1;arcSize=4;"+F+GRAY+"strokeWidth=2;")
v("<b>ViT-B/16</b> 🔒 frozen, shared",260,238,280,22,T(13))
v("patch embed",290,270,220,28,"rounded=1;"+F+"fillColor=#FFFFFF;strokeColor=#7F7F7F;fontSize=11;")
v("[CLS ; <b>p</b><sub>1</sub>…<b>p</b><sub>8</sub> ; patch<sub>1</sub>…patch<sub>196</sub>]<br><font style='font-size:10px'>205 tokens · prompt inserted after CLS</font>",270,308,260,46,"rounded=1;"+F+"fillColor=#FFFFFF;strokeColor=#E8710A;fontSize=11;")
for i,lab in enumerate(("Block 1","⋯","Block 12")):
    v(lab,290,364+i*44,220,36,"rounded=1;"+F+"fillColor=#E3E3E3;strokeColor=#7F7F7F;fontSize=11;")
v("LayerNorm → CLS feature $$\\phi(x;\\mathbf{p})$$",290,500,220,40,"rounded=1;"+F+"fillColor=#FFFFFF;strokeColor=#7F7F7F;fontSize=11;")
v("head $$\\mathbf{W},\\mathbf{b}$$",290,550,220,32,"rounded=1;"+F+"fillColor=#E3E3E3;strokeColor=#7F7F7F;fontSize=11;")
v("$$\\mathbf{z}(x;\\mathbf{p})=\\mathbf{W}\\,\\phi(x;\\mathbf{p})+\\mathbf{b}$$",260,592,280,34,T(12))
v("<font style='font-size:10px'>one set of weights; K+1 forward passes per batch (one per prompt)</font>",260,630,280,30,T(10,"fontColor=#555555;"))
# prompts
for o in (16,8,0):
    P1=v("" if o else "<b>$$\\mathbf{p}^{(k)}\\in\\mathbb{R}^{8\\times768}$$</b><font style='font-size:10px'>k = 1…K · different init seed</font>",258+o,120+o,200,62,"rounded=1;"+F+PROMPT+"fontSize=12;")
v("<b>×K</b>",478,128,40,24,T(14,f"fontColor={BLUEB};"))
P2=v("<b>$$\\mathbf{p}^{\\mathrm{det}}\\in\\mathbb{R}^{8\\times768}$$</b><font style='font-size:10px'>detection prompt</font>",258,800,200,62,"rounded=1;"+F+PROMPT+"fontSize=12;")
e(P1,VIT,A(BLUEB,2),""); e(P2,VIT,A(ORGB,2),"")
e(B1,VIT,A("#333333",2.5),"$$x$$")
# routing lanes
def routing(y,col):
    r1=v("<b>Prototype distance</b><br>$$d(x)=100\\big(1-\\max_c\\cos(\\phi(x;\\mathbf{p}),\\mathbf{w}_c)\\big)$$",605,y,285,74,"rounded=1;"+F+"fillColor=#FFFFFF;"+f"strokeColor={col};fontSize=11;")
    r2=v("<b>FIFO 512</b> · state $$\\xi_t$$ (carried across batches)",605,y+92,285,40,"rounded=1;"+F+PURP+"fontSize=11;")
    r3=v("<b>K-Means</b> (K=2) · low-score cluster = ID",605,y+150,285,40,"rounded=1;"+F+"fillColor=#FFFFFF;"+f"strokeColor={col};fontSize=11;")
    e(r1,r2,A(col,1.5)); e(r2,r3,A(col,1.5)); e(r2,r2,"endArrow=classic;html=1;strokeWidth=1.2;strokeColor=#7A4FB5;curved=1;")
    a=v("$$\\widehat{\\mathcal{A}}_t$$<br><font style='font-size:10px'>ID candidates</font>",615,y+215,120,64,"ellipse;"+F+f"fillColor=#DFF2E5;strokeColor={GREEN};strokeWidth=2;fontSize=12;")
    r=v("$$\\widehat{\\mathcal{R}}_t$$<br><font style='font-size:10px'>OOD candidates</font>",760,y+215,120,64,"ellipse;"+F+f"fillColor=#F8DEDB;strokeColor={RED};strokeWidth=2;fontSize=12;")
    e(r3,a,A(GREEN,1.5)); e(r3,r,A(RED,1.5))
    return r1,a,r
R1c,Ac,Rc=routing(118,BLUEB); R1d,Ad,Rd=routing(584,ORGB)
e(VIT,R1c,A(BLUEB,2.5),"$$\\phi(x;\\mathbf{p}^{(k)})$$")
e(VIT,R1d,A(ORGB,2.5),"$$\\phi(x;\\mathbf{p}^{\\mathrm{det}})$$")
# update boxes
def update(y,col,fill,title,setlab,stack):
    if stack:
        for o in (14,7): v("",940+o,y+o,420,150,"rounded=1;"+F+fill)
    L=v(f"<b>{title}</b>  {setlab}<br>$$\\mathcal{{L}}_{{\\mathrm{{stat}}}}=\\|\\hat{{\\boldsymbol\\mu}}_{{\\mathcal{{A}}}}-\\boldsymbol\\mu_S\\|_2+\\|\\hat{{\\boldsymbol\\sigma}}_{{\\mathcal{{A}}}}-\\boldsymbol\\sigma_S\\|_2$$"
        f"$$\\mathcal{{L}}_{{\\mathrm{{reg}}}}=\\|\\mathrm{{sim}}(Z_{{\\mathcal{{A}},\\mathbf{{p}}}})-\\mathrm{{sim}}(Z_{{\\mathcal{{A}},\\mathrm{{raw}}}})\\|_F$$"
        f"$$\\mathcal{{L}}=\\mathcal{{L}}_{{\\mathrm{{stat}}}}+0.5\\,\\mathcal{{L}}_{{\\mathrm{{reg}}}}$$",940,y,420,150,"rounded=1;"+F+fill+"fontSize=11;")
    O=v("<b>Persistent AdamW</b> (state not reset)<br>$$\\mathbf{m}_t=\\beta_1\\mathbf{m}_{t-1}+(1-\\beta_1)\\mathbf{g}_t,\\ \\ \\mathbf{v}_t=\\beta_2\\mathbf{v}_{t-1}+(1-\\beta_2)\\mathbf{g}_t^2$$"
        "$$\\mathbf{p}_{t+1}=(1-\\eta'\\lambda)\\mathbf{p}_t-\\eta'\\,\\hat{\\mathbf{m}}_t/(\\sqrt{\\hat{\\mathbf{v}}_t}+\\epsilon),\\ \\ \\eta'=\\gamma\\eta$$",940,y+190,330,120,"rounded=1;"+F+PURP+"fontSize=11;")
    S=v("$$\\omega_t$$<br><font style='font-size:9px'>(m, v, t)</font>",1290,y+205,60,80,"shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=10;"+F+"fillColor=#D9C6EE;strokeColor=#7A4FB5;fontSize=12;")
    e(L,O,A(col,2),"$$\\nabla_{\\mathbf{p}}\\mathcal{L}$$"); e(S,O,A("#7A4FB5",1.5,"dashed=1;"),""); e(O,S,A("#7A4FB5",1.5,"dashed=1;"),"carried")
    return L,O,S
L1,O1,S1=update(110,BLUEB,BLUE,"Classification loss","on $$\\mathcal{A}^{(k)}_t=\\widehat{\\mathcal{A}}_t$$",True)
L2,O2,S2=update(576,ORGB,ORG,"Detection loss","on $$\\mathcal{A}^{\\mathrm{det}}_t=\\mathcal{B}_t$$",False)
# key routing arrows
e(Ac,L1,A(GREEN,3.5),"ID only")
X=v("⊘",895,330,30,30,T(22,f"fontColor={RED};fontStyle=1;"))
e(Rc,X,A(RED,1.5,"dashed=1;endArrow=none;"),"")
v("<font color='#C0392B'><b>filtered</b></font>",870,360,80,18,T(10))
e(Ad,L2,A(GREEN,2.5),"")
e(Rd,L2,A(RED,3.5),"admit all")
badge("1",900,760); v("<b>unknowns used<br>for detection</b>",828,786,120,30,T(10,f"fontColor={RED};"))
# raw-feature reference (dashed gray) and source stats
e(VIT,L1,A("#9A9A9A",1.2,"dashed=1;"),"$$S^{\\mathrm{raw}}$$",pts=[(575,250),(575,96),(1150,96)])
e(VIT,L2,A("#9A9A9A",1.2,"dashed=1;"),"",pts=[(575,730),(575,560),(1150,560)])
e(B2,L2,A("#9A9A9A",1.2,"dashed=1;"),"target",pts=[(115,990),(1020,990)])
e(B2,L1,A("#9A9A9A",1.2,"dashed=1;"),"",pts=[(20,690),(20,100),(1000,100)])
# DOCO contrast note
v("<font style='font-size:10px'><s>DOCO: optimizer re-created every batch → fixed-size sign step</s></font>",940,430,330,30,"rounded=1;"+F+"fillColor=#FFFFFF;strokeColor=#AAAAAA;dashed=1;fontColor=#777777;")
badge("2",1352,300); v("<b>within-trajectory<br>variance reduction</b>",1290,328,110,30,T(10,"fontColor=#7A4FB5;"))
# feedback loops
e(O1,P1,A(BLUEB,2,"curved=1;dashed=0;"),"$$\\mathbf{p}^{(k)}_{t+1}$$",pts=[(1105,70),(360,70)])
e(O2,P2,A(ORGB,2,"curved=1;"),"$$\\mathbf{p}^{\\mathrm{det}}_{t+1}$$",pts=[(1105,955),(360,955)])
# outputs
Y1=v("<b>Variance reduction: average of K paths</b><br>$$\\hat y(x)=\\arg\\max_c\\ \\tfrac{1}{K}\\sum_{k=1}^{K}\\mathrm{softmax}\\big(\\mathbf{z}^{(k)}(x)\\big)_c$$<font style='font-size:10px'>ID candidates: logits with p<sub>t</sub> (pre-update) · OOD candidates: logits with p<sub>t+1</sub></font>",1410,190,350,150,"rounded=1;"+F+BLUE+"strokeWidth=2;fontSize=11;")
Y2=v("<b>Energy score</b><br>$$s(x)=\\log\\sum_{c=1}^{1000}\\exp\\big(z^{\\mathrm{det}}_c(x)\\big)$$<font style='font-size:10px'>high = known · low = unknown<br>class prediction of this path is not used</font>",1410,620,350,140,"rounded=1;"+F+ORG+"strokeWidth=2;fontSize=11;")
e(O1,Y1,A(BLUEB,2.5),"$$\\mathbf{z}^{(k)}(x)$$"); e(O2,Y2,A(ORGB,2.5),"$$\\mathbf{z}^{\\mathrm{det}}(x)$$")
badge("3",1745,176); v("<b>across-trajectory<br>variance reduction</b>",1600,350,160,30,T(10,f"fontColor={BLUEB};"))
v("<b>Detection mechanism</b><br><font style='font-size:10px'>unknowns are aligned to source statistics → their feature norm shrinks → energy drops → known/unknown energy separate</font>",1410,800,350,80,"rounded=1;"+F+"fillColor=#FFFFFF;strokeColor=#D47A1E;dashed=1;fontSize=11;")
# evaluation
M1=v("<b>ACC</b><br><font style='font-size:10px'>known accuracy</font>",1820,230,160,60,"rounded=1;"+F+BLUE+"fontSize=13;")
M2=v("<b>AUROC</b><br><font style='font-size:10px'>known vs unknown</font>",1820,660,160,60,"rounded=1;"+F+ORG+"fontSize=13;")
M3=v("<b>H-score</b><br>$$H=\\frac{2\\cdot\\mathrm{ACC}\\cdot\\mathrm{AUROC}}{\\mathrm{ACC}+\\mathrm{AUROC}}$$",1800,430,200,100,"rounded=1;"+F+"fillColor=#FFFFFF;strokeColor=#333333;strokeWidth=2;fontSize=12;")
e(Y1,M1,A(BLUEB,2.5),"$$\\hat y$$"); e(Y2,M2,A(ORGB,2.5),"$$s(x)$$"); e(M1,M3,A("#333333",2)); e(M2,M3,A("#333333",2))
# legend
v("<b>Legend</b><br>"
  "<span style='background:#F2F2F2'>&#9634;</span> 🔒 frozen / shared<br>"
  "<font color='#E8710A'>&#9632;</font> trainable prompt<br>"
  "<font color='#7A4FB5'>&#9673;</font> state carried across batches<br>"
  "<font color='#2E8B57'>&#10230;</font> ID samples &nbsp; <font color='#C0392B'>&#10230;</font> OOD samples<br>"
  "<font color='#2F6DB5'>&#8630;</font> / <font color='#D47A1E'>&#8630;</font> prompt update (classification / detection)<br>"
  "<font color='#C0392B'>⊘</font> filtered from update &nbsp; ①②③ contributions",
  1800,790,230,170,"rounded=1;"+F+"fillColor=#FFFFFF;strokeColor=#999999;fontSize=10;align=left;spacingLeft=8;verticalAlign=top;")
v("<i>Figure: VRDD framework. One frozen ViT-B/16 is shared by K classification paths and one detection path that differ only in their visual prompts. Each path routes samples by prototype distance (FIFO + K-Means). The classification paths update only on ID candidates and the detection path on all samples; all paths minimise source-statistics alignment with an AdamW whose state persists across batches. Class predictions average K classification paths; the unknown score is the energy of the detection path.</i>",30,1010,2000,50,T(12,"align=left;"))
xml=('<mxfile host="app.diagrams.net"><diagram id="vrddq1" name="VRDD framework (Q1)"><mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="2060" pageHeight="1080" math="1" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'+"".join(C)+"</root></mxGraphModel></diagram></mxfile>")
open("VRDD_Q1_framework.drawio","w",encoding="utf-8").write(xml); print("cells",len(C))
