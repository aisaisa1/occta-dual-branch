"""VRDD_ref_style.drawio - VRDD framework in compact left-to-right paper style (reference-figure style)."""
from xml.sax.saxutils import escape
C=[];n=[0]
def q(s): return escape(s,{'"':"&quot;"})
def V(val,x,y,w,h,st):
    n[0]+=1;i=f"v{n[0]}";C.append(f'<mxCell id="{i}" value="{q(val)}" style="html=1;whiteSpace=wrap;fontFamily=Helvetica;{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>');return i
def E(s,t,col,w=2,lab="",ex=None,ey=None,nx=None,ny=None,pts=None,extra="",fc=None):
    n[0]+=1;i=f"e{n[0]}"
    st=f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=5;jumpStyle=arc;jumpSize=8;strokeColor={col};strokeWidth={w};fontFamily=Helvetica;fontSize=10;fontColor={fc or col};labelBackgroundColor=#FFFFFF;"
    for k,vv in (("exitX",ex),("exitY",ey),("entryX",nx),("entryY",ny)):
        if vv is not None: st+=f"{k}={vv};"
    if ex is not None: st+="exitDx=0;exitDy=0;"
    if nx is not None: st+="entryDx=0;entryDy=0;"
    arr=("<Array as=\"points\">"+"".join(f'<mxPoint x="{a}" y="{b}"/>' for a,b in pts)+"</Array>") if pts else ""
    C.append(f'<mxCell id="{i}" value="{q(lab)}" style="{st}{extra}" edge="1" parent="1" source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>');return i
def L(x1,y1,x2,y2,st):
    n[0]+=1;C.append(f'<mxCell id="l{n[0]}" value="" style="html=1;endArrow=none;{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/></mxGeometry></mxCell>')
BL="#5B8FCC"; OR="#EE8A3C"; GR="#8C8C8C"; RD="#E0201B"; GN="#2E9B57"
BOXB="rounded=1;arcSize=18;fillColor=#DAE8FC;strokeColor=#6C8EBF;fontSize=13;"
BOXO="rounded=1;arcSize=18;fillColor=#FCDCC4;strokeColor=#E8955A;fontSize=13;"
BOXG="rounded=1;arcSize=18;fillColor=#EDEDED;strokeColor=#A6A6A6;fontSize=12;"
TXT=lambda s=10,c="#333333",ex="": f"text;strokeColor=none;fillColor=none;fontSize={s};fontColor={c};align=center;verticalAlign=middle;{ex}"
def stack(lab,x,y,w,h,st,k=True):
    if k:
        for o in (8,4): V("",x+o,y-o,w,h,st)
    return V(lab,x,y,w,h,st)
# ---------- Inputs ----------
PK=stack("\(\mathbf{p}^{(k)}\)",20,440,60,36,BOXB); V("<b>×K</b>",78,416,30,16,TXT(11,BL))
V("Classification<br>prompts",4,404,80,26,TXT(9,BL,"labelBackgroundColor=#FFFFFF;"))
PD=V("\(\mathbf{p}^{\mathrm{det}}\)",20,500,60,36,BOXO)
V("Detection<br>prompt",4,540,80,26,TXT(9,OR,"labelBackgroundColor=#FFFFFF;"))
# ---------- ViT with visual prompt (vertical, shallow prompt) ----------
X0,X1=112,404
V("<b>ViT-B/16</b> · 12 layers · ❄ frozen<br><font style='font-size:9px'>one shared encoder, run once per prompt (K+1 passes)</font>",X0,236,X1-X0,36,TXT(11,"#1F2D4D"))
LAY="rounded=1;arcSize=20;fillColor=#D9D9D9;strokeColor=#7F7F7F;fontSize=11;"
def layer(y,lab):
    V("",X0,y,X1-X0,26,LAY); V("❄",X0+4,y+2,22,22,TXT(13,"#3D85C6")); V(lab,X0+30,y,X1-X0-40,26,TXT(11,"#1A1A1A"))
CLSST="rounded=0;fillColor=#FFE599;strokeColor=#B8860B;fontSize=8;fontStyle=1;"
PRST="rounded=0;fillColor=#E06650;strokeColor=#8B2E1F;fontSize=9;fontColor=#FFFFFF;"
GST="rounded=0;fillColor=#D0D0D0;strokeColor=#8C8C8C;fontSize=8;"
cx=[132,175,211,264,296,356,386]   # CLS, p1, p8, patch1, patch2, patchN-1, patchN
def tokens(y,first):
    V("[CLS]",114,y,36,20,CLSST)
    for c in (175,211): V("🔥" if first else "",c-15,y,30,20,PRST if first else GST)
    V("⋯",190,y,6,20,TXT(9))
    for c in (264,296,356,386): V("",c-14,y,28,20,GST+"fontSize=7;" if True else "")
    V("⋯",312,y,40,20,TXT(12))
def up(y1,y2,xs,col=BL,dash=False):
    for x in xs: L(x,y1,x,y2,f"endArrow=block;endFill=1;endSize=4;strokeColor={col};strokeWidth=1.3;"+("dashed=1;" if dash else ""))
def grad(y1,y2,xs):
    for x in xs: L(x+6,y1,x+6,y2,f"endArrow=open;endSize=5;strokeColor={RD};strokeWidth=1.2;dashed=1;")
tokens(560,True)
V("\(\mathbf{e}^1_0\)",250,560,28,20,TXT(8)); V("\(\mathbf{e}^2_0\)",282,560,28,20,TXT(8)); V("\(\mathbf{e}^N_0\)",372,560,28,20,TXT(8))
layer(512,"Transformer Layer 1")
up(560,538,cx)
tokens(470,False); up(512,490,cx); grad(512,560,[169,205])
layer(420,"Transformer Layer 2"); up(470,446,cx); grad(420,470,[169,205])
V("• • •",X0,392,X1-X0,20,TXT(14,"#555555"))
up(420,412,cx); up(392,382,cx)
layer(356,"Transformer Layer 12")
OUT=V("[CLS]",114,312,36,20,CLSST); up(356,332,[132])
V("\(\mathbf{e}^0_{12}\)",80,312,32,20,TXT(10))
V("∇p",218,494,30,14,TXT(9,RD,"fontStyle=1;"))
# prompt selector + test batch
PG=V("",156,558,74,24,"rounded=0;fillColor=none;strokeColor=none;")
PAT=V("",248,558,156,24,"rounded=0;fillColor=none;strokeColor=none;")
SEL=V("\(\mathbf{p}\in\{\mathbf{p}^{(k)},\mathbf{p}^{\mathrm{det}}\}\)<br><font style='font-size:8px'>8 prompt tokens, trainable</font>",140,604,110,38,"rounded=1;arcSize=20;fillColor=#FFFFFF;strokeColor=#E06650;strokeWidth=1.5;fontSize=10;")
E(PK,SEL,BL,2,ex=1,ey=0.5,nx=0,ny=0.5,pts=[(118,458),(118,623)])
E(PD,SEL,OR,2,ex=1,ey=0.5,nx=0,ny=0.5,pts=[(118,518),(118,623)])
E(SEL,PG,"#E06650",2,ex=0.5,ey=0,nx=0.5,ny=1)
XT=V("\(x_t\)",296,606,60,34,BOXG)
V("test batch<br>(no labels)",356,606,64,34,TXT(9))
E(XT,PAT,GR,2,"patch embed",ex=0.5,ey=0,nx=0.5,ny=1)
# ---------- CLS features ----------
FB=stack("\(\phi^{(k)}\)",440,212,60,36,BOXB); FO=V("\(\phi^{\mathrm{det}}\)",440,472,60,36,BOXO)
E(OUT,FB,BL,2.5,"output CLS",ex=0.5,ey=0,nx=0,ny=0.5,pts=[(132,292),(418,292),(418,230)])
E(OUT,FO,OR,2.5,"",ex=0.5,ey=0,nx=0,ny=0.5,pts=[(132,292),(418,292),(418,490)])
V("LayerNorm",424,292,60,14,TXT(8,"#666666"))
# separator
L(420,360,1020,360,"dashed=1;dashPattern=6 5;strokeColor=#9A9A9A;strokeWidth=1.2;")
V("<i>paths share no state or gradients</i>",560,346,220,14,TXT(9,"#7A7A7A","labelBackgroundColor=#FFFFFF;"))
# ---------- Routing rows ----------
def routing(yc,col,box,up):
    cy=yc-18
    V("",525,yc-40,310,80,f"rounded=1;arcSize=8;fillColor=none;strokeColor={col};dashed=1;strokeWidth=1.5;")
    V("Routing (FIFO state \\(\\xi_t\\) per path)",528,yc-40 if up else yc+24,200,16,TXT(9,col,"align=left;"))
    d=V("\\(d(x)\\)",540,cy,80,36,box)
    V("",650,cy-2,46,40,"rounded=0;fillColor=none;strokeColor=none;")
    cols=["#B4A7D6","#8E7CC3","#D9D2E9","#674EA7","#B4A7D6","#8E7CC3"]
    for j,c in enumerate(cols): V("",652,cy+j*6,42,5,f"rounded=0;fillColor={c};strokeColor=#FFFFFF;")
    fifo=V("",650,cy-1,46,38,"rounded=0;fillColor=none;strokeColor=#674EA7;")
    V("FIFO 512",640,cy+38 if up else cy-14,66,12,TXT(8,"#674EA7"))
    km=V("K-Means<br>(k=2)",728,cy,80,36,box+"fontSize=11;")
    E(d,fifo,col,1.8); E(fifo,km,col,1.8)
    A=V("\\(\\hat{\\mathcal{A}}_t\\)",860,cy,52,36,"rounded=1;arcSize=18;fillColor=#D5EDDD;strokeColor=#2E9B57;fontSize=13;")
    R=V("\\(\\hat{\\mathcal{R}}_t\\)",860,(cy-70) if up else (cy+70),52,36,"rounded=1;arcSize=18;fillColor=#F8D7D5;strokeColor=#E0201B;fontSize=13;")
    E(km,A,GN,1.8,"ID",fc=GN); E(km,R,RD,1.8,"OOD",ex=0.5,ey=0 if up else 1,nx=0,ny=0.5,fc=RD)
    return d,A,R
dB,AB,RB=routing(140,BL,BOXB,True); dO,AO,RO=routing(580,OR,BOXO,False)
V("\\(d(x)=100\\big(1-\\max_c\\cos(\\phi,\\mathbf{w}_c)\\big)\\)",508,66,230,22,TXT(10,"#404040"))
E(FB,dB,BL,2,ex=0.5,ey=0,nx=0,ny=0.5,pts=[(470,140)])
E(FO,dO,OR,2,ex=0.5,ey=1,nx=0,ny=0.5,pts=[(470,580)])
# blue: R excluded
V("⊘ excluded from update",918,52,130,18,TXT(10,RD,"align=left;fontStyle=1;"))
# ---------- Alignment loss ----------
MB=stack("\\(\\hat{\\mu},\\hat{\\sigma}\\)",960,122,64,36,BOXB,False); MO=V("\\(\\hat{\\mu},\\hat{\\sigma}\\)",960,562,64,36,BOXO)
E(AB,MB,GN,3,"ID only",fc=GN)
E(AO,MO,GN,2,"")
E(RO,MO,RD,3,"admit all",ex=1,ey=0.5,nx=0.5,ny=1,pts=[(992,650)],fc=RD)
LB=V("\\(\\mathcal{L}^{(k)}\\)",1060,122,56,36,TXT(16,"#000000")); LO=V("\\(\\mathcal{L}^{\\mathrm{det}}\\)",1060,562,56,36,TXT(16,"#000000"))
E(MB,LB,GR,1.8); E(MO,LO,GR,1.8)
SS=V("\\(\\boldsymbol{\\mu}_S,\\boldsymbol{\\sigma}_S\\)<br><font style='font-size:8px'>source stats 🔒<br>fixed target, read-only<br>same for every path</font>",1030,326,110,68,BOXG)
E(SS,LB,GR,1.5,"target",ex=0.5,ey=0,nx=0.5,ny=1,extra="dashed=1;")
E(SS,LO,GR,1.5,"target",ex=0.5,ey=1,nx=0.5,ny=0,extra="dashed=1;")
V("\\(\\mathcal{L}=\\|\\hat\\mu-\\mu_S\\|+\\|\\hat\\sigma-\\sigma_S\\|+0.5\\,\\mathcal{L}_{\\mathrm{reg}}\\)",920,164,250,20,TXT(9,"#404040"))
V("Decoupled detection path",900,662,170,16,TXT(11,RD,"fontStyle=1;"))
# ---------- Persistent AdamW + feedback ----------
OB=V("<b>Persistent AdamW</b><br><font style='font-size:10px'>state \\(\\omega_t=(\\mathbf{m},\\mathbf{v},t)\\) kept, \\(\\eta'=\\gamma\\eta\\)</font>",1160,40,210,56,"rounded=0;fillColor=#E2F0D9;strokeColor=#82B366;strokeWidth=2;fontSize=13;")
OO=V("<b>Persistent AdamW</b><br><font style='font-size:10px'>separate state \\(\\omega^{\\mathrm{det}}_t\\), \\(\\eta'=\\gamma\\eta\\)</font>",1160,624,210,56,"rounded=0;fillColor=#E2F0D9;strokeColor=#82B366;strokeWidth=2;fontSize=13;")
E(LB,OB,RD,1.8,"",ex=1,ey=0.5,nx=0,ny=0.5,pts=[(1136,140),(1136,68)])
E(LO,OO,RD,1.8,"",ex=1,ey=0.5,nx=0,ny=0.5,pts=[(1136,580),(1136,652)])
V("Source-statistics alignment",1120,104,180,16,TXT(10,RD,"fontStyle=1;"))
E(OB,PK,RD,2,"Prompt update  \\(\\mathbf{p}^{(k)}_{t+1}\\)  (optimizer state persists)",ex=0.5,ey=0,nx=0.5,ny=0,pts=[(1265,16),(50,16)])
E(OO,PD,RD,2,"Prompt update  \\(\\mathbf{p}^{\\mathrm{det}}_{t+1}\\)",ex=0.5,ey=1,nx=0.5,ny=1,pts=[(1265,716),(50,716)])
# ---------- Logits & predictions ----------
HB=V("head<br>\\(\\mathbf{W},\\mathbf{b}\\) 🔒",528,280,66,40,BOXG+"fontSize=10;"); HO=V("head<br>\\(\\mathbf{W},\\mathbf{b}\\) 🔒",528,400,66,40,BOXG+"fontSize=10;")
E(FB,HB,BL,2,ex=0.5,ey=1,nx=0,ny=0.5,pts=[(470,300)]); E(FO,HO,OR,2,ex=0.5,ey=0,nx=0,ny=0.5,pts=[(470,420)])
ZB=stack("\\(\\mathbf{z}^{(k)}\\)",634,282,60,36,BOXB); ZO=V("\\(\\mathbf{z}^{\\mathrm{det}}\\)",634,402,60,36,BOXO)
E(HB,ZB,BL,2); E(HO,ZO,OR,2)
AVG=V("",1170,285,30,30,"shape=orEllipse;perimeter=ellipsePerimeter;fillColor=#FFFFFF;strokeColor=#5B8FCC;strokeWidth=2;")
E(ZB,AVG,BL,2.5,"softmax, all K paths")
V("\\(\\tfrac{1}{K}\\sum_k\\)",1150,316,70,20,TXT(10,BL))
V("Â: logits from \\(\\mathbf{p}_t\\)  ·  R̂: logits from \\(\\mathbf{p}_{t+1}\\)",720,252,300,18,TXT(9,"#666666"))
YB=V("\\(\\hat{y}\\)",1250,282,60,36,BOXB); E(AVG,YB,BL,2.5)
V("Variance reduction<br>(average of K paths)",1210,232,150,30,TXT(10,RD,"fontStyle=1;"))
EN=V("logsumexp",1150,404,72,32,"rounded=1;arcSize=30;fillColor=#FFFFFF;strokeColor=#EE8A3C;strokeWidth=2;fontSize=10;")
E(ZO,EN,OR,2.5,"logits of detection path only")
SX=V("\\(s(x)\\)",1250,402,60,36,BOXO); E(EN,SX,OR,2.5)
V("Energy score<br>(low ⇒ unknown)",1215,444,150,30,TXT(10,RD,"fontStyle=1;"))
# ---------- Outputs / Evaluation ----------
ACC=V("<b>ACC</b><br><font style='font-size:9px'>known class</font>",1400,280,90,40,BOXB+"fontSize=12;")
AUC=V("<b>AUROC</b><br><font style='font-size:9px'>known vs unknown</font>",1400,400,90,40,BOXO+"fontSize=12;")
H=V("<b>H-score</b><br><font style='font-size:9px'>harmonic mean</font>",1530,340,90,40,"rounded=1;arcSize=18;fillColor=#FFFFFF;strokeColor=#333333;strokeWidth=2;fontSize=12;")
E(YB,ACC,BL,2.5); E(SX,AUC,OR,2.5)
E(ACC,H,"#333333",1.8,ex=1,ey=0.5,nx=0.5,ny=0); E(AUC,H,"#333333",1.8,ex=1,ey=0.5,nx=0.5,ny=1)
# ---------- Stage brackets ----------
for x1,x2,lab in ((4,100,"Inputs"),(108,408,"Frozen ViT-B/16 + visual prompt"),(424,512,"CLS features"),(520,840,"Head &amp; routing"),(850,1140,"Alignment loss"),(1145,1375,"Update &amp; predictions"),(1390,1625,"Evaluation")):
    V("",x1,738,x2-x1,8,f"shape=partialRectangle;top=0;left=1;right=1;bottom=1;fillColor=none;strokeColor={BL};strokeWidth=1.2;")
    V(lab,x1,748,x2-x1,18,TXT(11,"#333333"))
xml=('<mxfile host="app.diagrams.net"><diagram id="vrddref" name="VRDD framework"><mxGraphModel dx="1600" dy="900" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1660" pageHeight="790" math="1" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'+"".join(C)+"</root></mxGraphModel></diagram></mxfile>")
open("VRDD_ref_style.drawio","w",encoding="utf-8").write(xml);print("cells",len(C))
