r"""VRDD_compact.drawio - compact process-oriented overview (DPCore-like panel style, VRDD content)."""
from xml.sax.saxutils import escape
C=[];n=[0]
def q(s): return escape(s,{'"':"&quot;"})
def V(val,x,y,w,h,st):
    n[0]+=1;i=f"v{n[0]}";C.append(f'<mxCell id="{i}" value="{q(val)}" style="html=1;whiteSpace=wrap;fontFamily=Helvetica;{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>');return i
def L(x1,y1,x2,y2,st,pts=None,lab=""):
    n[0]+=1;arr=("<Array as=\"points\">"+"".join(f'<mxPoint x="{a}" y="{b}"/>' for a,b in pts)+"</Array>") if pts else ""
    C.append(f'<mxCell id="l{n[0]}" value="{q(lab)}" style="html=1;fontFamily=Helvetica;fontSize=11;labelBackgroundColor=#FFFFFF;{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>{arr}</mxGeometry></mxCell>')
AR=lambda col="#000000",w=1.5,ex="": f"endArrow=block;endFill=1;endSize=5;strokeColor={col};strokeWidth={w};{ex}"
NA=lambda col="#333333",w=1,ex="": f"endArrow=none;strokeColor={col};strokeWidth={w};{ex}"
T=lambda s=12,c="#000000",ex="": f"text;strokeColor=none;fillColor=none;fontSize={s};fontColor={c};align=center;verticalAlign=middle;{ex}"
PANEL=lambda col: f"rounded=1;arcSize=5;fillColor=none;strokeColor={col};strokeWidth=2.5;dashed=1;dashPattern=8 6;"
FLEX="shape=flexArrow;endArrow=classic;width=10;endWidth=20;endSize=6;fillColor=#D9D9D9;strokeColor=#7F7F7F;"
B1,B2,B3="#3A78C2","#5B9BD5","#8FBCE6"; OR="#F08C3A"; GN="#2E9B57"; RD="#E0201B"; PU="#7A4FB5"
circ=lambda col,fc="#000000": f"ellipse;fillColor={col};strokeColor=#333333;strokeWidth=1.2;fontSize=10;fontColor={fc};"
def dot(x,y,col,op=100,s=10): V("",x,y,s,s,f"ellipse;fillColor={col};strokeColor=none;opacity={op};")
def sq(x,y,col,op=100): V("",x,y,13,13,f"rounded=0;fillColor={col};strokeColor=#FFFFFF;opacity={op};")
# ================= time t =================
V("At time<br>step \\(t\\)",8,8,76,40,"rounded=1;fillColor=none;strokeColor=#333333;dashed=1;dashPattern=1 3;fontSize=12;")
V("Test Batch",8,120,90,16,T(11))
BT=V("",14,138,76,32,"rounded=0;fillColor=#E6A0E0;strokeColor=#7A3B75;strokeWidth=1.5;")
for c,x in ((GN,20),(GN,34),(RD,48),(GN,62),(RD,76)): dot(x,149,c)
V("\\(\\mathcal{B}_t\\)",14,172,76,18,T(13))
# ---------- ① shared frozen encoder ----------
V("<b>① Shared Frozen Encoder</b>",112,10,276,24,T(14))
V("",112,38,276,240,PANEL("#243447"))
for j,(col,lab,fc) in enumerate(((B1,"\\(\\mathbf{p}^{1}\\)","#FFFFFF"),(B2,"\\(\\mathbf{p}^{2}\\)","#000000"),(B3,"\\(\\mathbf{p}^{3}\\)","#000000"),(OR,"\\(\\mathbf{p}^{\\mathrm{det}}\\)","#000000"))):
    V(lab,124,62+j*46,36,36,circ(col,fc)); L(160,80+j*46,206,262,AR("#555555",1.1))
V("\\(K{+}1\\)<br>prompts",116,240,52,30,T(9,"#333333"))
LAY="rounded=1;arcSize=30;fillColor=#D9D9D9;strokeColor=#7F7F7F;fontSize=10;"
for y,lab in ((206,"❄ Transformer Layer 1"),(160,"❄ Transformer Layer 2"),(108,"❄ Transformer Layer 12")):
    V(lab,196,y,184,20,LAY)
V("• • •",196,134,184,18,T(12,"#555555"))
V("[CLS]",200,236,30,16,"fillColor=#FFE599;strokeColor=#B8860B;fontSize=7;fontStyle=1;")
for x in (234,258): V("🔥",x,236,22,16,"fillColor=#E06650;strokeColor=#8B2E1F;fontSize=8;")
for x in (290,312,334,356): V("",x,236,18,16,"fillColor=#D0D0D0;strokeColor=#8C8C8C;")
for x in (215,245,269,299,321,343,365):
    L(x,236,x,226,AR(B1,1)); L(x,206,x,180,AR(B1,1)); L(x,160,x,152,AR(B1,1)); L(x,134,x,128,AR(B1,1))
for x in (251,275): L(x,226,x,236,"endArrow=open;endSize=4;strokeColor=#E0201B;dashed=1;strokeWidth=1;")
V("[CLS]",200,74,30,16,"fillColor=#FFE599;strokeColor=#B8860B;fontSize=7;fontStyle=1;"); L(215,108,215,90,AR(B1,1.2))
V("\\(\\phi^{k},\\ \\mathbf{z}^{k}\\)",234,70,80,24,T(12))
V("prompt",232,254,52,14,T(8,"#8B2E1F")); V("patches of \\(\\mathcal{B}_t\\)",290,254,86,14,T(8))
L(90,154,104,154,AR("#000000",1.5),pts=[]); L(104,154,104,282,NA("#000000",1.5)); L(104,282,334,282,NA("#000000",1.5)); L(334,282,334,252,AR("#000000",1.5))
L(392,150,420,150,FLEX)
# ---------- ② routing ----------
V("<b>② Distance-based Routing</b>",424,10,286,24,T(14))
V("",424,38,286,240,PANEL(PU))
V("\\(d(x)=100\\,\\big(1-\\max_c\\cos(\\phi(x),\\mathbf{w}_c)\\big)\\)",432,44,270,24,"rounded=1;fillColor=#E7E6E6;strokeColor=none;fontSize=11;")
L(436,150,700,150,AR("#333333",1.2)); V("\\(d(x)\\)",676,152,30,16,T(11))
for x,y in ((444,128),(458,136),(470,124),(484,134),(498,128),(512,136),(528,126)): dot(x,y,GN)
for x,y in ((590,130),(606,124),(620,136),(640,128),(660,134)): dot(x,y,RD)
V("◆",486,96,16,16,T(14,GN)); V("◆",618,96,16,16,T(14,RD))
L(560,84,560,158,NA(PU,1.6,"dashed=1;"))
V("K-Means (k=2)",520,74,80,12,T(9,PU))
V("\\(\\hat{\\mathcal{A}}_t\\) : ID candidates",436,158,120,18,T(10,GN,"fontStyle=1;"))
V("\\(\\hat{\\mathcal{R}}_t\\) : OOD candidates",574,158,130,18,T(10,RD,"fontStyle=1;"))
cols=[GN,GN,RD,GN,GN,GN,RD,GN,RD,GN,GN,RD,GN,GN]
for j,c in enumerate(cols): sq(452+j*15,212,c,70)
L(690,218,668,218,AR("#555555",1.2)); V("new",672,200,30,12,T(8))
L(452,218,436,218,AR("#999999",1.2)); V("oldest",428,226,36,12,T(8,"#999999"))
V("FIFO memory \\(\\xi_t\\) (512 scores, carried across batches)",436,232,264,16,T(10,PU))
L(560,210,560,180,AR(PU,1.4)); V("fit",562,186,22,14,T(9,PU,"align=left;"))
V("one router per path",436,254,264,16,T(9,"#555555"))
L(714,150,742,150,FLEX)
# ---------- ③ decoupled persistent update ----------
V("<b>③ Decoupled Persistent Update</b>",746,10,300,24,T(14))
V("",746,38,300,240,PANEL(GN))
V("\\(\\mathbf{p}^{k}\\)",756,50,30,30,circ(B1,"#FFFFFF"))
for x in (796,810,824): dot(x,60,GN)
V("<b>✓</b>",834,52,18,22,T(14,GN))
for x in (870,884): dot(x,60,RD,35)
V("<b>✕</b>",896,52,18,22,T(14,RD)); V("ID only",920,54,70,18,T(11,B1,"align=left;fontStyle=1;"))
V("\\(\\mathbf{p}^{\\mathrm{det}}\\)",756,90,30,30,circ(OR))
for x in (796,810,824): dot(x,100,GN)
for x in (848,862): dot(x,100,RD)
V("<b>✓</b>",874,92,18,22,T(14,GN)); V("admit all",920,94,70,18,T(11,OR,"align=left;fontStyle=1;"))
V("\\(\\mathcal{L}=\\|\\hat{\\boldsymbol\\mu}-\\boldsymbol\\mu_S\\|_2+\\|\\hat{\\boldsymbol\\sigma}-\\boldsymbol\\sigma_S\\|_2+\\lambda\\mathcal{L}_{\\mathrm{reg}}\\)",752,126,288,26,T(11))
for rx,ry in ((60,34),(40,22),(18,10)): V("",818-rx,222-ry,2*rx,2*ry,"ellipse;fillColor=none;strokeColor=#BBBBBB;")
L(764,262,812,222,AR(PU,2.2,"curved=1;"),pts=[(782,232)])
L(764,262,812,226,AR("#AAAAAA",1.1,"dashed=1;"),pts=[(790,252),(772,238),(800,240),(786,226),(808,232)])
V("persistent \\(\\omega_t\\)",748,160,80,14,T(9,PU,"fontStyle=1;")); V("reset each batch",822,262,80,12,T(8,"#999999"))
V("\\(\\omega_t\\)<br><font style='font-size:9px'>\\((\\mathbf{m},\\mathbf{v})\\)</font>",920,176,54,62,"shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=8;fillColor=#D9C6EE;strokeColor=#7A4FB5;fontSize=13;")
L(974,196,974,226,AR(PU,1.6,"curved=1;"),pts=[(1004,196),(1004,226)])
V("\\(t\\rightarrow t{+}1\\)",994,203,46,16,T(9,PU,"align=left;"))
V("AdamW state<br>carried, not reset",896,240,110,28,T(9,PU,"fontStyle=1;"))
L(1050,150,1078,150,FLEX)
# ---------- ④ ensemble & energy ----------
V("<b>④ Ensemble Prediction &amp; Energy Score</b>",1082,10,300,24,T(14))
V("",1082,38,300,240,PANEL("#C0561B"))
hs=[(24,10,14),(18,15,10),(26,8,12)]
for k,(a,b,c) in enumerate(hs):
    x0=1094+k*40; col=(B1,B2,B3)[k]
    for j,h in enumerate((a,b,c)): V("",x0+j*10,96-h,8,h,f"fillColor={col};strokeColor=none;")
    L(x0-2,96,x0+30,96,NA()); V(f"\\(k={k+1}\\)",x0-2,98,34,14,T(8))
V("\\(\\tfrac{1}{K}\\sum\\)",1212,68,40,22,T(11)); L(1212,88,1252,88,AR("#333333",1.2))
for j,h in enumerate((22,11,12)): V("",1258+j*10,96-h,8,h,"fillColor=#2F5597;strokeColor=none;")
L(1256,96,1288,96,NA()); V("\\(\\hat y\\)",1292,74,30,22,T(14))
V("variance reduction across K paths",1090,112,284,14,T(9,B1,"fontStyle=1;"))
V("\\(\\hat y=\\arg\\max_c\\tfrac{1}{K}\\sum_{k}\\mathrm{softmax}(\\mathbf{z}^{k})_c\\)",1088,128,288,26,T(11))
import base64 as _b64
_svg=_b64.b64encode(open("energy_schematic.svg","rb").read()).decode()
V("",1092,180,284,92,"shape=image;imageAspect=0;aspect=fixed;verticalLabelPosition=bottom;image=data:image/svg+xml,"+_svg+";")
V("\\(s(x)=\\log\\sum_c e^{\\,z^{\\mathrm{det}}_c(x)}\\)",1088,158,288,24,T(11))
# ================= time t+1 =================
L(8,300,724,300,NA("#555555",1,"dashed=1;dashPattern=1 3;"))
V("At time<br>step \\(t{+}1\\)",8,312,76,40,"rounded=1;fillColor=none;strokeColor=#333333;dashed=1;dashPattern=1 3;fontSize=12;")
V("",112,318,598,128,PANEL("#243447"))
def moved(x,y,col,lab,fc="#000000"):
    V("",x-10,y-8,40,40,f"ellipse;fillColor={col};strokeColor=#333333;dashed=1;opacity=30;")
    V(lab,x,y,40,40,circ(col,fc))
moved(140,346,B1,"\\(\\mathbf{p}^{1}_{t+1}\\)","#FFFFFF"); moved(204,340,B2,"\\(\\mathbf{p}^{2}_{t+1}\\)")
moved(268,350,B3,"\\(\\mathbf{p}^{3}_{t+1}\\)"); moved(336,342,OR,"\\(\\mathbf{p}^{\\mathrm{det}}_{t+1}\\)")
V("prompts moved · state \\(\\omega_{t+1}\\) carried, not reset",124,398,280,18,T(10,PU,"fontStyle=1;"))
for j,c in enumerate(cols[3:]+[GN,RD,GN]): sq(452+j*15,360,c,70)
for j in range(3): V("",452+(11+j)*15,358,13,17,"rounded=0;fillColor=none;strokeColor=#7A4FB5;strokeWidth=1.5;")
V("FIFO \\(\\xi_{t+1}\\): oldest scores dropped, new batch appended",436,382,264,30,T(10,PU))
# loop + time arrows
L(800,278,710,382,AR("#C46FC0",2.2),pts=[(800,382)],lab="\\(\\mathbf{p}_{t+1},\\ \\omega_{t+1},\\ \\xi_{t+1}\\)")
L(112,420,52,420,NA("#000000",2)); L(52,420,52,192,AR("#000000",2)); V("next<br>\\(\\mathcal{B}_{t+1}\\)",4,236,46,34,T(10))
# source statistics
SS=V("\\(\\boldsymbol\\mu_S,\\boldsymbol\\sigma_S\\)<br><font style='font-size:10px'>computed offline with 300<br>unlabeled source images</font>",880,318,190,62,"rounded=1;arcSize=30;fillColor=#E7E6E6;strokeColor=none;fontSize=13;")
L(930,318,930,278,AR(B1,1.6)); V("target, shared",934,288,90,14,T(9,B1,"align=left;"))
# legend
V("<font color='#3A78C2'>●</font> classification prompt (×K) &nbsp; <font color='#F08C3A'>●</font> detection prompt &nbsp; "
  "<font color='#2E9B57'>●</font> ID candidate &nbsp; <font color='#E0201B'>●</font> OOD candidate &nbsp; "
  "◆ K-Means centroid &nbsp; <font color='#7A4FB5'>—</font> persistent state &nbsp; ◌ previous prompt &nbsp; ❄ frozen &nbsp; 🔥 trainable",
  740,404,640,40,T(10,"#333333","align=left;"))
xml=('<mxfile host="app.diagrams.net"><diagram id="vrddc" name="VRDD compact"><mxGraphModel dx="1400" dy="700" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1390" pageHeight="460" math="1" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'+"".join(C)+"</root></mxGraphModel></diagram></mxfile>")
open("VRDD_compact.drawio","w",encoding="utf-8").write(xml);print("cells",len(C))
