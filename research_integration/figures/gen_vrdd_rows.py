"""VRDD_rows_framework.drawio: Li et al. 2025 Fig.2 row style, content = VRDD. Rows = paths sharing ONE frozen ViT;
only the input prompt (orange) differs; each row has its own routing and update."""
from xml.sax.saxutils import escape
cells=[]; n=[0]
BLUE="fillColor=#A9C4EB;strokeColor=#6C8EBF;"; OR="fillColor=#FF9933;strokeColor=#CC6600;fontColor=#FFFFFF;"
GR="fillColor=#E6E6E6;strokeColor=#999999;"; DET="fillColor=#D79B00;strokeColor=#996600;fontColor=#FFFFFF;"
F="fontFamily=Times New Roman;fontStyle=1;html=1;whiteSpace=wrap;"
T=lambda s=14,x="": "text;"+F+f"fontSize={s};"+x
def v(val,x,y,w,h,st):
    n[0]+=1; i=f"c{n[0]}"; cells.append(f'<mxCell id="{i}" value="{escape(val,{chr(34):"&quot;"})}" style="{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'); return i
def e(s,t,st="endArrow=classic;html=1;strokeWidth=1.5;",pts=None):
    n[0]+=1; i=f"c{n[0]}"; arr="<Array as=\"points\">"+"".join(f'<mxPoint x="{a}" y="{b}"/>' for a,b in pts)+"</Array>" if pts else ""
    cells.append(f'<mxCell id="{i}" value="" style="{st}" edge="1" parent="1" source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>'); return i
def ln(x1,y1,x2,y2,st="endArrow=classic;html=1;strokeWidth=1.5;"):
    n[0]+=1; cells.append(f'<mxCell id="c{n[0]}" value="" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/></mxGeometry></mxCell>')
LAB=["patch emb.","block 1","⋯","block $$l_1$$","⋯","block $$l_2$$","⋯","block $$l_3$$","⋯","block 12"]
def row(x0,y,col,headcol,first=None,h=100):
    ids=[]; x=x0
    if first: ids.append(first)
    for lab in LAB:
        if lab=="⋯": ids.append(v("⋯",x,y+h/2-15,22,30,T(18))); x+=28; continue
        ids.append(v(lab,x,y,32,h,f"rounded=1;arcSize=20;{col}{F}fontSize=12;horizontal=0;")); x+=44
    for a,b in zip(ids,ids[1:]): e(a,b)
    hd=v("head",x,y,32,h,f"rounded=1;arcSize=20;{headcol}{F}fontSize=12;horizontal=0;"); e(ids[-1],hd)
    pos={"l_1":x0+116,"l_2":x0+188,"l_3":x0+260}
    blocks={"l_1":ids[-7+(-0) ] if False else None}
    named={k:ids[(1 if first else 0)+i] for k,i in (("l_1",3),("l_2",5),("l_3",7))}
    return ids,hd,x,pos,named
# legend
for i,(st,lab) in enumerate(((BLUE,"Frozen"),(OR,"Trainable (prompt)"))):
    v("",20,15+28*i,36,16,"rounded=1;"+st); v(lab,62,10+28*i,150,26,T(14,"align=left;"))
v("",640,15,36,16,"rounded=1;dashed=1;"+GR); v("Self-Ensemble",682,10,130,26,T(14,"align=left;"))
ln(640,51,676,51); v("Forward",682,38,100,26,T(14,"align=left;"))
v("",820,15,36,16,"rounded=1;dashed=1;fillColor=#DEEBF7;strokeColor=#6C8EBF;"); v("Final output",862,10,120,26,T(14,"align=left;"))
v("",820,43,36,16,"rounded=1;dashed=1;fillColor=#FCE4EC;strokeColor=#EA6B9C;"); v("Routing / update (per row)",862,38,220,26,T(14,"align=left;"))
# Phase 1 / Phase 2
v("Phase1",15,150,80,30,T(19)); v("source pre-trained ViT-B/16 (given)",95,95,330,20,T(12,"fontStyle=3;align=left;"))
i1,h1,x1,_,_=row(95,115,OR,OR); v("$$Y_{label}$$",x1+38,150,56,28,T(14)); ln(x1+32,165,x1+38,165)
v("Phase2",15,390,80,30,T(19)); v("internal heads trained on source, backbone frozen",95,300,380,20,T(12,"fontStyle=3;align=left;"))
i2,h2,x2,pos2,nm2=row(95,355,BLUE,BLUE)
for k in ("l_1","l_2","l_3"):
    hb=v(f"$$h_{{{k}}}$$",pos2[k]-8,322,48,24,f"rounded=1;{OR}{F}fontSize=12;"); e(nm2[k],hb)
    v(f"$$o_{{{k}}}$$",pos2[k]-8,300,48,20,T(12))
v("$$\\rightarrow Y_{label}$$",400,322,90,24,T(13))
v("S = {l_1, l_2, l_3} chosen by greedy source-validation accuracy",95,465,420,20,T(11,"fontStyle=3;align=left;"))
v("prompt = 8 learnable tokens x 768, inserted after [CLS]:&lt;br&gt;[CLS] [p_1 ... p_8] [patch_1 ... patch_196]  (205 tokens)",30,520,520,44,"rounded=1;"+F+"fontStyle=0;fontSize=12;fillColor=#FFF5EB;strokeColor=#CC6600;")
ln(570,5,570,1210,"endArrow=none;dashed=1;html=1;strokeWidth=1.5;strokeColor=#666666;")
# test samples
xs=v("Test batch $$B_t$$&lt;br&gt;&lt;font style=&quot;font-size:11px&quot;&gt;64 images: known + unknown&lt;/font&gt;",585,560,115,70,"rounded=1;"+F+"fontSize=13;fillColor=#FFFFFF;strokeColor=#EA6B9C;strokeWidth=2;")
outer=v("",715,90,1060,1095,"rounded=1;arcSize=2;dashed=1;fillColor=none;strokeColor=#333333;strokeWidth=1.5;")
v("one shared frozen ViT-B/16; 4 prompted forwards per batch",730,95,520,22,T(13,"fontStyle=3;align=left;"))
specs=[("Classification path 1","$$p^{(1)}$$",OR,1),("Classification path 2","$$p^{(2)}$$",OR,2),("Classification path 3","$$p^{(3)}$$",OR,3),("Detection path","$$p^{det}$$",DET,0)]
ses=[]; ybase=125; rowh=255
for r,(name,plab,pst,k) in enumerate(specs):
    y=ybase+r*rowh
    v(name,730,y,260,24,T(16,"fontStyle=3;align=left;"))
    pr=v(plab+"&lt;br&gt;&lt;font style=&quot;font-size:10px&quot;&gt;8x768&lt;/font&gt;",880,y+80,52,50,f"rounded=1;{pst}{F}fontSize=13;")
    ids,hd,xe,pos,nm=row(945,y+55,GR,GR,first=None)
    e(pr,ids[0])
    e(xs,pr,"endArrow=classic;html=1;strokeWidth=1.2;strokeColor=#808080;curved=1;")
    # routing/update box
    if k:
        txt=("routing: $$d(x)=100(1-\\max_c\\cos(z,w_c))$$&lt;br&gt;FIFO 512 + KMeans(k=2) &#8594; $$\\widehat{\\mathcal{A}}^{ID,(%d)}_t$$&lt;br&gt;update $$p^{(%d)}$$ on $$\\widehat{\\mathcal{A}}^{ID,(%d)}_t$$ only"%(k,k,k))
    else:
        txt=("routing runs (FIFO kept), mask &#8594; ALL&lt;br&gt;update $$p^{det}$$ on all 64 images&lt;br&gt;(known + unknown)")
    rb=v(txt,730,y+150,140,95,"rounded=1;align=left;spacingLeft=4;"+F+"fontStyle=0;fontSize=10;fillColor=#FCE4EC;strokeColor=#EA6B9C;dashed=1;")
    e(rb,pr,"endArrow=classic;html=1;strokeWidth=1.2;strokeColor=#EA6B9C;dashed=1;")
    if k:
        for kk in ("l_1","l_2","l_3"):
            hb=v(f"$$h_{{{kk}}}$$",pos[kk]-8,y+25,48,22,f"rounded=1;{GR}{F}fontSize=12;"); e(nm[kk],hb)
        sb=v(f"$$o_{{{k},l_1}}+$$&lt;br&gt;$$o_{{{k},l_2}}+$$&lt;br&gt;$$o_{{{k},l_3}}+$$&lt;br&gt;$$o_{{{k},12}}$$",1600,y+20,90,120,"rounded=1;dashed=1;"+GR+F+"fontSize=12;")
        e(hd,sb)
        ln(1530,y+36,1600,y+36,"endArrow=classic;html=1;strokeWidth=1;strokeColor=#808080;")
        ses.append(sb)
        v("loss: $$\\|\\mu_A-\\mu_s\\|+\\|\\sigma_A-\\sigma_s\\|+\\beta\\|S_A-S^{raw}_A\\|_F$$, 1 AdamW step (persistent state)",945,y+165,620,22,T(11,"fontStyle=2;align=left;"))
    else:
        en=v("$$s(x)=\\log\\sum_c e^{z_c(x;p^{det})}$$&lt;br&gt;(energy)",1580,y+60,150,70,"rounded=1;dashed=1;fillColor=#FFE6CC;strokeColor=#D79B00;"+F+"fontSize=12;")
        e(hd,en)
        v("same loss on all samples: unknown features are pulled to source statistics, their norm shrinks, energy separates",945,y+165,620,22,T(11,"fontStyle=2;align=left;"))
fy=v("$$\\hat{y}=\\arg\\max_c \\frac{1}{3|S\\cup\\{12\\}|}\\sum_{k=1}^{3}\\sum_{l}\\mathrm{softmax}(o_{k,l})_c$$",1800,330,250,90,"rounded=1;dashed=1;fillColor=#DEEBF7;strokeColor=#6C8EBF;"+F+"fontSize=13;")
for sb in ses: e(sb,fy,"endArrow=classic;html=1;strokeWidth=2.5;strokeColor=#808080;")
fs=v("unknown score $$s(x)$$",1800,920,250,60,"rounded=1;dashed=1;fillColor=#DEEBF7;strokeColor=#6C8EBF;"+F+"fontSize=13;")
e(en,fs,"endArrow=classic;html=1;strokeWidth=2.5;strokeColor=#808080;")
acc=v("ACC",1870,470,110,36,"rounded=1;"+F+"fontSize=15;strokeColor=#6C8EBF;"); e(fy,acc)
au=v("AUROC",1870,1010,110,36,"rounded=1;"+F+"fontSize=15;strokeColor=#D79B00;"); e(fs,au)
hs=v("$$H=\\frac{2\\,\\mathrm{ACC}\\cdot\\mathrm{AUROC}}{\\mathrm{ACC}+\\mathrm{AUROC}}$$",1815,1100,220,66,"rounded=1;"+F+"fontSize=13;strokeColor=#EA6B9C;strokeWidth=2;")
e(acc,hs,"endArrow=classic;html=1;strokeWidth=1.5;edgeStyle=orthogonalEdgeStyle;"); e(au,hs)
ln(720,ybase+3*rowh-8,1770,ybase+3*rowh-8,"endArrow=none;dashed=1;html=1;strokeWidth=1.5;strokeColor=#666666;")
v("no information exchange between paths",1350,ybase+3*rowh-30,300,20,T(11,"fontStyle=2;fontColor=#666666;"))
xml=('<mxfile host="app.diagrams.net"><diagram id="vrddrows" name="VRDD rows"><mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="2080" pageHeight="1230" math="1" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'+"".join(cells)+"</root></mxGraphModel></diagram></mxfile>")
open("VRDD_rows_framework.drawio","w",encoding="utf-8").write(xml); print("cells",len(cells))
