"""Generate VRDD_SE_framework.drawio (explanatory style of Li et al. 2025 Fig. 2, content = our VRDD).
One frozen ViT-B/16 (12 blocks) shared by all paths; only prompts differ: p^(1..3) classification, p^det detection.
Internal heads h_l (l in S) trained on source in Phase 2 read the per-layer CLS of each prompted forward."""
from xml.sax.saxutils import escape
cells=[]; n=[0]
BLUE="fillColor=#A9C4EB;strokeColor=#6C8EBF;"; OR="fillColor=#FF9933;strokeColor=#CC6600;fontColor=#FFFFFF;"
GR="fillColor=#E6E6E6;strokeColor=#999999;"; ORL="fillColor=#FFE6CC;strokeColor=#D79B00;"
F="fontFamily=Times New Roman;fontStyle=1;html=1;whiteSpace=wrap;"
def v(val,x,y,w,h,style):
    n[0]+=1; i=f"c{n[0]}"
    cells.append(f'<mxCell id="{i}" value="{escape(val,{chr(34):"&quot;"})}" style="{style}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'); return i
def e(s,t,style="endArrow=classic;html=1;strokeWidth=1.5;",val="",pts=None):
    n[0]+=1; i=f"c{n[0]}"
    arr="<Array as=\"points\">"+"".join(f'<mxPoint x="{a}" y="{b}"/>' for a,b in pts)+"</Array>" if pts else ""
    cells.append(f'<mxCell id="{i}" value="{escape(val)}" style="{style}" edge="1" parent="1" source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>'); return i
def ln(x1,y1,x2,y2,style="endArrow=classic;html=1;strokeWidth=1.5;"):
    n[0]+=1
    cells.append(f'<mxCell id="c{n[0]}" value="" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/></mxGeometry></mxCell>')
T=lambda s,size=14,extra="": "text;"+F+f"fontSize={size};"+extra
def vit(x0,y,col,headcol,heads_col=None,heads_y=None,gap=46,h=120):
    """patch emb + blocks 1, l1, l2, l3, 12 with ellipses; returns dict of ids."""
    labels=["patch emb.","block 1","⋯","block $$l_1$$","⋯","block $$l_2$$","⋯","block $$l_3$$","⋯","block 12"]
    ids=[]; x=x0
    for lab in labels:
        if lab=="⋯":
            ids.append(v("⋯",x,y+h/2-15,24,30,T(18))); x+=30; continue
        ids.append(v(lab,x,y,34,h,f"rounded=1;arcSize=20;{col}{F}fontSize=13;horizontal=0;")); x+=gap
    for a,b in zip(ids,ids[1:]): e(a,b)
    hd=v("head",x,y,34,h,f"rounded=1;arcSize=20;{headcol}{F}fontSize=13;horizontal=0;"); e(ids[-1],hd)
    hs={}
    if heads_col:
        for name,idx in (("l_1",3),("l_2",5),("l_3",7)):
            bx=40+0  # unused
            hs[name]=v(f"$$h_{{{name}}}$$",0,0,1,1,"")
            cells.pop(); n[0]-=1
    return ids,hd,x
# ---------------- legend ----------------
for i,(sty,lab) in enumerate(((BLUE,"Frozen"),(OR,"Trainable"))):
    v("",30,20+30*i,40,18,"rounded=1;"+sty); v(lab,78,16+30*i,120,26,T(15,"align=left;"))
v("",620,20,40,18,"rounded=1;dashed=1;"+GR); v("Self-Ensemble",668,16,140,26,T(15,"align=left;"))
ln(620,59,660,59); v("Forward",668,46,100,26,T(15,"align=left;"))
v("",620,80,40,18,"rounded=1;dashed=1;fillColor=#DEEBF7;strokeColor=#6C8EBF;"); v("Final output",668,76,140,26,T(15,"align=left;"))
v("",860,20,40,18,"rounded=1;dashed=1;"+ORL); v("Detection path",908,16,140,26,T(15,"align=left;"))
# ---------------- Phase 1 ----------------
v("Phase 1",20,175,90,30,T(20))
v("source pre-trained ViT-B/16 (given checkpoint)",110,118,420,22,T(12,"fontStyle=3;align=left;"))
ids1,hd1,xe=vit(110,145,OR,OR)
v("$$Y_{label}$$",xe+40,190,60,30,T(14)); ln(xe+34,205,xe+40,205)
# ---------------- Phase 2 ----------------
v("Phase 2",20,450,90,30,T(20))
v("internal heads trained on source (ImageNet-train); backbone frozen",110,330,470,22,T(12,"fontStyle=3;align=left;"))
ids2,hd2,xe2=vit(110,420,BLUE,BLUE)
hx={}
for name,idx in (("l_1",3),("l_2",5),("l_3",7)):
    # place head above its block
    geo=cells  # noop
for name,bx in (("l_1",110+46+30+46-6),("l_2",110+46+30+46+30+46-6),("l_3",110+46+30+46+30+46+30+46-6)):
    hx[name]=v(f"$$h_{{{name}}}$$",bx,370,46,26,f"rounded=1;{OR}{F}fontSize=13;")
for name,idx in (("l_1",3),("l_2",5),("l_3",7)):
    e(ids2[idx],hx[name])
v("$$o_{l}\\rightarrow Y_{label},\\ l\\in S=\\{l_1,l_2,l_3\\}$$",360,355,240,26,T(13))
v("S selected by greedy source-validation accuracy (no target data)",110,555,470,22,T(12,"fontStyle=3;align=left;"))
ln(605,10,605,1150,"endArrow=none;dashed=1;html=1;strokeWidth=1.5;strokeColor=#666666;")
# ---------------- Test time ----------------
v("Test time (continual, label-free)",630,118,420,26,T(18,"fontStyle=3;align=left;"))
xs=v("Test batch $$B_t$$&lt;br&gt;&lt;font style=&quot;font-size:11px&quot;&gt;known + unknown, 15 corruptions&lt;/font&gt;",625,300,120,80,"rounded=1;"+F+"fontSize=13;fillColor=#FFFFFF;strokeColor=#EA6B9C;strokeWidth=2;")
# prompts (only trainable parts)
pp=[]
for i,(lab,sty) in enumerate((("$$p^{(1)}$$",OR),("$$p^{(2)}$$",OR),("$$p^{(3)}$$",OR),("$$p^{det}$$","fillColor=#D79B00;strokeColor=#996600;fontColor=#FFFFFF;"))):
    pp.append(v(lab,775,190+i*58,60,40,f"rounded=1;{sty}{F}fontSize=14;"))
v("prompts&lt;br&gt;(only trainable part)",760,425,95,40,T(11,"fontStyle=3;"))
for p in pp: e(xs,p,"endArrow=classic;html=1;strokeWidth=1.2;strokeColor=#808080;")
# shared ViT (gray, frozen)
idsT,hdT,xeT=vit(880,200,GR,GR)
vitframe=v("",870,160,xeT-870+50,180,"rounded=1;dashed=1;fillColor=none;strokeColor=#999999;")
v("one shared frozen ViT-B/16 (12 blocks): 4 forwards per batch, one per prompt",880,165,520,22,T(12,"fontStyle=3;align=left;"))
for p in pp: e(p,idsT[0],"endArrow=classic;html=1;strokeWidth=1.2;")
hT={}
for name,idx in (("l_1",3),("l_2",5),("l_3",7)):
    gx=880+{3:46+30+46-6,5:46+30+46+30+46-6,7:46+30+46+30+46+30+46-6}[idx]
    hT[name]=v(f"$$h_{{{name}}}$$",gx,345,46,26,f"rounded=1;{GR}{F}fontSize=13;"); e(idsT[idx],hT[name])
# per-prompt self-ensemble boxes (k=1..3)
se=[]
for k in range(3):
    se.append(v(f"$$o_{{{k+1},l_1}}+o_{{{k+1},l_2}}+$$&lt;br&gt;$$o_{{{k+1},l_3}}+o_{{{k+1},12}}$$",880+k*200,470,180,70,"rounded=1;dashed=1;"+GR+F+"fontSize=13;"))
    v(f"prompt $$p^{{({k+1})}}$$",880+k*200,542,180,20,T(11,"fontStyle=3;"))
for name in hT:
    for s_ in se: e(hT[name],s_,"endArrow=classic;html=1;strokeWidth=0.8;strokeColor=#999999;")
for s_ in se: e(hdT,s_,"endArrow=classic;html=1;strokeWidth=0.8;strokeColor=#999999;")
v("for each classification prompt k: $$o_{k,l}=h_l\\big(\\mathrm{CLS}_l(x;p^{(k)})\\big)$$, $$o_{k,12}$$ = head",880,580,560,24,T(12,"fontStyle=3;align=left;"))
fy=v("$$\\hat{y}=\\arg\\max_c\\ \\frac{1}{3\\,|S\\cup\\{12\\}|}\\sum_{k=1}^{3}\\sum_{l\\in S\\cup\\{12\\}}\\mathrm{softmax}(o_{k,l})_c$$",1000,640,360,80,"rounded=1;dashed=1;fillColor=#DEEBF7;strokeColor=#6C8EBF;"+F+"fontSize=14;")
for s_ in se: e(s_,fy,"endArrow=classic;html=1;strokeWidth=2.5;strokeColor=#808080;")
# detection output
en=v("detection prompt $$p^{det}$$:&lt;br&gt;$$s(x)=\\log\\sum_c \\exp\\big(z_c(x;p^{det})\\big)$$",1500,250,230,80,"rounded=1;dashed=1;"+ORL+F+"fontSize=13;")
e(hdT,en,"endArrow=classic;html=1;strokeWidth=2.5;strokeColor=#D79B00;")
fs=v("unknown score $$s(x)$$",1520,640,200,60,"rounded=1;dashed=1;fillColor=#DEEBF7;strokeColor=#6C8EBF;"+F+"fontSize=14;")
e(en,fs,"endArrow=classic;html=1;strokeWidth=2.5;strokeColor=#808080;")
# adaptation (prompt updates) panel
upd=v("&lt;b&gt;Prompt update after each batch (label-free)&lt;/b&gt;&lt;br&gt;"
      "• routing (DOCO): $$d(x)=1-\\max_c\\cos(z,w_c)$$ → FIFO + KMeans → $$\\widehat{\\mathcal{A}}^{ID,(k)}_t,\\ \\widehat{\\mathcal{R}}^{OOD,(k)}_t$$&lt;br&gt;"
      "• $$p^{(k)}$$ (k=1,2,3; different init seeds): $$\\mathcal{L}_{\\mathrm{DOCO}}$$ on $$\\widehat{\\mathcal{A}}^{ID,(k)}_t$$ only&lt;br&gt;"
      "• $$p^{det}$$: $$\\mathcal{L}_{\\mathrm{DOCO}}$$ on all samples $$\\widehat{\\mathcal{A}}_t\\cup\\widehat{\\mathcal{R}}_t$$ (admit all)&lt;br&gt;"
      "• persistent AdamW state across batches; paths never exchange information",
      630,760,760,150,"rounded=1;align=left;spacingLeft=10;"+F+"fontStyle=0;fontSize=13;fillColor=#FFFFFF;strokeColor=#CC6600;dashed=1;")
e(upd,pp[0],"endArrow=classic;html=1;strokeWidth=1.5;strokeColor=#CC6600;dashed=1;curved=1;",pts=[(700,700),(720,250)])
acc=v("ACC",1120,760+0,1,1,""); cells.pop(); n[0]-=1
acc=v("ACC",1420,760,110,40,"rounded=1;"+F+"fontSize=16;strokeColor=#6C8EBF;"); e(fy,acc)
au=v("AUROC",1600,760,110,40,"rounded=1;"+F+"fontSize=16;strokeColor=#D79B00;"); e(fs,au)
hs=v("$$H=\\frac{2\\,\\mathrm{ACC}\\cdot\\mathrm{AUROC}}{\\mathrm{ACC}+\\mathrm{AUROC}}$$",1450,850,240,70,"rounded=1;"+F+"fontSize=14;strokeColor=#EA6B9C;strokeWidth=2;")
e(acc,hs); e(au,hs)
v("Our method: VRDD (decoupled detection + variance-reduced classification with self-ensemble)",500,1060,900,40,T(22))
xml=('<mxfile host="app.diagrams.net"><diagram id="vrddse" name="VRDD + SE"><mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1780" pageHeight="1120" math="1" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'+"".join(cells)+"</root></mxGraphModel></diagram></mxfile>")
open("VRDD_SE_framework.drawio","w",encoding="utf-8").write(xml); print("cells",len(cells))
