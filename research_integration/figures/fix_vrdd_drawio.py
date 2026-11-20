r"""Apply audit fixes to the user-edited VRDD.drawio (backup: VRDD.before_audit_fix.drawio). Layout preserved."""
import xml.etree.ElementTree as ET, base64, re
SRC="VRDD.before_audit_fix.drawio"; DST="VRDD.drawio"; P="rM6ifefFzRyci5fNWBY2-"
t=ET.parse(SRC); m=t.getroot().find("diagram/mxGraphModel"); root=m.find("root")
cells={c.get("id"):c for c in root.iter("mxCell")}
C=lambda k: cells[P+str(k)]
def setv(k,v): C(k).set("value",v)
def geo(k): return C(k).find("mxGeometry")
def restyle(k,old,new):
    s=C(k).get("style"); assert old in s,(k,old); C(k).set("style",s.replace(old,new))
# 0) white page background (avoid black export)
m.set("background","#FFFFFF")
# 1) indices: prompts, features, path outputs
setv(101,"\\(\\mathbf{p}^{(1)}\\)"); setv(103,"\\(\\mathbf{p}^{(2)}\\)"); setv(104,"\\(\\mathbf{p}^{(3)}\\)")
for k,j in ((45,1),(52,2),(55,3)): setv(k,f'<span style="font-size: 16px;">\\(\\phi^{{({j})}}\\)</span>')
setv(46,'<span style="font-size: 16px;">\\(\\phi^{\\mathrm{det}}\\)</span>')
for k,j in ((48,1),(53,2),(56,3)): setv(k,f"\\(\\mathbf{{z}}^{{({j})}}\\)")
setv(49,"\\(\\mathbf{z}^{\\mathrm{det}}\\)")
setv(137," \\(\\phi^{(j)},\\ \\mathbf{z}^{(j)}\\) ")
# 2) detection path colour: green -> orange (green/red reserved for ID/OOD, known/unknown)
ORF="#FDCB9E"
restyle(46,"light-dark(#CCFFCC,#D45785)",ORF)
for k in (49,105,17,18):
    s=C(k).get("style"); C(k).set("style",re.sub(r"fillColor=#CC[0-9A-F]{4}",f"fillColor={ORF}",s))
# 3) lambda clash: reg weight is beta (Bab 3), lambda stays weight decay
setv(154,C(154).get("value").replace("\\lambda\\mathcal{L}_{\\mathrm{reg}}","\\beta\\,\\mathcal{L}_{\\mathrm{reg}}"))
# 4) remove misplaced (+) that tied detection path to the ensemble
for k in (203,204,205,156): root.remove(C(k))
# 5) gradient arrows only on prompt-token rows (drop those on patch rows)
for k in (142,143,144,146,147,148,149,150): root.remove(C(k))
# 6) routing is per path
setv(159,"<b>Distance-based Routing</b> <font style='font-size:9px'>(one router per path)</font>")
# 7) overlaps
g=geo(162); g.set("x","236"); g.set("y","100")            # d(x) axis label off 'OOD candidates'
g=geo(178); g.set("x","130")                               # K-Means label off the dashed line
# 8) make room under the loss box: shift t+1 row and source-stats box down by 30
SH=30
for c in list(root.iter("mxCell")):
    if c.get("parent")!="1": continue
    g=c.find("mxGeometry")
    if g is None: continue
    if c.get("vertex") and g.get("y") and float(g.get("y"))>=660: g.set("y",str(float(g.get("y"))+SH))
    if c.get("edge"):
        for p in g.iter("mxPoint"):
            if p.get("y") and float(p.get("y"))>=660: p.set("y",str(float(p.get("y"))+SH))
for k in (1,6): g=geo(k); g.set("height",str(float(g.get("height"))+SH))
geo(97).set("y","640")                                     # 'reset each batch' below the contours
# 9) source stats -> loss box (only consumer of mu_S, sigma_S)
e=C(43); e.set("source",P+"42"); e.set("target",P+"1")
e.set("style",e.get("style")+"edgeStyle=orthogonalEdgeStyle;exitX=0;exitY=0.5;exitDx=0;exitDy=0;entryX=0.952;entryY=1;entryDx=0;entryDy=0;")
g=e.find("mxGeometry")
for p in list(g): g.remove(p)
arr=ET.SubElement(g,"Array",{"as":"points"}); ET.SubElement(arr,"mxPoint",{"x":"1340","y":"753"})
g=geo(44); g.set("x","1345"); g.set("y","692")
# 10) new cells
n=[0]
def add(val,x,y,w,h,style,parent="1"):
    n[0]+=1; c=ET.SubElement(root,"mxCell",{"id":f"fix{n[0]}","value":val,"style":style,"vertex":"1","parent":parent})
    ET.SubElement(c,"mxGeometry",{"x":str(x),"y":str(y),"width":str(w),"height":str(h),"as":"geometry"}); return c
def edge(s,tg,style,pts=None,val=""):
    n[0]+=1; c=ET.SubElement(root,"mxCell",{"id":f"fix{n[0]}","value":val,"style":style,"edge":"1","parent":"1","source":s,"target":tg})
    g=ET.SubElement(c,"mxGeometry",{"relative":"1","as":"geometry"})
    if pts:
        a=ET.SubElement(g,"Array",{"as":"points"})
        for x,y in pts: ET.SubElement(a,"mxPoint",{"x":str(x),"y":str(y)})
TXT="text;html=1;whiteSpace=wrap;fontFamily=Times New Roman;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;"
# decoupled adaptation sets (core contribution) inside the loss box
add("Adaptation set: &nbsp;<font color='#2E9B57'><b>\\(\\mathcal{A}^{(k)}_t=\\hat{\\mathcal{A}}_t\\)</b> (ID only)</font> &nbsp;·&nbsp; "
    "<font color='#E0201B'><b>\\(\\mathcal{A}^{\\mathrm{det}}_t=\\hat{\\mathcal{A}}_t\\cup\\hat{\\mathcal{R}}_t\\)</b> (admit all)</font>",
    1066,646,290,24,TXT+"fontSize=10;")
# ensemble formula
add("\\(\\hat y=\\arg\\max_c\\)<br>\\(\\tfrac{1}{K}\\sum_{k}\\mathrm{softmax}(\\mathbf{z}^{(k)})_c\\)",1466,424,124,42,TXT+"fontSize=10;")
# detection output: z_det -> energy score
add("\\(s(x)=\\log\\sum_c e^{\\,z^{\\mathrm{det}}_c(x)}\\)",1398,482,196,24,TXT+"fontSize=11;fontColor=#C0561B;")
edge(P+"49",P+"153","edgeStyle=orthogonalEdgeStyle;html=1;endArrow=block;endFill=1;strokeColor=#E8803A;strokeWidth=2;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;",pts=[(1370,608)])
# serif schematic energy image
svg=base64.b64encode(open("energy_schematic_serif.svg","rb").read()).decode()
s=C(153).get("style"); C(153).set("style",re.sub(r"image=data:image/svg\+xml,[A-Za-z0-9+/=]+","image=data:image/svg+xml,"+svg,s))
t.write(DST,encoding="utf-8",xml_declaration=False)
ids=[c.get("id") for c in root.iter("mxCell")]; print("cells",len(ids),"unique",len(ids)==len(set(ids)))
bad=[c.get("id") for c in root.iter("mxCell") if c.get("edge") and any(c.get(a) and c.get(a) not in set(ids) for a in ("source","target"))]; print("dangling",bad)
