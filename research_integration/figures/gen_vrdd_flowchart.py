r"""VRDD_flowchart.drawio - detailed implementation flowchart (thesis style), consistent with
imagenet/method/doco.py and research_integration/strong_method/run_sm5.py (PO_LR / PO_LR_ALL)."""
from xml.sax.saxutils import escape
C=[];n=[0]
def q(s): return escape(s,{'"':"&quot;"})
def V(val,x,y,w,h,st):
    n[0]+=1;i=f"v{n[0]}";C.append(f'<mxCell id="{i}" value="{q(val)}" style="html=1;whiteSpace=wrap;fontFamily=Helvetica;fontSize=11;{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>');return i
def E(s,t,lab="",ex=None,ey=None,nx=None,ny=None,pts=None,extra=""):
    n[0]+=1;i=f"e{n[0]}"
    st="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=6;strokeColor=#000000;strokeWidth=1.2;fontFamily=Helvetica;fontSize=11;labelBackgroundColor=#FFFFFF;"
    for k,vv in (("exitX",ex),("exitY",ey),("entryX",nx),("entryY",ny)):
        if vv is not None: st+=f"{k}={vv};"
    arr=("<Array as=\"points\">"+"".join(f'<mxPoint x="{a}" y="{b}"/>' for a,b in pts)+"</Array>") if pts else ""
    C.append(f'<mxCell id="{i}" value="{q(lab)}" style="{st}{extra}" edge="1" parent="1" source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>');return i
CX=470; W=400
TERM="rounded=1;arcSize=50;fillColor=#FFFFFF;strokeColor=#000000;fontStyle=1;fontSize=12;"
PROC="rounded=0;fillColor=#FFFFFF;strokeColor=#000000;"
IO="shape=parallelogram;perimeter=parallelogramPerimeter;fixedSize=1;size=18;fillColor=#FFFFFF;strokeColor=#000000;"
DEC="rhombus;fillColor=#FFFFFF;strokeColor=#000000;fontSize=10.5;"
CON="ellipse;fillColor=#FFFFFF;strokeColor=#000000;fontStyle=1;fontSize=12;"
def proc(t,y,h,st=PROC,w=W): return V(t,CX-w/2,y,w,h,st)
def dec(t,y,w=300,h=110): return V(t,CX-w/2,y,w,h,DEC)
def chain(*ids):
    for a,b in zip(ids,ids[1:]): E(a,b,ex=0.5,ey=1,nx=0.5,ny=0)
# ---------- phase bands ----------
BANDS=[(10,480,"Tahap 1 · Persiapan","#EAF1FB"),(480,2130,"Tahap 2 · Adaptasi per batch, per jalur j ∈ {1,…,K, det}","#FDF3E7"),
       (2130,2370,"Tahap 3 · Prediksi &amp; skor","#EAF6EE"),(2370,2890,"Tahap 4 · Evaluasi aliran","#F4EEFA"),(2890,3330,"Tahap 5 · Analisis","#F2F2F2")]
for y0,y1,lab,col in BANDS:
    V("",10,y0,910,y1-y0-6,f"rounded=1;arcSize=1;fillColor={col};strokeColor=none;")
    V(f"<b>{lab}</b>",12,y0,26,y1-y0-6,"text;horizontal=0;align=center;verticalAlign=middle;fontSize=12;fontColor=#333333;")
# ---------- Tahap 1 ----------
S=V("Mulai",CX-65,22,130,36,TERM)
I1=V("<b>Input:</b> ViT-B/16 sumber (beku) + <i>head</i> \\(\\mathbf{W},\\mathbf{b}\\); aliran uji (ImageNet-C sev. 5 / LAION-C sev. 3, 15 domain, ID:OOD = 50%); "
     "hiperparameter \\(K=3,\\ \\eta=0.1,\\ \\gamma=6.5,\\ \\beta=0.5\\), batch 64, FIFO 512, bootstrap 50 langkah, <i>seed</i> \\(s\\)",CX-230,78,460,78,IO)
P1=proc("<b>Hitung statistik sumber</b> (sekali, <i>offline</i>): <i>forward</i> citra ImageNet-train tanpa <i>prompt</i>; ambil sampel dengan entropi "
        "\\(<\\ln(1000)/2-1\\)<br>hingga 300 fitur CLS \\(\\rightarrow\\ \\boldsymbol{\\mu}_S,\\ \\boldsymbol{\\sigma}_S\\in\\mathbb{R}^{768}\\)",182,72)
P2=proc("<b>Inisialisasi K+1 jalur:</b> <i>prompt</i> \\(\\mathbf{p}^{(k)}_0\\in\\mathbb{R}^{8\\times768}\\) (seed berbeda, \\(k=1..K\\)) dan \\(\\mathbf{p}^{\\mathrm{det}}_0\\);<br>"
        "state optimizer \\(\\omega^{(j)}\\leftarrow\\varnothing\\), FIFO \\(\\xi^{(j)}\\leftarrow\\varnothing\\), status bootstrap = belum",282,72)
P3=proc("Susun aliran: domain 1..15 berurutan, tanpa reset model; urutan batch tetap; \\(t\\leftarrow1\\)",380,44)
chain(S,I1,P1,P2,P3)
# ---------- Tahap 2 ----------
I2=V("Ambil batch \\(\\mathcal{B}_t\\) (64 citra); label disimpan terpisah, <b>hanya</b> untuk evaluasi",CX-210,490,420,50,IO)
J1=proc("\\(j\\leftarrow 1\\)",566,34,w=160)
D1=dec("<i>Prompt</i> jalur \\(j\\) sudah di-bootstrap?",622)
L1=V("Fitur <i>routing</i>: CLS dengan \\(\\mathbf{p}^{(j)}_t\\)<br>\\(\\phi(x;\\mathbf{p}^{(j)}_t)\\)",60,646,200,62,PROC)
R1=V("Fitur <i>routing</i>: CLS tanpa <i>prompt</i><br>\\(\\phi(x)\\) (batch pertama)",680,646,220,62,PROC)
E(D1,L1,"Ya",ex=0,ey=0.5,nx=1,ny=0.5); E(D1,R1,"Tidak",ex=1,ey=0.5,nx=0,ny=0.5)
P4=proc("Hitung skor jarak prototipe:<br>\\(d(x)=100\\,\\big(1-\\max_c\\cos(\\phi(x),\\mathbf{w}_c)\\big)\\)",760,52)
E(L1,P4,ex=0.5,ey=1,nx=0.25,ny=0); E(R1,P4,ex=0.5,ey=1,nx=0.75,ny=0)
P5=proc("Masukkan \\(d(x)\\) ke FIFO \\(\\xi^{(j)}_t\\) (maks. 512; skor tertua dibuang)",838,40)
P6=proc("K-Means (k=2) pada isi FIFO; label sampel \\(\\mathcal{B}_t\\);<br>klaster centroid rendah \\(\\rightarrow\\widehat{\\mathcal{A}}^{(j)}_t\\) (kandidat ID), lainnya \\(\\rightarrow\\widehat{\\mathcal{R}}^{(j)}_t\\)",904,56)
chain(P4,P5,P6)
D2=dec("\\(j=\\mathrm{det}\\)?",986,w=220,h=90)
L2=V("Jalur klasifikasi:<br>\\(\\mathcal{A}^{(j)}_t\\leftarrow\\widehat{\\mathcal{A}}^{(j)}_t\\) (ID saja)",60,1000,200,62,PROC)
R2=V("Jalur deteksi:<br>\\(\\mathcal{A}^{\\mathrm{det}}_t\\leftarrow\\mathcal{B}_t\\) (seluruh sampel)",680,1000,220,62,PROC)
E(P6,D2,ex=0.5,ey=1,nx=0.5,ny=0); E(D2,L2,"Tidak",ex=0,ey=0.5,nx=1,ny=0.5); E(D2,R2,"Ya",ex=1,ey=0.5,nx=0,ny=0.5)
D3=dec("\\(|\\mathcal{A}^{(j)}_t|>1\\)?",1110,w=220,h=90)
E(L2,D3,ex=0.5,ey=1,nx=0.25,ny=0.25,pts=[(160,1104),(415,1104)]); E(R2,D3,ex=0.5,ey=1,nx=0.75,ny=0.25,pts=[(790,1104),(525,1104)])
R3=V("Tanpa pembaruan: logit dengan \\(\\mathbf{p}^{(j)}_t\\);<br>\\(\\mathbf{p}^{(j)}_{t+1}=\\mathbf{p}^{(j)}_t\\)",680,1124,220,62,PROC)
E(D3,R3,"Tidak",ex=1,ey=0.5,nx=0,ny=0.5)
P7=proc("Hitung fitur tanpa <i>prompt</i> \\(Z_{\\mathcal{A},\\mathrm{raw}}\\) dan matriks kemiripan \\(\\mathrm{sim}(Z_{\\mathcal{A},\\mathrm{raw}})\\) (tanpa gradien)",1228,46)
E(D3,P7,"Ya",ex=0.5,ey=1,nx=0.5,ny=0)
D4=dec("Status bootstrap jalur \\(j\\) = sudah?",1300)
R4=V("<b>Bootstrap</b> (batch pertama): 50 langkah AdamW dengan \\(\\eta\\) pada \\(\\mathcal{A}^{(j)}_t\\), meminimalkan \\(\\mathcal{L}\\); state \\(\\omega^{(j)}\\) disimpan; status = sudah",680,1318,220,90,PROC)
E(P7,D4,ex=0.5,ey=1,nx=0.5,ny=0); E(D4,R4,"Tidak",ex=1,ey=0.5,nx=0,ny=0.5)
P8=proc("<i>Forward</i> \\(\\mathcal{A}^{(j)}_t\\) dengan \\(\\mathbf{p}^{(j)}_t\\): fitur CLS \\(Z_{\\mathcal{A},\\mathbf{p}}\\) dan logit \\(\\mathbf{z}\\)<br>(logit <b>sebelum</b> pembaruan dipakai sebagai keluaran sampel \\(\\mathcal{A}\\))",1440,56)
E(D4,P8,"Ya",ex=0.5,ey=1,nx=0.5,ny=0)
P9=proc("Hitung fungsi kerugian:<br>\\(\\mathcal{L}_{\\mathrm{stat}}=\\|\\hat{\\boldsymbol\\mu}_{\\mathcal{A}}-\\boldsymbol\\mu_S\\|_2+\\|\\hat{\\boldsymbol\\sigma}_{\\mathcal{A}}-\\boldsymbol\\sigma_S\\|_2\\)<br>"
        "\\(\\mathcal{L}_{\\mathrm{reg}}=\\|\\mathrm{sim}(Z_{\\mathcal{A},\\mathbf{p}})-\\mathrm{sim}(Z_{\\mathcal{A},\\mathrm{raw}})\\|_F\\)<br>\\(\\mathcal{L}=\\mathcal{L}_{\\mathrm{stat}}+\\beta\\,\\mathcal{L}_{\\mathrm{reg}}\\)",1520,92)
P10=proc("<b>AdamW persisten:</b> muat state \\(\\omega^{(j)}_t=(\\mathbf{m},\\mathbf{v},\\text{step})\\), laju \\(\\eta'=\\gamma\\eta\\);<br>"
         "\\(\\nabla_{\\mathbf{p}}\\mathcal{L}\\) \\(\\rightarrow\\) 1 langkah: \\(\\mathbf{p}^{(j)}_{t+1}=(1-\\eta'\\lambda)\\mathbf{p}^{(j)}_t-\\eta'\\,\\hat{\\mathbf{m}}_t/(\\sqrt{\\hat{\\mathbf{v}}_t}+\\epsilon)\\)<br>"
         "simpan \\(\\omega^{(j)}_{t+1}\\) (tidak di-reset antar-batch maupun antar-domain)",1636,86,st=PROC+"fillColor=#F3EDFA;")
chain(P8,P9,P10)
P11=proc("Inferensi \\(\\widehat{\\mathcal{R}}^{(j)}_t\\) dengan \\(\\mathbf{p}^{(j)}_{t+1}\\) (tanpa gradien)<br><font style='font-size:10px'>jalur det: tidak ada, seluruh logit berasal dari langkah <i>forward</i> di atas</font>",1746,52)
E(P10,P11,ex=0.5,ey=1,nx=0.5,ny=0)
E(R4,P11,ex=0.5,ey=1,nx=1,ny=0.5,pts=[(790,1772)])
E(R3,P11,ex=1,ey=0.5,nx=1,ny=0.25,pts=[(910,1155),(910,1759)])
P12=proc("Gabungkan logit per sampel \\(\\mathbf{z}^{(j)}(x)\\) sesuai urutan \\(\\mathcal{B}_t\\)",1822,40)
E(P11,P12,ex=0.5,ey=1,nx=0.5,ny=0)
D5=dec("\\(j=\\mathrm{det}\\)<br>(semua jalur selesai)?",1890,w=260,h=100)
L5=V("\\(j\\leftarrow j+1\\)",80,1918,140,40,PROC)
E(P12,D5,ex=0.5,ey=1,nx=0.5,ny=0); E(D5,L5,"Tidak",ex=0,ey=0.5,nx=1,ny=0.5)
E(L5,D1,ex=0,ey=0.5,nx=0.5,ny=0,pts=[(48,1938),(48,604),(470,604)])
V("<i>Catatan: jalur saling independen, sehingga dapat dijalankan paralel/terpisah lalu digabung dari logit.</i>",60,2030,840,22,"text;fontSize=10;fontColor=#555555;align=center;")
# ---------- Tahap 3 ----------
P13=proc("<b>Prediksi kelas (ensemble K jalur):</b><br>\\(\\hat{y}(x)=\\arg\\max_c\\ \\tfrac{1}{K}\\sum_{k=1}^{K}\\mathrm{softmax}\\big(\\mathbf{z}^{(k)}(x)\\big)_c\\)",2140,62,st=PROC+"fillColor=#EAF2FC;")
E(D5,P13,"Ya",ex=0.5,ey=1,nx=0.5,ny=0)
P14=proc("<b>Skor <i>unknown</i> (energi jalur deteksi):</b>  \\(s(x)=\\log\\sum_{c}\\exp\\big(z^{\\mathrm{det}}_c(x)\\big)\\)",2224,46,st=PROC+"fillColor=#FDEEDF;")
P15=proc("Simpan per sampel/batch: logit, \\(\\hat y\\), \\(s(x)\\), keputusan <i>routing</i>, \\(|\\mathcal{A}|\\), \\(\\mathcal{L}\\), norma langkah, waktu",2292,46)
chain(P13,P14,P15)
# ---------- Tahap 4 ----------
D6=dec("Batch terakhir<br>dalam domain?",2382,w=240,h=96)
R6=V("\\(t\\leftarrow t+1\\)",720,2410,110,40,PROC); CA1=V("A",850,2415,30,30,CON)
E(P15,D6,ex=0.5,ey=1,nx=0.5,ny=0); E(D6,R6,"Tidak",ex=1,ey=0.5,nx=0,ny=0.5); E(R6,CA1,ex=1,ey=0.5,nx=0,ny=0.5)
P16=proc("<b>Evaluasi domain</b> (label dipakai di sini saja):<br>ACC pada sampel <i>known</i>; AUROC dari \\(s(x)\\) (<i>known</i> vs <i>unknown</i>);<br>"
         "\\(H=2\\cdot\\mathrm{ACC}\\cdot\\mathrm{AUROC}/(\\mathrm{ACC}+\\mathrm{AUROC})\\); \\(FR_S, FA_U\\)",2504,76)
E(D6,P16,"Ya",ex=0.5,ey=1,nx=0.5,ny=0)
D7=dec("Domain terakhir<br>(15)?",2606,w=240,h=96)
R7=V("Lanjut domain berikutnya <b>tanpa reset</b>: \\(\\mathbf{p}^{(j)},\\omega^{(j)},\\xi^{(j)}\\) dibawa; \\(t\\leftarrow t+1\\)",690,2620,180,68,PROC); CA2=V("A",880,2639,30,30,CON)
E(P16,D7,ex=0.5,ey=1,nx=0.5,ny=0); E(D7,R7,"Tidak",ex=1,ey=0.5,nx=0,ny=0.5); E(R7,CA2,ex=1,ey=0.5,nx=0,ny=0.5)
D8=dec("Semua seed (3) dan aliran<br>(6 OOD × 2 benchmark) selesai?",2728,w=320,h=110)
R8=V("Seed/aliran berikutnya;<br>mulai dari keadaan awal",700,2756,160,54,PROC); CB=V("B",880,2768,30,30,CON)
E(D7,D8,"Ya",ex=0.5,ey=1,nx=0.5,ny=0); E(D8,R8,"Tidak",ex=1,ey=0.5,nx=0,ny=0.5); E(R8,CB,ex=1,ey=0.5,nx=0,ny=0.5)
# connectors (entry side)
CA0=V("A",60,500,30,30,CON); E(CA0,I2,ex=1,ey=0.5,nx=0,ny=0.5)
CB0=V("B",60,303,30,30,CON); E(CB0,P2,ex=1,ey=0.5,nx=0,ny=0.5)
# ---------- Tahap 5 ----------
P17=proc("Agregasi: rata-rata metrik per aliran dan seluruh kondisi; rata-rata ± simpangan baku antar-seed",2900,46)
E(D8,P17,"Ya",ex=0.5,ey=1,nx=0.5,ny=0)
P18=proc("Perbandingan berpasangan (kondisi &amp; seed sama) terhadap DOCO, DOCO-energi, dan kontrol komputasi setara (C1);<br>uji Wilcoxon bertanda + koreksi Holm, \\(\\alpha=0.05\\)",2968,62)
P19=proc("Ablasi komponen (A0–A1, B1–B5, C1–C4) dan analisis mekanisme: norma langkah, ketidaksepakatan antarjalur, dekomposisi ambiguitas, norma fitur/energi <i>known</i> vs <i>unknown</i>, biaya komputasi",3052,62)
O1=V("<b>Output:</b> tabel ACC, AUROC, H-score, \\(\\Delta\\) terhadap DOCO, waktu &amp; memori, hasil uji statistik",CX-220,3136,440,56,IO)
F=V("Selesai",CX-65,3218,130,36,TERM)
chain(P17,P18,P19,O1,F)
xml=('<mxfile host="app.diagrams.net"><diagram id="vrddflow" name="Flowchart VRDD"><mxGraphModel dx="1200" dy="900" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="930" pageHeight="3340" math="1" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'+"".join(C)+"</root></mxGraphModel></diagram></mxfile>")
open("VRDD_flowchart.drawio","w",encoding="utf-8").write(xml);print("cells",len(C))
