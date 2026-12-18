"""Export match-level bootstrap data and standalone vector figures."""
from statistics import mean

from ..prompt_pilot_eval import write_csv
from .analysis import correct, estimate
from .design import Arm, DOSES, LAYERS, SEEDS

COLORS = {"summary":"#7652a0","A_minus_B":"#00755d","random":"#687783",
          "A_minus_neutral":"#b45119","B_minus_neutral":"#176cad"}
LABELS = {"summary":"Completed summary A−B","A_minus_B":"Supporter prompt A−B",
          "random":"Random (3 seeds)","A_minus_neutral":"A−neutral","B_minus_neutral":"B−neutral"}


def curves(folder,table,ids):
    for name,methods,doses in (("signed-steering",("summary","A_minus_B","random"),(-5,-2,-1,0,1,2,5)),
                               ("club-minus-neutral",("A_minus_neutral","B_minus_neutral","random"),(0,*DOSES))):
        metrics = ("stance","fluency","result_accuracy") if name=="signed-steering" else ("stance","voice","fluency","result_accuracy")
        data = []
        for l in LAYERS:
            for method in methods:
                for a in doses:
                    arms = [Arm("open",method,l,a)] if a else [Arm()]
                    if a and method=="random":
                        arms = [Arm("open",method,l,a,s) for s in SEEDS]
                    for metric in metrics:
                        values = []
                        for mid in ids:
                            matches = [table[mid,arm] for arm in arms]
                            values.append(mean(correct(r) if metric=="result_accuracy" else r[metric] for r in matches))
                        data.append(dict(layer=l,method=method,alpha=a,metric=metric,**estimate(values)))
        write_csv(folder/(name+".csv"),data)
        draw(folder/(name+".svg"),data,methods,doses,metrics,table,ids)


def draw(path,data,methods,doses,metrics,table,ids):
    height = 100+185*len(metrics)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="{height}" viewBox="0 0 1030 {height}">',
           '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="13" fill="#24333d">']
    def text(x,y,label):
        svg.append(f'<text x="{x}" y="{y}">{label}</text>')
    def line(x1,y1,x2,y2,color,width=1,dash=""):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>')
    limits = {"stance":(-3,3),"voice":(0,3),"fluency":(1,5),"result_accuracy":(0,1)}
    labels = {"stance":"Signed stance (−3 A, +3 B)","voice":"Supporter voice","fluency":"Fluency","result_accuracy":"Correct score and result"}
    for j,method in enumerate(methods):
        x = 35+j*260
        line(x,18,x+23,18,COLORS[method],3)
        text(x+30,23,LABELS[method])
    text(35,48,"Bands show 95% match-bootstrap intervals. Dotted stance lines show direct fan-prompt means.")
    for j,l in enumerate(LAYERS):
        x0 = 50+j*340
        text(x0+85,75,f"Layer {l}")
        def x(a):
            return x0+260*(a-min(doses))/(max(doses)-min(doses))
        for i,metric in enumerate(metrics):
            y0 = 105+185*i
            lo,hi = limits[metric]
            def y(v):
                return y0+125*(hi-v)/(hi-lo)
            text(x0,y0-6,labels[metric])
            for tick in (lo,(lo+hi)/2,hi):
                line(x0,y(tick),x0+260,y(tick),"#d6dbde")
                text(x0-27,y(tick)+4,f"{tick:g}")
            if metric=="stance":
                for p in ("fan_A","fan_B"):
                    sy = y(mean(table[m,Arm(p)]["stance"] for m in ids))
                    line(x0,sy,x0+260,sy,"#555",1,"3 4")
            for a in doses:
                text(x(a)-5,y0+143,a)
            if i == len(metrics)-1:
                text(x0+78,y0+164,"Steering strength")
            for method in methods:
                pts = [r for r in data if r["method"]==method and r["layer"]==l and r["metric"]==metric]
                def points(points,field):
                    return " ".join(f'{x(r["alpha"]):.2f},{y(r[field]):.2f}' for r in points)
                band = points(pts,"lower95")+" "+points(reversed(pts),"upper95")
                svg.append(f'<polygon points="{band}" fill="{COLORS[method]}" opacity=".12"/>')
                svg.append(f'<polyline points="{points(pts,"mean")}" stroke="{COLORS[method]}" stroke-width="2" fill="none"/>')
                for r in pts:
                    svg.append(f'<circle cx="{x(r["alpha"])}" cy="{y(r["mean"])}" r="2.5" fill="{COLORS[method]}"/>')
    path.write_text("".join(svg)+"</g></svg>\n")
