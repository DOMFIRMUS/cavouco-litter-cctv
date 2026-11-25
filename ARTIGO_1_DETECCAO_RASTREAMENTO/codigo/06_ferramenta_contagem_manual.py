"""Gera trechos de validação e a ferramenta HTML de contagem manual (Artigo 1).

Seleciona trechos diurnos de ``--minutos`` min estratificados por vista,
estação (chuvosa abr–ago / seca), hora do dia e energia de diferença (indício
de chuva), extrai os quadros a 1 qps em 960x540 com a linha de contagem e o
sentido de jusante desenhados, e escreve ``contagem_manual/index.html``: um
reprodutor local (abre no navegador, sem internet) com atalhos de teclado.

Protocolo do anotador (também exibido na página):
- espaço = reproduzir/pausar; ← → = quadro anterior/seguinte; ↑ ↓ = velocidade;
- quando um item de lixo flutuante CRUZAR a linha amarela, pausar no quadro do
  cruzamento e teclar: J (para jusante, sentido da seta) ou M (para montante),
  seguido da classe: 1 garrafa PET, 2 outro plástico (sacola, copo, embalagem,
  isopor), 3 não plástico (papel, madeira processada, tecido), 4 indeterminado;
- folhas, galhos e macrófitas NÃO são contados;
- Backspace desfaz o último evento; "Exportar CSV" salva os eventos do trecho.

Os CSV exportados vão para ``DADOS/validacao_contagem/<anotador>/`` e são
comparados com o contador automático por ``07_validar_contagens.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_comum"))
from cavouco import config, geometria, sol, util, video  # noqa: E402

DEST = config.TRABALHO / "contagem_manual"


def sortear_trechos(n: int, minutos: int, semente: int) -> pd.DataFrame:
    inv = pd.read_csv(config.DADOS / "inventario" / "inventario.csv", parse_dates=["inicio", "fim"])
    vis = pd.read_csv(config.DADOS / "vistas" / "vistas.csv", parse_dates=["inicio"])
    d = inv.merge(vis[["id", "vista", "ir"]], on="id")
    d = d[~d.ir & (d.dur_s >= 1700)]
    geo = geometria.carregar()
    d = d[d.vista.map(lambda v: bool(geo.get(int(v), {}).get("valida", False)))]
    d["chuvosa"] = d.inicio.dt.month.between(4, 8)
    d["periodo"] = pd.cut(d.inicio.dt.hour, [0, 9, 12, 15, 24], labels=["manha_cedo", "manha", "tarde", "fim_tarde"], right=False)
    rng = np.random.default_rng(semente)
    estratos = list(d.groupby(["vista", "chuvosa", "periodo"], observed=True))
    rng.shuffle(estratos)
    escolha = []
    while len(escolha) < n and estratos:
        for chave, g in list(estratos):
            if len(escolha) >= n:
                break
            r = g.iloc[rng.integers(len(g))]
            na, po = sol.nascer_por(r.inicio.date())
            inicio_min = max(0, int((na - r.inicio.to_pydatetime()).total_seconds()) + 1800)
            k0 = int(rng.integers(inicio_min, max(inicio_min + 1, int(r.dur_s) - minutos * 60)))
            escolha.append({"id": r.id, "caminho": r.caminho, "inicio": r.inicio, "vista": int(r.vista),
                            "k0": k0, "k1": k0 + minutos * 60})
            estratos.remove((chave, g))
    return pd.DataFrame(escolha)


def desenhar(img, geom, escala):
    if geom.get("agua"):
        cv2.polylines(img, [np.int32(np.array(geom["agua"]) * escala)], True, (255, 255, 0), 1)
    (a, b) = np.array(geom["linha"]) * escala
    cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (0, 255, 255), 2)
    m = (a + b) / 2; j = np.array(geom["jusante"], float); j /= np.linalg.norm(j)
    cv2.arrowedLine(img, tuple(np.int32(m)), tuple(np.int32(m + j * 60)), (0, 255, 255), 2, tipLength=0.3)
    return img


HTML = r"""<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>Contagem manual — Canal do Cavouco</title>
<style>body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}img{max-width:100%;border:1px solid #444}
button,select,input{font-size:15px;margin:2px}#ev{font-family:monospace;font-size:13px;max-height:200px;overflow:auto;background:#222;padding:6px}
.k{background:#333;padding:1px 5px;border-radius:3px}</style>
<h2>Contagem manual de lixo flutuante — Canal do Cavouco</h2>
<p>Trecho: <select id="trecho"></select> <label><input type="checkbox" id="feito"> trecho concluído</label>
 Anotador: <input id="anot" size="12" placeholder="seu nome">
 <button onclick="exportar()">Exportar CSV do trecho</button> <button onclick="exportarTodos()">Exportar todos</button></p>
<p><span class="k">espaço</span> play/pausa · <span class="k">←</span><span class="k">→</span> quadro · <span class="k">↑</span><span class="k">↓</span> velocidade ·
<span class="k">J</span>/<span class="k">M</span> cruzou para jusante (rumo ao Capibaribe) / montante, depois classe <span class="k">1</span> garrafa PET <span class="k">2</span> outro plástico
<span class="k">3</span> não plástico <span class="k">4</span> indeterminado · <span class="k">Backspace</span> desfaz. Não contar folhas, galhos e macrófitas.<br>
O sentido é o real da correnteza: a seta amarela é só uma referência. As anotações ficam salvas neste navegador
mesmo se a página fechar; use "Exportar todos" ao terminar (ou de vez em quando).</p>
<div id="aviso" style="color:#fc6;font-weight:bold"></div><div id="info"></div><img id="q"><div id="ev"></div>
<script>
const T = __TRECHOS__;
let ti=0,k=0,play=false,vel=4,sent=null,ev={},feitos={};
const CH='cavouco_contagem_v1';
try{const s=JSON.parse(localStorage.getItem(CH)||'{}');ev=s.ev||{};feitos=s.feitos||{};if(s.anot)document.getElementById('anot').value=s.anot}catch(e){}
function guardar(){try{localStorage.setItem(CH,JSON.stringify({ev:ev,feitos:feitos,anot:document.getElementById('anot').value}))}catch(e){}}
document.getElementById('anot').onchange=guardar;
const sel=document.getElementById('trecho');
function rotulos(){T.forEach((t,i)=>{sel.options[i].text=(feitos[i]?'✓ ':'')+t.nome+' (vista '+t.vista+')'})}
T.forEach((t,i)=>{const o=document.createElement('option');o.value=i;sel.add(o)});rotulos();
sel.onchange=()=>{ti=+sel.value;k=0;mostra()};
const cx=document.getElementById('feito');
cx.onchange=()=>{feitos[ti]=cx.checked;guardar();rotulos()};
function mostra(){const t=T[ti];k=Math.max(0,Math.min(t.n-1,k));cx.checked=!!feitos[ti];
 document.getElementById('aviso').textContent=t.seta_ok===false?'Atenção: neste trecho a seta amarela aponta para MONTANTE. Siga a correnteza: J = jusante (rumo ao Capibaribe).'
  :(t.seta_confirmada===false?'Direção da seta ainda não confirmada nesta vista: siga a correnteza (J = rumo ao Capibaribe) e avise se a seta estiver ao contrário.':'');
 document.getElementById('q').src=t.pasta+'/'+String(k).padStart(4,'0')+'.jpg';
 document.getElementById('info').textContent=t.nome+'  quadro '+(k+1)+'/'+t.n+'  hora '+hora(t,k)+'  vel '+vel+' qps'+(sent?'  sentido '+sent+': tecle a classe':'');
 const l=(ev[ti]||[]).map(e=>e.quadro+'  '+e.hora+'  '+e.sentido+'  classe '+e.classe).join('\n');document.getElementById('ev').textContent=l||'(sem eventos)';}
function hora(t,k){const d=new Date(t.t0_ms+k*1000);return d.toISOString().substr(11,8)}
let timer=null;function ritmo(){clearInterval(timer);timer=setInterval(()=>{if(play){k++;if(k>=T[ti].n)play=false;mostra()}},1000/vel)}ritmo();
document.onkeydown=e=>{const t=T[ti];
 if(e.key===' '){play=!play;e.preventDefault()}
 else if(e.key==='ArrowRight'){k++;play=false}else if(e.key==='ArrowLeft'){k--;play=false}
 else if(e.key==='ArrowUp'){vel=Math.min(30,vel*2);ritmo()}else if(e.key==='ArrowDown'){vel=Math.max(1,vel/2);ritmo()}
 else if(e.key==='j'||e.key==='J'){sent='jusante';play=false}else if(e.key==='m'||e.key==='M'){sent='montante';play=false}
 else if(sent&&'1234'.includes(e.key)){(ev[ti]=ev[ti]||[]).push({quadro:k,hora:hora(t,k),sentido:sent,classe:+e.key});sent=null;guardar()}
 else if(e.key==='Backspace'){(ev[ti]||[]).pop();e.preventDefault();guardar()}
 mostra()};
const CAB='trecho,id_gravacao,k0,quadro,instante_local,sentido,classe,anotador\n';
// uma linha por evento; um trecho marcado como concluído ganha também uma linha "concluido" (quadro -1), que
// distingue "contado, sem cruzamentos" de "ainda não contado" na validação (07_validar_contagens.py)
function linhas(i,a){const t=T[i];return (ev[i]||[]).map(e=>[t.nome,t.id,t.k0,e.quadro,e.hora,e.sentido,e.classe,a].join(',')+'\n').join('')
 +(feitos[i]?[t.nome,t.id,t.k0,-1,'','concluido',0,a].join(',')+'\n':'')}
function baixar(csv,nome){const b=new Blob([csv],{type:'text/csv'});const u=URL.createObjectURL(b);const l=document.createElement('a');
 l.href=u;l.download=nome;l.click()}
function exportar(){const a=document.getElementById('anot').value||'anonimo';baixar(CAB+linhas(ti,a),T[ti].nome+'_'+a+'.csv')}
function exportarTodos(){const a=document.getElementById('anot').value||'anonimo';let csv=CAB;
 T.forEach((t,i)=>csv+=linhas(i,a));baixar(csv,'contagem_TODOS_'+a+'.csv')}
mostra();
</script></html>"""


# seta desenhada nos quadros extraídos em 26/10/2026 (geometria de então), para os trechos sem esse registro
SETA_26OUT = {2: [0.57, -0.82], 3: [-0.88, 0.47], 4: [-0.885, 0.466], 5: [-0.68, 0.73]}


def escrever_html(meta: list[dict]):
    """index.html com, por trecho, se a seta desenhada concorda com o jusante atual da geometria (seta_ok) e se
    esse jusante já foi confirmado (pela deriva robusta ou pelo anotador)."""
    geo = geometria.carregar()
    for m in meta:
        g = geo.get(int(m["vista"]), {})
        atual = np.array(g.get("jusante", [1, 0]), float)
        desenhada = np.array(m.get("jusante_desenhado") or SETA_26OUT.get(int(m["vista"]), atual), float)
        m["jusante_desenhado"] = desenhada.tolist()
        m["seta_ok"] = bool(np.dot(atual, desenhada) > 0)
        m["seta_confirmada"] = g.get("jusante_confirmado") not in (False, "provisorio", None)
    (DEST / "index.html").write_text(HTML.replace("__TRECHOS__", json.dumps(meta)), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--minutos", type=int, default=10)
    ap.add_argument("--semente", type=int, default=config.SEMENTE)
    ap.add_argument("--so-html", action="store_true",
                    help="só reescreve index.html com os trechos já extraídos (p.ex. depois de corrigir a geometria)")
    a = ap.parse_args()
    if a.so_html:
        txt = (DEST / "index.html").read_text(encoding="utf-8")
        ini = txt.index("const T = ") + len("const T = ")
        escrever_html(json.loads(txt[ini:txt.index(";\n", ini)]))
        print("ferramenta reescrita:", DEST / "index.html")
        return
    util.baixar_prioridade()
    DEST.mkdir(parents=True, exist_ok=True)
    tr = sortear_trechos(a.n, a.minutos, a.semente)
    (config.DADOS / "validacao_contagem").mkdir(parents=True, exist_ok=True)
    tr.to_csv(config.DADOS / "validacao_contagem" / "trechos.csv", index=False)
    meta = []
    for i, r in enumerate(tr.itertuples()):
        nome = f"T{i + 1:02d}_{r.id[:12]}"
        pasta = DEST / nome
        pasta.mkdir(exist_ok=True)
        geom = geometria.da_vista(r.vista)
        n = 0
        for q in video.ler(r.caminho, r.inicio.to_pydatetime(), passo=1, primeiro=r.k0, maximo=r.k1 - r.k0,
                           escala=0.5):
            cv2.imwrite(str(pasta / f"{q.indice - r.k0:04d}.jpg"), desenhar(q.imagem, geom, 0.5),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            n += 1
        t0 = r.inicio + pd.Timedelta(seconds=r.k0)
        meta.append({"nome": nome, "pasta": nome, "id": r.id, "k0": int(r.k0), "n": n, "vista": int(r.vista),
                     "t0_ms": int((t0 - pd.Timestamp("1970-01-01")) / pd.Timedelta(milliseconds=1)),
                     "jusante_desenhado": list(map(float, geom["jusante"]))})
        print(nome, n, "quadros", flush=True)
    escrever_html(meta)
    print("ferramenta:", DEST / "index.html")


if __name__ == "__main__":
    main()
