"""Orquestrador do processamento do projeto 09 (retomável; rode por RODAR_PROCESSAMENTO.bat).

Etapas (cada uma pula o que já está feito, então pode ser interrompida e retomada):

A. em paralelo: treino do detector principal (YOLO11n, 640, divisão por vídeo) e passada do
   acervo que decodifica os quadros diurnos para o cache (decodificação pela iGPU);
B. exporta o melhor modelo para OpenVINO (entrada 384x640) e roda a detecção na iGPU sobre o
   cache, em rodadas, enquanto a passada do acervo continua;
C. validação: detecção a 1 qps nas gravações dos vídeos de teste e validação anotados pelo PROSHEA e comparação
   com os cruzamentos de referência tirados das caixas humanas (07b); se houver contagens manuais feitas na
   ferramenta (06), também a validação complementar com elas (07). Não há etapa D desde 30/10/2026;
E. trilhas e séries (``cavouco.series``) e análises do Artigo 2; avaliações e figuras do Artigo 1;
F. treinos de comparação do Artigo 1 (fila restante) e sua avaliação.

Proteção do disco de trabalho (E:, exFAT, USB): se o Windows marcar o volume como precisando de
reparo, nada é gravado nele; só o treino principal roda, a partir da cópia em C: (CAVOUCO_TRABALHO_C),
e o status explica como reparar (``chkdsk E: /f``). Com o volume são, um treino concluído em C: é
copiado para E:, de onde o resto do fluxo o lê.

Energia: na tomada, o Windows fica impedido de dormir; na bateria, todos os processos do projeto são
suspensos e o Windows pode dormir normalmente (``vigiar_energia``); ao voltar à tomada, tudo continua.

O andamento fica em STATUS_ORQUESTRADOR.txt (em <disco de dados>\\CAVOUCO_PROCESSAMENTO, ou na pasta de C: quando
E: precisa de reparo) e os logs em log_orq_*.txt, na mesma pasta.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from . import config, util

PY = sys.executable
RAIZ = config.PROJETO
COD1 = config.ARTIGO1 / "codigo"
COD2 = config.ARTIGO2 / "codigo"
T = config.TRABALHO
TRABALHO_C = Path(os.environ.get("CAVOUCO_TRABALHO_C") or Path.home() / "CAVOUCO_TRABALHO_C")
TREINO_PRINCIPAL = T / "treinos" / "yolo11n_640_por_video"
TREINO_C = TRABALHO_C / "treinos" / TREINO_PRINCIPAL.name
MODELO_OV = T / "modelos" / "yolo11n_640_por_video_384x640_b4_openvino_model"
VAL = T / "val_1qps"
ARGS_TREINO = ["02_treinar_detectores.py", "--so", "0", "--epocas", "60", "--nucleos", "6"]
_linhas: list[str] = []
_pasta_log = T


_trava_status = threading.Lock()


def status(msg: str):
    linha = f"{datetime.now():%d/%m %H:%M}  {msg}"
    print(linha, flush=True)
    with _trava_status:
        _linhas.append(linha)
        cab = ("ORQUESTRADOR DO PROCESSAMENTO — projeto 09 (Canal do Cavouco)\n"
               "Pode fechar a janela a qualquer momento; ao rodar RODAR_PROCESSAMENTO.bat de novo, continua.\n\n")
        (_pasta_log / "STATUS_ORQUESTRADOR.txt").write_text(cab + "\n".join(_linhas[-60:]) + "\n", encoding="utf-8")


class _EstadoEnergia(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def na_tomada() -> bool:
    """True se o notebook está na tomada (ou se não for possível saber)."""
    s = _EstadoEnergia()
    try:
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return s.ACLineStatus != 0
    except Exception:
        pass
    return True


def _processos_do_projeto() -> list:
    """Filhos do orquestrador e trabalhos do projeto lançados à parte (treinos de comparação, passada órfã)."""
    import psutil
    alvos = {p.pid: p for p in psutil.Process(os.getpid()).children(recursive=True)}
    for p in _outros("02_treinar_detectores") + _outros("cavouco.processar") + _outros("cavouco.series"):
        for q in [p, *p.children(recursive=True)]:
            alvos[q.pid] = q
    return list(alvos.values())


def vigiar_energia(intervalo: int = 60):
    """Thread: na tomada, impede o Windows de dormir; na bateria, suspende os processos do projeto e deixa
    o Windows dormir normalmente, em vez de drenar a bateria até o desligamento com gravações em curso nos
    discos USB (o que aconteceu em 30/10/2026). Ao voltar à tomada, retoma tudo de onde parou.
    O estado de execução do Windows vale por thread, por isso é sempre definido aqui."""
    import psutil
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    pausado = None
    while True:
        tomada = na_tomada()
        if tomada and pausado is not False:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            if pausado:
                for p in _processos_do_projeto():
                    try:
                        # no Windows a suspensão é cumulativa: retoma até o processo voltar a rodar
                        for _ in range(100):
                            if p.status() != psutil.STATUS_STOPPED:
                                break
                            p.resume()
                    except psutil.Error:
                        pass
                status("retomado: notebook de volta à tomada")
            pausado = False
        elif not tomada:
            if not pausado:
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
                status("PAUSADO: notebook na bateria. Ligue o carregador e o processamento continua sozinho.")
            for p in _processos_do_projeto():     # inclusive os que nasceram durante a pausa
                try:
                    if p.status() != psutil.STATUS_STOPPED:   # suspender de novo acumularia a contagem
                        p.suspend()
                except psutil.Error:
                    pass
            pausado = True
        time.sleep(intervalo)


def estado_volume(caminho: Path) -> str:
    """OperationalStatus do volume no Windows ('OK', 'Full Repair Needed'...); '' se não der para consultar."""
    letra = Path(caminho).drive.rstrip(":")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            f"(Get-Volume -DriveLetter {letra}).OperationalStatus -join ','"],
                           capture_output=True, text=True, timeout=120)
        return r.stdout.strip()
    except Exception:
        return ""


def volume_precisa_reparo(caminho: Path) -> bool:
    """Só 'OK' libera a gravação: estado desconhecido (disco desconectado, chkdsk em curso) também espera."""
    return estado_volume(caminho) != "OK"


def rodar(args: list[str], cwd: Path, log: str, env_extra: dict | None = None, esperar: bool = True):
    env = dict(os.environ, **(env_extra or {}))
    fh = open(_pasta_log / f"log_orq_{log}.txt", "a", encoding="utf-8")
    fh.write(f"\n===== {datetime.now():%d/%m/%Y %H:%M} {' '.join(args)}\n"); fh.flush()
    p = subprocess.Popen([PY, "-u", "-X", "utf8", "-W", "ignore", *args], cwd=str(cwd), stdout=fh,
                         stderr=subprocess.STDOUT, env=env)
    if esperar:
        r = p.wait(); fh.close()
        return r
    return p


def _outros(padrao: str) -> list:
    """Processos Python (fora este orquestrador e o lançador do venv) cuja linha de comando contém o padrão."""
    import psutil
    eu = {os.getpid(), os.getppid()}
    achados = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] not in eu and "python" in (p.info["name"] or "").lower() \
                    and padrao in " ".join(p.info["cmdline"] or []):
                achados.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return achados


class ProcessoExterno:
    """Acompanha um processo já em andamento (lançado por um orquestrador anterior) como se fosse um Popen."""

    def __init__(self, procs):
        self.procs, self.returncode = procs, None

    def poll(self):
        if any(p.is_running() for p in self.procs):
            return None
        self.returncode = 0  # código real desconhecido; FIM.txt e ok.json dizem o que foi concluído
        return 0

    def wait(self):
        while self.poll() is None:
            time.sleep(30)
        return self.returncode


def n_ok() -> int:
    return len(util.listar_concluidos(T / "proc"))


def _n_treinos() -> int:
    """Treinos em andamento (o lançador do venv e o interpretador que ele abre contam como um só)."""
    import psutil
    procs = _outros("02_treinar_detectores")
    pids = {p.pid for p in procs}
    n = 0
    for p in procs:
        try:
            n += p.ppid() not in pids
        except psutil.Error:
            pass
    return n


def _assinatura_e() -> str:
    """Do que dependem as séries e as análises (etapa E): gravações processadas e geometria das vistas."""
    geo = config.DADOS / "vistas" / "geometria_vistas.yaml"
    return f"{n_ok()} {int(geo.stat().st_mtime)}"


def treino_feito() -> bool:
    return (TREINO_PRINCIPAL / "FIM.txt").exists()


def lancar_treino():
    """Treino principal: na cópia de C: quando ela existe (ver docstring do módulo), senão em E:.
    Se um treino já estiver rodando, acompanha-o em vez de lançar outro na mesma pasta."""
    ja = _outros("02_treinar_detectores")
    if ja:
        status(f"A: treino já em andamento (PID {', '.join(str(p.pid) for p in ja)}); acompanhando")
        return ProcessoExterno(ja)
    if TREINO_C.exists():
        return rodar(ARGS_TREINO, COD1, "treino", env_extra={"CAVOUCO_TRABALHO": str(TRABALHO_C)}, esperar=False)
    return rodar(ARGS_TREINO, COD1, "treino", esperar=False)


def trazer_treino_de_c():
    if not treino_feito() and (TREINO_C / "FIM.txt").exists():
        shutil.copytree(TREINO_C, TREINO_PRINCIPAL, dirs_exist_ok=True)
        status(f"A: treino concluído em C: copiado para {TREINO_PRINCIPAL}")


def lancar_acervo():
    ja = _outros("cavouco.processar --cache")
    if ja:
        status(f"A: passada do acervo já em andamento (PID {', '.join(str(p.pid) for p in ja)}); acompanhando")
        return ProcessoExterno(ja)
    return rodar(["-m", "cavouco.processar", "--cache", "--largura-cache", "640", "--processos", "3"],
                 config.COMUM, "acervo", esperar=False)


def exportar_modelo():
    if MODELO_OV.exists():
        return
    MODELO_OV.parent.mkdir(parents=True, exist_ok=True)
    from .deteccao import exportar_openvino
    exportar_openvino(TREINO_PRINCIPAL / "weights" / "best.pt", 384, 640, destino=MODELO_OV, lote=4)


def pendentes_deteccao() -> int:
    n = 0
    for p in util.listar_concluidos(T / "proc"):
        if util.existe(p / "cache_quadros.bin"):
            d = p / "det_ok.json"   # modelo comparado pelo nome da pasta: a letra do disco muda entre ligações
            if not util.existe(d) or Path(util.tentar(util.ler_json, d).get("modelo") or "").name != MODELO_OV.name:
                n += 1
    return n


def esperar_reparo(treino=None):
    """E: não está 'OK': não grava nada nele, roda o treino na cópia de C: (se ainda não estiver rodando) e
    espera o reparo (chkdsk); devolve o processo do treino, se houver, para o fluxo normal acompanhá-lo."""
    global _pasta_log
    _pasta_log = TRABALHO_C
    TRABALHO_C.mkdir(parents=True, exist_ok=True)
    status(f"ATENÇÃO: o Windows marca o volume {T.drive} como '{estado_volume(T) or 'indisponível'}'. Nada será "
           f"gravado em {T.drive} até o reparo. Para reparar: abra o Prompt de Comando como administrador e rode "
           f"chkdsk {T.drive} /f (esta janela pode continuar aberta: o treino roda em C:). Quando o volume voltar "
           "a 'OK', o processamento completo recomeça sozinho.")
    if treino is None and TREINO_C.exists() and not (TREINO_C / "FIM.txt").exists():
        status("A: enquanto isso, só o treino do detector principal roda, na cópia em C:")
        treino = lancar_treino()
    avisou = False
    while volume_precisa_reparo(T):
        if treino is not None and treino.poll() is not None and not avisou:
            status(f"A: treino em C: terminou (código {treino.returncode}); aguardando o reparo de {T.drive}")
            avisou = True
        time.sleep(300)
    status(f"{T.drive} está OK; segue o processamento completo")
    _pasta_log = T
    return treino


def main():
    global _pasta_log
    if _outros("cavouco.orquestrar"):
        print("Outro orquestrador já está rodando; esta janela pode ser fechada.", flush=True)
        return
    threading.Thread(target=vigiar_energia, daemon=True).start()
    util.baixar_prioridade("abaixo")
    treino = esperar_reparo() if volume_precisa_reparo(T) else None
    _pasta_log = T
    T.mkdir(parents=True, exist_ok=True)
    status("início")
    total = len(__import__("pandas").read_csv(config.DADOS / "inventario" / "inventario.csv"))

    # ---- A: treino principal + passada do acervo, em paralelo ---------------------------------
    if treino is not None and treino.poll() is not None:
        treino = None
    trazer_treino_de_c()
    if treino is None and not treino_feito():
        status("A: treino do detector principal (retoma do last.pt se houver"
               + (", na cópia em C:)" if TREINO_C.exists() else ")"))
        treino = lancar_treino()
    acervo, tentativas, tent_treino = None, 0, 0
    if n_ok() < total:
        status(f"A: passada do acervo para o cache ({n_ok()} de {total} gravações prontas)")
        acervo = lancar_acervo()

    # ---- B: detecção na iGPU sobre o cache, em rodadas, assim que o modelo existir --------------
    while True:
        if treino is not None and treino.poll() is not None:
            rc_t = treino.returncode; treino = None
            trazer_treino_de_c()
            if not treino_feito() and tent_treino < 3:
                tent_treino += 1
                status(f"A: o treino parou sem concluir (código {rc_t}); retomando ({tent_treino}/3)")
                treino = lancar_treino()
            else:
                status(f"A: treino terminou (código {rc_t})")
        if acervo is not None and acervo.poll() is not None:
            rc = acervo.returncode; acervo = None
            if volume_precisa_reparo(T):
                treino = esperar_reparo(treino)
                acervo = lancar_acervo()
                continue
            if rc != 0 and n_ok() < total and tentativas < 5:
                tentativas += 1
                status(f"A: a passada do acervo parou (código {rc}); reiniciando ({tentativas}/5)")
                acervo = lancar_acervo()
            else:
                status(f"A: passada do acervo terminou (código {rc}; {n_ok()} de {total} prontas)")
        if treino is None and treino_feito():
            exportar_modelo()
            pend = pendentes_deteccao()
            if pend and _outros("--detectar-cache"):
                pend = 0                     # rodada deixada por um orquestrador anterior ainda em curso: espera
            if pend:
                status(f"B: detecção na iGPU sobre o cache ({pend} gravações pendentes; acervo {n_ok()}/{total})")
                rodar(["-m", "cavouco.processar", "--detectar-cache", "--modelo", str(MODELO_OV), "--processos", "2",
                       "--lote", "4"], config.COMUM, "deteccao")
        acervo_vivo = acervo is not None and acervo.poll() is None
        if not acervo_vivo and (treino is None) and treino_feito() and pendentes_deteccao() == 0:
            break
        if not acervo_vivo and treino is None and not treino_feito():
            status("ATENÇÃO: o treino terminou sem FIM.txt; veja log_orq_treino.txt"); break
        time.sleep(120)
    status(f"A/B concluídas: acervo {n_ok()}/{total}; detecção completa")
    # varredura final: saídas truncadas (disco USB) são marcadas e refeitas antes das séries
    rodar(["verificar_saidas.py", "--marcar"], config.COMUM, "verificacao")
    if n_ok() < total:
        status(f"A/B: repassada das {total - n_ok()} gravações pendentes ou marcadas pela verificação")
        rodar(["-m", "cavouco.processar", "--cache", "--largura-cache", "640", "--processos", "3"], config.COMUM, "acervo")
        exportar_modelo()
        rodar(["-m", "cavouco.processar", "--detectar-cache", "--modelo", str(MODELO_OV), "--processos", "2",
               "--lote", "4"], config.COMUM, "deteccao")

    # ---- C: validação a 1 qps -------------------------------------------------------------------
    import pandas as pd

    def a_1qps(ids: list[str], rotulo: str):
        feitos = {p.name for p in util.listar_concluidos(VAL / "proc") if util.existe(p / "det.parquet")}
        falta = sorted(set(ids) - feitos)
        if falta:
            lista = VAL / f"lista_{rotulo}.txt"; VAL.mkdir(parents=True, exist_ok=True)
            lista.write_text("\n".join(falta), encoding="utf-8")
            status(f"C: detecção a 1 qps — {rotulo} ({len(falta)} gravações)")
            rodar(["-m", "cavouco.processar", "--modelo", str(MODELO_OV), "--passo-dia", "1", "--processos", "2",
                   "--lista", str(lista), "--so-lista"], config.COMUM, "validacao",
                  env_extra={"CAVOUCO_TRABALHO": str(VAL)})

    # validação principal, sem trabalho manual novo: cruzamentos de referência tirados das caixas humanas do
    # PROSHEA nos vídeos de teste e validação (07b_validar_com_anotacoes.py)
    meta = pd.read_csv(config.DADOS / "anotacoes" / "proshea_metadados.csv")
    ids_pro = meta[meta.split_video.isin(["test", "val"])].arquivo.dropna().str.extract(r"(\d{14}_\d{14})")[0]
    a_1qps(ids_pro.dropna().unique().tolist(), "proshea")
    status("C: validação com as anotações do PROSHEA")
    rodar(["07b_validar_com_anotacoes.py"], COD1, "validacao")
    # validação complementar, só se alguém tiver feito contagens manuais na ferramenta (06)
    rodar(["06b_importar_contagens.py"], COD1, "validacao")
    if any((config.DADOS / "validacao_contagem").glob("*/*.csv")):
        a_1qps(pd.read_csv(config.DADOS / "validacao_contagem" / "trechos.csv").id.tolist(), "trechos_manuais")
        rodar(["07_validar_contagens.py"], COD1, "validacao")
    # (o conjunto de teste temporal com rótulos corrigidos à mão, 08_amostrar_teste_temporal.py, saiu do fluxo
    # em 30/10/2026: exigiria revisão manual)

    # ---- E: trilhas, séries e análises -------------------------------------------------------------
    # pula quando já feita com as mesmas gravações e a mesma geometria (ETAPA_E_FEITA.txt): num reinício,
    # as séries (4 processos) disputariam a RAM com os treinos de comparação
    marca_e = T / "ETAPA_E_FEITA.txt"
    if marca_e.exists() and marca_e.read_text(encoding="utf-8").strip() == _assinatura_e():
        status("E: séries e análises já feitas com estas gravações e esta geometria; pula")
    else:
        status("E: trilhas e séries (cavouco.series)")
        rodar(["-m", "cavouco.series", "--processos", "4"], config.COMUM, "series")
        for s in ("03_montar_series.py", "01_deriva_mare.py", "04_modelo_contagens.py", "05_eventos_fluxos.py",
                  "06_chuva_camera.py", "10_figuras.py", "resultados_artigo2.py"):
            status(f"E: Artigo 2 — {s}")
            rodar([s], COD2, "artigo2")
        for s in ("04_descrever_dataset.py", "07c_ajustar_rastreador.py", "05_avaliar_rastreamento_sintetico.py",
                  "09_desempenho.py", "10_figuras.py", "resultados_artigo1.py"):
            rodar([s], COD1, "artigo1")
        marca_e.write_text(_assinatura_e(), encoding="utf-8")

    # ---- F: treinos de comparação e avaliação ---------------------------------------------------
    status("F: treinos de comparação (fila completa)")
    while _n_treinos() >= 2:                     # no máximo dois treinos ao mesmo tempo (16 GB de RAM)
        time.sleep(300)
    rodar(["02_treinar_detectores.py", "--epocas", "60", "--nucleos", "8"], COD1, "treino_comparacao")
    while _outros("02_treinar_detectores"):      # filas lançadas à parte (lancadores/*.bat) ainda treinando
        time.sleep(300)
    rodar(["02_treinar_detectores.py", "--epocas", "60", "--nucleos", "8"], COD1, "treino_comparacao")  # o que sobrou
    status("F: avaliação dos detectores")
    rodar(["03_avaliar_detectores.py"], COD1, "avaliacao")
    rodar(["10_figuras.py"], COD1, "artigo1")
    rodar(["resultados_artigo1.py"], COD1, "artigo1")
    status("TUDO PRONTO")
    (T / "TUDO_PRONTO.txt").write_text(f"{datetime.now():%d/%m/%Y %H:%M}", encoding="utf-8")   # encerra o vigia do .bat


if __name__ == "__main__":
    main()
