"""cavouco — monitoramento de lixo flutuante no Canal do Cavouco (Recife) por CFTV.

Pacote compartilhado pelos dois artigos do projeto 09. Módulos principais:

- ``config``          caminhos, fuso horário e constantes do acervo
- ``inventario``      varredura do acervo .dav/.mp4, deduplicação e lacunas
- ``video``           leitura dos .dav (HEVC intra, 1 qps) decodificando só os quadros pedidos
- ``vistas``          impressão digital de cena, agrupamento de enquadramentos e modo IR
- ``geometria``       ROI da água, linhas de contagem e transecto do muro por enquadramento
- ``deteccao``        detector YOLO (Ultralytics / OpenVINO) restrito à ROI
- ``rastreamento``    rastreadores para baixa taxa de quadros (Kalman + fluxo superficial)
- ``contagem``        cruzamento de linha com sentido e classificação por trajetória
- ``hidro_imagem``    nível d'água, direção do escoamento e chuva estimados da imagem
- ``processar``       processamento em lote, retomável, do acervo
- ``externos``        chuva (INMET), maré (previsão harmônica) e feriados
"""

__version__ = "1.0.0"
