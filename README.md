# Code, models and data for monitoring floating litter with existing low-frame-rate CCTV (Canal do Cavouco, Recife)

Version 1.0.0 · DOI [10.5281/zenodo.24521339](https://doi.org/10.5281/zenodo.24521339) · code https://github.com/DOMFIRMUS/cavouco-litter-cctv

Authors: Jean Firmino Cardoso, Ana Sofia da Silva Barbosa, Aldo Torres Sales, Allan de Almeida Albuquerque, Ana Paula Lima Pacheco, Arivânia Bandeira Rodrigues, Artur Paiva Coutinho, Augusto Cezar Alves Sampaio, Claude Hammecker, Cíntia Rafaela Lima dos Santos, Daiane Francisca do Nascimento Silva, Damires Braz da Silva, Daniel Amancio Duarte, Diogo César Augusto Pereira de Vasconcelos, Edevaldo Miguel Alves, Elvis Joacir De França, Emmanuel Damilano Dutra, Erika Valente de Medeiros, Frederico Dias Nunes, Jaime Joaquim da Silva Pereira Cabral, Jean Martins, João Paulo Cerquinho Cajueiro, José Antonio Barbosa, José Fernando Oliveira de Souza, José Mário Torres Antonino, José Romualdo de Sousa Lima, Laurent Lassabatere, Lorenzo Spadini, Manuella Virginia Salgueiro Gondim, Marcio Fernando Paixão de Brito, Marco Aurelio Calixto Ribeiro de Holanda, Marcus Metri Corrêa, Micaella Raíssa Falcão de Moura, Pedro Oliveira da Silva, Richard John Heck, Rômulo Simões Cezar Menezes, Sergio Castelo Branco Soares, Severino Martins dos Santos Neto, Simone Rosa da Silva, Suzana Maria Gico Lima Montenegro, Tsang Ing Ren, Willames de Albuquerque Soares, Daniel Milian Pérez and Antonio Celso Dantas Antonino. Data from the PROSHEA-COSTEIRA project (Products for Water, Energy and Food Security in Coastal
Areas; CNPq Process No. 409817/2022-8), Universidade Federal de Pernambuco.

This repository holds the code and the derived data of two companion studies of floating litter counted with an
existing 1-frame-per-second security camera on the Canal do Cavouco, a tidal urban drainage canal in Recife, Brazil:

1. **Article 1** (`ARTIGO_1_DETECCAO_RASTREAMENTO/`): leakage-free evaluation of ten YOLO detectors, low-frame-rate
   tracking (Kalman filter with Mahalanobis association and tracklet stitching), bidirectional line counting and its
   validation against reference crossings derived from human annotations.
2. **Article 2** (`ARTIGO_2_DINAMICA_TEMPORAL/`): two years (June 2024 to June 2026) of daytime litter crossings and
   their relation to rain, tide, the daily and weekly cycles and the season; fluxes with uncertainty.

## Layout

| Folder | Content |
|---|---|
| `_comum/cavouco/` | shared Python package: reading the NVR video, detection on the iGPU (OpenVINO), tracking, counting, time series, statistics |
| `ARTIGO_1_DETECCAO_RASTREAMENTO/codigo/` | dataset preparation, training and evaluation of the detectors, tracker tuning, validation, figures |
| `ARTIGO_2_DINAMICA_TEMPORAL/codigo/` | series with external covariates, litter-track velocity and the tide (with the check of the optical-flow drift against the tracks, `01b_validar_deriva.py`), count models (and the rainy-season sensitivity, `04b_sensibilidade_estacao.py`), rain events and fluxes, figures |
| `ARTIGO_*/saidas/` | every number, table and figure of the two papers (`resultados_artigo*_texto.json` holds the values quoted in the text) |
| `DADOS/` | 10-min series, camera framings and counting geometry, rainfall (ECMWF IFS via Open-Meteo, INMET A301), predicted tide, holidays, inventory of recordings, metadata of the annotations and segments of the count validation (local paths and network addresses removed; each recording is identified by its start and end time) |

The large files are archived only on Zenodo: `detectores_treinados.zip` (13 trained detectors, training settings and
learning curves, and the OpenVINO model used on the archive), `deteccoes_por_gravacao.zip` (detections and per-frame
image covariates of every recording), `trilhas.zip` (tracks and line crossings), `anotacoes_yolo_640.zip` (the
annotated frames at 640 x 640 px as published on Roboflow Universe under CC BY 4.0, their YOLO labels, the
frame-level, video-level and temporal splits and the recording and frame of origin of each image) and
`trajetorias_referencia.zip` (the reference trajectories and line crossings derived from the annotations, used to
validate the tracker and the counter). Each of the last two has its own README.

## Running

Python 3.14 with the packages in `requirements.txt` (`pip install -r requirements.txt`; the file points pip to the
CPU wheels of PyTorch; the tests need `requirements-dev.txt` and run with `python -m pytest _comum/testes -q`). The paths to the video archive and to the heavy outputs are set in
`_comum/cavouco/config.py` (environment variables `CAVOUCO_ACERVO` and `CAVOUCO_TRABALHO`). Without the raw video, the
analyses and figures of Article 2 and the synthetic-tracking figure of Article 1 can be rerun from `DADOS/`,
`ARTIGO_*/saidas/` and the Zenodo archives; the other figures of Article 1 need the raw video or the full-resolution
dataset and are provided ready in `ARTIGO_1_DETECCAO_RASTREAMENTO/saidas/figuras/`. For example:

    python ARTIGO_2_DINAMICA_TEMPORAL/codigo/04_modelo_contagens.py
    python ARTIGO_2_DINAMICA_TEMPORAL/codigo/04b_sensibilidade_estacao.py
    python ARTIGO_2_DINAMICA_TEMPORAL/codigo/05_eventos_fluxos.py
    python ARTIGO_2_DINAMICA_TEMPORAL/codigo/resultados_artigo2.py

## Licences

Code: MIT (`LICENSE`). Derived data and annotated frames: CC BY 4.0 (`LICENSE-DATA.md`), with the third-party terms
listed there. Trained detector weights (`detectores_treinados.zip`): AGPL-3.0, inherited from Ultralytics.

The raw video (more than 2 TB) and the full-resolution frames are not included, because of their size and because they
may show identifiable passers-by; they are available from the corresponding author on reasonable request, after
evaluation of each request by the PROSHEA-COSTEIRA team.

## Citation

See `CITATION.cff`; please also cite the two companion papers.
