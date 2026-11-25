# Data licence

The derived data in `DADOS/`, `ARTIGO_*/saidas/` and the Zenodo archives (detections, tracks, splits and provenance
of the annotated frames, reference trajectories, training logs) are released under the Creative Commons Attribution
4.0 International licence (CC BY 4.0).

The trained detectors in `detectores_treinados.zip` (PyTorch `best.pt` weights and the OpenVINO export) were trained
with the Ultralytics package, licensed under AGPL-3.0; their embedded metadata carries the Ultralytics licence notice
(https://ultralytics.com/license), and they are distributed under AGPL-3.0.

Third-party inputs keep their own terms and must be credited:
- hourly rainfall of the Integrated Forecasting System (IFS, about 9 km) of the European Centre for Medium-Range
  Weather Forecasts (ECMWF), obtained through the Open-Meteo Historical Weather API (https://open-meteo.com, CC BY 4.0;
  doi:10.5281/zenodo.7970649); files and columns keep the internal name era5, but the series is not ERA5;
- station A301 of the Brazilian National Institute of Meteorology (INMET), public data;
- tidal constants fitted to the University of Hawaii Sea Level Center record of station 712 (Recife,
  doi:10.7289/V5V40S7W);
- the public datasets used for detector pre-training (listed with their licences in the supplementary material of the
  companion paper); they are not redistributed here.

The annotated images (640 x 640 px) and their labels in `anotacoes_yolo_640.zip` are the Roboflow export of the
PROSHEA dataset imagens-camera, version 8 (https://universe.roboflow.com/prosheadetection/imagens-camera/dataset/8),
released under CC BY 4.0. The raw video (more than 2 TB) and the full-resolution camera frames belong to the PROSHEA-COSTEIRA project
(Universidade Federal de Pernambuco) and are not included, because of their size and because they may show
identifiable passers-by; they are available from the corresponding author on reasonable request, after evaluation of
each request by the PROSHEA-COSTEIRA team.
