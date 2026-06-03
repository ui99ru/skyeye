<div align="center">

# 🛰️ SkyEye

**Пассивное оптическое наблюдение — общее ядро + две ветки**

Живая следящая платформа · оффлайн-анализ стрижей · аналитический слой

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![Tests](https://img.shields.io/badge/tests-132%20passed-brightgreen.svg)](#-тестирование)
[![Lint](https://img.shields.io/badge/ruff-clean-brightgreen.svg)](https://github.com/astral-sh/ruff)
[![License](https://img.shields.io/badge/license-TBD-lightgrey.svg)](#-лицензия)

</div>

---

## 📖 Что это

Проект **многоветочный** поверх общего ядра восприятия (change-order v2):

- **Ветка A — живая платформа-наблюдатель** (реал-тайм). Пан-тилт платформа из брифа
  v3.0: обнаруживает, сопровождает, классифицирует, измеряет дальность до воздушного
  объекта и держит его в кадре. **Только наблюдение** — наведение указывает камеру/сенсор,
  без воздействия на цель.
- **Ветка B — оффлайн-анализ стрижей.** Видео + аудио: мультиобъектный трекинг стаи,
  детекция вскриков (~4–9 кГц), **аудиовизуальная связка** «полёт ↔ крик» из одного клипа.
- **Аналитический слой** — динамика преследования, экономика перехвата, анализ полёта
  стрижей; на симуляции/записях, к приводам не привязан.

Спецификации: [analytics/tracking_platform_brief.md](analytics/tracking_platform_brief.md)
(бриф v3.0), [analytics/implementation_plan.md](analytics/implementation_plan.md),
[analytics/claude_code_change_order_v2_corrected.md](analytics/claude_code_change_order_v2_corrected.md).

---

## 🏗️ Архитектура

```mermaid
flowchart TD
    subgraph CORE["core/ — общее ядро"]
        IF["interfaces: Source · Detector · Tracker · RangeFinder · Actuator"]
        DET["detector: MOG2"]
        TRK["tracker: NN+gating → Hungarian (MOT)"]
        KF["kalman: CV / CA / coordinated-turn → IMM"]
        GEO["geometry"]
        TEL["telemetry: base schema + extensions"]
    end
    subgraph A["platform/ — ветка A (real-time)"]
        LS["live_source"] --> GUID["gimbal: PBVS/IBVS"] --> SM["state_machine"]
        EST["estimator: lead-aiming"]
        RF["rangefinder"]
    end
    subgraph B["swifts/ — ветка B (offline)"]
        VS["video_source"] --> AUD["audio → spectro → calls (4–9 кГц)"]
        AV["audiovisual: связка полёт ↔ крик"]
    end
    CORE --> A
    CORE --> B
```

Единственный шов — `Source` (производит кадры): `LiveCameraSource` (ветка A) и
`VideoFileSource` (ветка B) реализуют один интерфейс; `Detector`/`Tracker`/предсказание
из ядра — общие. `RangeFinder` и `Actuator` есть только в ветке A.

---

## 📍 Состояние

| Слой | Что готово | Тесты |
|---|---|---|
| **core** | геометрия, интерфейсы, телеметрия (база+расширения), MOG2-детектор, MOT-трекер (Hungarian), Калман CV/CA + **IMM (coordinated-turn)** | ✅ |
| **platform (A)** | модель цели/сенсора/платформы/дальномера, оценка+упреждение, PBVS/IBVS, автомат, замкнутый контур, карта работоспособности | ✅ |
| **swifts (B)** | видео-источник, detect+track over video, аудио (ffmpeg→wav, спектрограмма, детекция вскриков), **аудиовизуальная связка** | ✅ |
| **analysis** | динамика преследования, экономика перехвата, полёт стрижей | ⬜ (параллельно) |

**132 теста зелёных, ruff чист.** Sim-реализации стоят за всеми интерфейсами ядра —
управление работает sim→железо без правок.

---

## 🗂️ Структура

```
skyeye/
├── core/                       # ОБЩЕЕ ЯДРО
│   ├── interfaces.py           # Source / Detector / Tracker / RangeFinder / Actuator
│   ├── datatypes.py            # Frame, Detection, Track
│   ├── geometry.py             # мир ENU / углы / пиксели
│   ├── detector.py             # MOG2 (вычитание фона)
│   ├── tracker.py              # MOT: NN+gating → венгерский
│   ├── kalman.py               # TargetKalman (CV/CA) + IMMFilter (CV+CT)
│   ├── stubs.py
│   └── telemetry/              # logger (base+ext) + replay
├── platform/                   # ВЕТКА A — живая платформа (real-time)
│   ├── estimator.py · gimbal.py · state_machine.py · control.py
│   └── telemetry.py            # ext-колонки ветки A
├── swifts/                     # ВЕТКА B — оффлайн-анализ стрижей
│   ├── video_source.py · pipeline.py
│   ├── audio.py · spectro.py · calls.py
│   └── audiovisual.py          # связка полёт ↔ крик (оригинальный вклад)
├── analysis/                   # параллельно: pursuit_dynamics, interception_economics, flight
├── simulation/                 # target_sim (+swift) · sensor_sim · platform_sim · range_finder_sim
└── params.py
params.yaml · main_platform.py · main_swifts.py
```

---

## ⚙️ Установка

Python **3.11** (колёса opencv/scipy/soundfile стабильны; новейший интерпретатор не нужен).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[perception,swifts,dev]"
```

Экстры: `perception` (opencv, scipy — детектор+MOT), `swifts` (soundfile, librosa,
imageio-ffmpeg — аудио ветки B), `yolo` (опц. альтернативный детектор), `dev` (pytest, ruff).

---

## ▶️ Запуск

```powershell
# тесты + линт
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check skyeye tests

# ВЕТКА A — карта работоспособности (sim) + stub-pipeline
.venv\Scripts\python.exe -m skyeye.platform.control     # operability maps (straight + weave)
.venv\Scripts\python.exe main_platform.py               # stub-пайплайн → runs/stub.csv

# ВЕТКА B — анализ клипа
.venv\Scripts\python.exe main_swifts.py <video> [out.csv]   # детекция+трекинг → CSV
```

Аудиовизуальная связка — `skyeye.swifts.audiovisual.analyze_clip(video)`:
видео → треки + крики → совмещённый ряд (`t_ms`, n_tracks, mean_speed, band_energy,
call_event) + корреляция «крик ↔ динамика полёта».

---

## 📊 Телеметрия

Базовая схема (image-plane, мульти-объект; одна строка на трек на кадр):

```
frame_idx, t_ms, track_id, cx, cy, vx, vy, area, confidence, n_tracks
```

Ветки дополняют через `TelemetryWriter(extra_columns=...)`: ветка A — `pan_cmd,
pan_actual, tilt_cmd, tilt_actual, range_m, range_source, state`; ветка B пишет аудио в
отдельный CSV `t_ms, band_energy_4_9khz, call_event`. Любой прогон проверяется реплеем.

---

## 🔬 Ключевые находки

- **Ветка A, прямой пролёт** — PBVS + CV-упреждение держит весь конверт 12–50 м × ±40°
  для всех профилей (лид точно гасит задержку на постоянной скорости).
- **Манёвр (уклонение)** — CV-лид срывается на быстрых целях → мотивирует **IMM**
  (coordinated-turn), который держит поворот заметно лучше CV.
- **Ветка B** — связка «полёт ↔ крик» из одного клипа: готового решения нет, это
  оригинальная часть проекта.

---

## 🧪 Тестирование

```powershell
.venv\Scripts\python.exe -m pytest    # 132 passed
```

core: геометрия, телеметрия, интерфейсы, MOG2, MOT, IMM. platform: цель/сенсор/привод,
Калман, упреждение, наведение, контур, миссия+карта. swifts: видео-источник, пайплайн,
аудио (детекция вскриков, extract через ffmpeg), аудиовизуальная связка end-to-end.

---

## ⚖️ Правовые аспекты

Пассивное оптическое наблюдение со своей территории. Платформа не воздействует на объекты
и не вмешивается в воздушное пространство. «Наведение» = указание камеры (наблюдатель).
Активные меры против воздушных судов/дронов — компетенция государства. Ветка B — съёмка
стрижей с учётом приватности и норм видеозаписи.

---

## 🙏 База для разработки

| Проект | Роль |
|---|---|
| [Anti-UAV](https://anti-uav.github.io) | датасеты воздушных целей (ветка A, детектор) |
| [TRex](https://github.com/mooch443/trex) / [idtracker.ai](https://gitlab.com/polavieja_lab/idtrackerai) | эталон MOT стаи (сравнение с нашим baseline) |
| [BirdNET](https://github.com/birdnet-team/birdnet) | видовая детекция по звуку (роль отделена от линии активности) |
| PID / visual servoing OpenCV | контур удержания цели в центре кадра |

---

## 📜 Лицензия

TBD.

<div align="center">
<sub>Общее ядро · ветка A (платформа) · ветка B (стрижи) · аналитический слой</sub>
</div>
