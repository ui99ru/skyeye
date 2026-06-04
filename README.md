<div align="center">

# 🛰️ SkyEye

**Оптическое наблюдение и анализ — общее ядро + три ветки**

Живая платформа-наблюдатель · оффлайн-анализ стрижей · аналитический слой · активный перехват (sim, опц.)

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![Tests](https://img.shields.io/badge/tests-209%20passed-brightgreen.svg)](#-тестирование)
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
- **Ветка C — активный перехват** (опц., бриф 2.1). Аддитивно поверх ядра: баллистика +
  точка перехвата, fail-safe автомат огня (SAFE/IDLE/SEARCH/TRACK/AIM/FIRE с `ABORT при
  «человек в зоне»`), калибровка маркера, бюджет ошибок и матрица вероятности поражения.
  Всё в **симуляции** для НИР/закрытого полигона (бриф §19); ветка A не затронута.

Спецификации: [analytics/tracking_platform_brief.md](analytics/tracking_platform_brief.md)
(бриф v3.0, ветки A/B), [analytics/turret_brief_v2-1.md](analytics/turret_brief_v2-1.md)
(бриф 2.1, ветка C), [analytics/implementation_plan.md](analytics/implementation_plan.md),
[analytics/claude_code_change_order_v2_corrected.md](analytics/claude_code_change_order_v2_corrected.md).

---

## 🏗️ Архитектура

```mermaid
flowchart TD
    subgraph CORE["core/ — общее ядро"]
        IF["interfaces: Source · Detector · Tracker · RangeFinder · Actuator · Trigger"]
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
    subgraph C["firing/ — ветка C (sim, опц.)"]
        BAL["ballistics: TOF → solve_intercept"] --> FCM["fire_control: SAFE…FIRE +ABORT"]
        EB["error_budget: §7 RSS → P(hit) §11"]
    end
    CORE --> A
    CORE --> B
    CORE --> C
```

Единственный шов — `Source` (производит кадры): `LiveCameraSource` (ветка A) и
`VideoFileSource` (ветка B) реализуют один интерфейс; `Detector`/`Tracker`/предсказание
из ядра — общие. `RangeFinder` и `Actuator` есть в ветке A; ветка C добавляет `Trigger`
и переиспользует `Actuator` (наводит ствол). Ветка C — **аддитивна и опциональна**:
ветки A/B её не подключают.

---

## 📍 Состояние

| Слой | Что готово | Статус |
|---|---|---|
| **core** | геометрия, интерфейсы, телеметрия (база+расширения), MOG2-детектор, MOT-трекер (Hungarian + **per-track IMM**: сглаживание/предсказание/coast), Калман CV/CA/IMM | ✅ |
| **platform (A)** | модель цели/сенсора/платформы/дальномера, оценка+упреждение, PBVS/IBVS, автомат, замкнутый контур, карта работоспособности | ✅ |
| **swifts (B)** | видео-источник, detect+track, аудио (ffmpeg→wav, спектрограмма, вскрики 4–9 кГц), аудиовизуальная связка, **отчёт-картинка** + аннотир. видео | ✅ |
| **analysis** | полёт стрижей, динамика погони (pure vs PN), экономика перехвата (асимметрия + распределение сенсоров) | ✅ |
| **firing (C)** | баллистика (TOF/снос/перехват), бюджет ошибок + P(hit), калибровка, fail-safe автомат огня, sim-спуск, матрица §11 | ✅ |
| **bench** | сравнение трекинга с эталонами (Norfair) — независимая валидация | ✅ |

**209 тестов зелёных, ruff чист.** Sim-реализации стоят за всеми интерфейсами ядра —
управление работает sim→железо без правок. Проверено на реальных клипах стрижей.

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
│   ├── audiovisual.py          # связка полёт ↔ крик (оригинальный вклад)
│   ├── report.py · visualize.py  # отчёт-картинка + аннотир. видео/спектрограмма (opencv)
│   ├── stabilize.py            # стабилизация эго-движения камеры (Source-обёртка)
│   └── virtual_gimbal.py       # цифровой пан-тилт-зум: держать цель в центре (image-plane IBVS)
├── analysis/                   # flight · pursuit_dynamics (pure/PN) · interception_economics
├── firing/                     # ВЕТКА C — активный перехват (опц., бриф 2.1)
│   ├── ballistics.py           # TOF · снос · solve_intercept (фикс-точка)
│   ├── error_budget.py         # RSS-бюджет (§7) + P(hit) (Rayleigh/CEP)
│   ├── calibration.py · fire_control.py (§5) · telemetry.py · engagement.py (матрица §11)
│   ├── video_assess.py         # оценка перехвата по видео → annotated.mp4 + HUD + анимация
│   └── samples.py              # манифест клипа (wingspan/FOV/tilt)
├── simulation/                 # target_sim · sensor_sim · platform_sim · range_finder_sim · trigger_sim · render_clip
└── params.py
bench/                          # сравнение с эталонами (compare, adapters, Norfair/TRex runners)
samples/                        # клипы дронов + JSON-манифесты (видео — через Git LFS)
params.yaml · main_platform.py · main_swifts.py · main_firing.py · main_assess.py
```

---

## ⚙️ Установка

Python **3.11** (колёса opencv/scipy/soundfile стабильны; новейший интерпретатор не нужен).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[perception,swifts,dev]"
```

Экстры: `perception` (opencv, scipy — детектор+MOT), `swifts` (soundfile, librosa,
imageio-ffmpeg, matplotlib — аудио + отчёт ветки B), `yolo` (опц. альтернативный
детектор), `dev` (pytest, ruff). Эталоны для bench (Norfair) ставятся в **отдельный**
`.venv-bench` (Norfair пинит numpy<2 — нельзя в рабочий venv).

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
.venv\Scripts\python.exe main_swifts.py <video> [out.csv]              # детекция+трекинг → CSV
.venv\Scripts\python.exe -m skyeye.swifts.report <video> [out.png]    # отчёт-таймлайн полёт↔крик
.venv\Scripts\python.exe -m skyeye.swifts.visualize <video> [dir]     # аннотир. видео + спектрограмма

# ВЕТКА C — активный перехват (sim)
.venv\Scripts\python.exe main_firing.py                  # один прогон → runs/firing.csv + meta.json
.venv\Scripts\python.exe -m skyeye.firing.engagement     # матрица вероятности поражения vs бриф §11
.venv\Scripts\python.exe main_assess.py [video]          # оценка перехвата ПО ВИДЕО → runs/assess/annotated.mp4
#   разметка дрона + HUD (дальность по размеру / скорость / состояние / P(hit)) + анимация выстрела.
#   без аргумента рендерит демо-клип; реальное видео: main_assess.py clip.mp4 --wingspan 1.0 --fov 60 --tilt 5
#   --stabilize : убрать тряску/увод камеры (работает для трясущегося/ведомого видео)
#   --center    : доп. вид centered.mp4 — виртуальный гимбал держит дрон в центре
#   параметры клипа берутся из samples/<name>.json при наличии (см. samples/README.md)
```

Аудиовизуальная связка — `skyeye.swifts.audiovisual.analyze_clip(video)`:
видео → треки + крики → совмещённый ряд (`t_ms`, n_tracks, mean_speed, band_energy,
call_event) + корреляция «крик ↔ динамика полёта». `report.py` рисует это одной картинкой.

---

## 📊 Телеметрия

Базовая схема (image-plane, мульти-объект; одна строка на трек на кадр):

```
frame_idx, t_ms, track_id, cx, cy, vx, vy, area, confidence, n_tracks
```

Ветки дополняют через `TelemetryWriter(extra_columns=...)`: ветка A — `pan_cmd,
pan_actual, tilt_cmd, tilt_actual, range_m, range_source, state`; ветка C — те же
плюс `intercept_x/y/z/t, fire_state, fired` и JSON-мета прогона (`*_meta.json`:
профиль, дистанция, hits/shots); ветка B пишет аудио в отдельный CSV `t_ms,
band_energy_4_9khz, call_event`. Любой прогон проверяется реплеем.

---

## 🔬 Ключевые находки

- **Ветка A, прямой пролёт** — PBVS + CV-упреждение держит весь конверт 12–50 м × ±40°
  для всех профилей (лид точно гасит задержку на постоянной скорости).
- **Манёвр (уклонение)** — CV-лид срывается на быстрых целях → мотивирует **IMM**
  (coordinated-turn), который держит поворот заметно лучше CV.
- **Ветка B на реальных клипах** — ~6 стрижей/кадр (медиана), вскрики чётко ловятся
  (пик/медиана полосы 4–9 кГц до 259×). Связка «полёт ↔ крик»: со-возникновение локально
  по событию (визжащая гонка), глобально корреляция слабая.
- **Валидация трекинга** — на тех же детекциях наш трекер ≈ **Norfair** (зрелый сторонний):
  97.6% совпадений точек, ~2.2 px, корреляция счёта/кадр 0.94. Трекинг корректен,
  подтверждено независимо. (TRex оценён и снят — GUI/GPU-only, виснет на длинных клипах.)
- **Ветка C, бюджет ошибок** — баллистика воспроизводит таблицу TOF брифа (v₀≈87 м/с:
  0.23/0.345/0.46 с на 20/30/40 м). Но при заложенных в бриф §7 сигмах (особенно дальномер
  5%) одиночная вероятность поражения **много ниже** целей §11: дальность — узкое место
  (дальномер поднимает аналитический P(hit) ~×10 против оценки по размеру). Это
  количественно подтверждает тезис §7, а не противоречит ему — матрица честно помечает
  ячейки `miss`.
- **Ветка C на видео** (`main_assess.py`) — связка реальное/рендер видео → MOG2+MOT →
  дальность по размеру → перехват + P(hit) + автомат огня → annotated.mp4 с HUD и анимацией
  выстрела. На демо-клипе дальность по размеру даёт ~23 м вместо 30 (та самая ошибка
  ±20–40%), и **mean P(hit) 0.1% против 2.9% с дальномером** — узкое место «дальность»
  буквально видно в кадре. Подставляется любое видео (`--wingspan/--fov/--tilt` или манифест).
- **Нормализация кадра** — `--stabilize` (компенсация эго-движения камеры через
  feature-flow + RANSAC-аффинность) убирает движение фона **~9×** (3.2 → 0.36 px/кадр на
  трясущемся клипе), снимая требование статичной камеры → пригодны трясущиеся и «ведомые»
  ролики. `--center` даёт виртуальный гимбал (image-plane IBVS): дрон всегда в центре кадра.

---

## 📐 Бенчмарк / валидация

Трекинг сверяется с эталонными трекерами **на тех же детекциях** (изолирует слой
ассоциации) — без ручной разметки, по взаимному согласию:

```powershell
# эталоны — в ОТДЕЛЬНОМ venv (.venv-bench), чтобы не ломать рабочий (Norfair пинит numpy<2)
.venv\Scripts\python.exe -m bench.export_detections <video> runs\bench   # наши детекции + треки
.venv-bench\Scripts\python.exe bench\norfair_run.py runs\bench\detections.csv runs\bench\norfair.csv
.venv\Scripts\python.exe -m bench.run_norfair_comparison runs\bench\ours_tracks.csv runs\bench\norfair.csv
```

`bench/compare.py` даёт метрики согласия (match_frac, mean_match_dist, count_corr).
Адаптеры под другие эталоны — `bench/adapters/`.

---

## 🧪 Тестирование

```powershell
.venv\Scripts\python.exe -m pytest    # 209 passed
```

core: геометрия, телеметрия, интерфейсы, MOG2, MOT, IMM. platform: цель/сенсор/привод,
Калман, упреждение, наведение, контур, миссия+карта. swifts: видео-источник, пайплайн,
аудио (вскрики, extract через ffmpeg), аудиовизуальная связка, отчёт. analysis: погоня,
экономика, полёт. firing (C): баллистика (TOF против таблицы брифа), бюджет ошибок+P(hit),
калибровка, fail-safe автомат огня (все ABORT), sim-спуск, движок перехвата (+smoke ветки A).
bench: harness сравнения + TRex/Norfair-адаптеры.

---

## ⚖️ Правовые аспекты

Ветки A/B — пассивное оптическое наблюдение со своей территории: платформа не воздействует
на объекты и не вмешивается в воздушное пространство. «Наведение» = указание камеры
(наблюдатель). Активные меры против воздушных судов/дронов — компетенция государства.
Ветка B — съёмка стрижей с учётом приватности и норм видеозаписи.

**Ветка C (активный перехват)** — только **симуляция** для исследований/закрытого полигона
(бриф 2.1 §19): железа, маркера и реального спуска нет, есть лишь модель в `firing/`.
Автомат огня по дизайну несёт fail-safe `ABORT при «человек в зоне»` и липкий SAFE.
Любое применение по живым целям/в общем воздушном пространстве — вне области проекта.

---

## 🙏 База для разработки

| Проект | Роль |
|---|---|
| [Norfair](https://github.com/tryolabs/norfair) | **эталон MOT** для валидации трекинга (принят; сверка на тех же детекциях) |
| [Anti-UAV](https://anti-uav.github.io) | датасеты воздушных целей (ветка A, детектор) |
| [TRex](https://github.com/mooch443/trex) / [idtracker.ai](https://gitlab.com/polavieja_lab/idtrackerai) | оценены как MOT-эталон; TRex снят (GUI/GPU-only, виснет на длинных клипах), idtracker.ai — арена/фикс-N |
| [BirdNET](https://github.com/birdnet-team/birdnet) | видовая детекция по звуку (роль отделена от линии активности) |
| PID / visual servoing OpenCV | контур удержания цели в центре кадра |

---

## 📜 Лицензия

TBD.

<div align="center">
<sub>Общее ядро · ветка A (платформа) · ветка B (стрижи) · ветка C (перехват, sim) · аналитический слой</sub>
</div>
