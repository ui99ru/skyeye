<div align="center">

# 🛰️ SkyEye

**Пассивная оптическая следящая платформа для воздушных объектов**

Обнаружение → сопровождение → классификация → дальность → оповещение

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![Tests](https://img.shields.io/badge/tests-18%20passed-brightgreen.svg)](#-тестирование)
[![Lint](https://img.shields.io/badge/ruff-clean-brightgreen.svg)](https://github.com/astral-sh/ruff)
[![Phase](https://img.shields.io/badge/фаза-0%20fundament-orange.svg)](#-состояние-проекта)
[![License](https://img.shields.io/badge/license-TBD-lightgrey.svg)](#-лицензия)

</div>

---

## 📖 Что это

Автономная **пан-тилт платформа**, которая в пределах прямой видимости обнаруживает,
сопровождает, классифицирует и измеряет дальность до воздушного объекта (дрон, птица,
ЛА), удерживая его в кадре камеры, и поднимает оповещение. Рабочая дистанция 30–50 м.

> **Только наблюдение.** Платформа направляет камеру и сенсоры — и не оказывает на
> объект никакого физического воздействия. Огневая цепочка предыдущих версий полностью
> удалена (см. бриф v3.0). Это пассивный сенсор в правовом поле.

Полная постановка задачи и план — в
[analytics/tracking_platform_brief.md](analytics/tracking_platform_brief.md) (бриф v3.0)
и [analytics/implementation_plan.md](analytics/implementation_plan.md).

### Ключевые свойства

- 🎯 **Упреждающее сопровождение** — удерживает быструю цель в центре кадра несмотря на
  задержку цепочки ~120 мс (компенсация фильтром Калмана).
- 🧩 **Модульность через интерфейсы** — один и тот же код управления работает и в
  симуляторе, и на железе. Алгоритм не знает, с чем общается.
- 🔄 **Петля sim↔real** — алгоритм доводится в симуляторе, каждый замер с железа
  возвращается в модель и заставляет перетюнить.
- 📊 **Полная телеметрия** — каждый кадр пишется в CSV; любая правка проверяется
  офлайн-реплеем без выезда в поле.
- ⚖️ **Правовое поле** — пассивное оптическое наблюдение со своей территории, без
  вмешательства в воздушное пространство.

---

## 🏗️ Архитектура

```mermaid
flowchart TD
    A["📷 ВОСПРИЯТИЕ<br/>Камера 60fps → YOLOv8n → CSRT-трекер<br/>→ Классификатор → Оценка дальности"]
    B["🧠 СОПРОВОЖДЕНИЕ / ПРЕДСКАЗАНИЕ<br/>Фильтр Калмана → сглаживание<br/>+ упреждающая точка наведения"]
    C["🔀 КОНЕЧНЫЙ АВТОМАТ<br/>STANDBY → SEARCH → TRACK → ALERT / LOST"]
    D["🎮 НАВЕДЕНИЕ КАМЕРЫ<br/>Контроллер приводов → Пан-тилт<br/>(камера + дальномер)"]
    E["🔔 ОПОВЕЩЕНИЕ + ТЕЛЕМЕТРИЯ<br/>Алерт (звук/push/лог) → CSV → Replay"]

    A -->|"x, y, z, t, class, confidence"| B
    B -->|"pan, tilt"| C
    C -->|"команды наведения"| D
    D --> E
    E -.->|"replay для регрессии"| B
```

### Шов sim↔real

Единственная граница между кодом управления и внешним миром — четыре `Protocol`-а в
[tracker/interfaces.py](tracker/interfaces.py). За ними подключаются две семьи реализаций:

```mermaid
flowchart LR
    subgraph CTRL["Код управления (prediction + control + state_machine)"]
        ALGO["алгоритм<br/>не знает, с чем работает"]
    end
    subgraph IFACE["Интерфейсы (tracker/interfaces.py)"]
        S["Sensor"]
        D["Detector"]
        R["RangeFinder"]
        A["Actuator"]
    end
    subgraph SIM["Симулятор"]
        S1["SimSensor"]
        D1["SimDetector"]
        R1["SimRangeFinder"]
        A1["SimActuator"]
    end
    subgraph HW["Железо"]
        S2["PiSensor"]
        D2["YoloDetector"]
        R2["LidarRangeFinder"]
        A2["ServoActuator"]
    end

    ALGO --> S & D & R & A
    S --> S1 & S2
    D --> D1 & D2
    R --> R1 & R2
    A --> A1 & A2
```

---

## 🔄 Методология: петля sim↔real

Несущий принцип всего проекта (план §0): **виртуальная среда первична**. Алгоритм
доводится до рабочего состояния в симуляторе на оценочных параметрах, затем каждая
аппаратная итерация измеряет реальный параметр, **возвращает его в симулятор** и
заставляет перетюнить алгоритм.

```mermaid
flowchart TD
    M["📏 Измерить реальный параметр<br/>задержка / угл. скорость / ошибка дальности / шум"]
    P["🔧 Подставить в модуль симулятора"]
    T["⚙️ Перетюнить алгоритм под новую реальность"]
    R["▶️ Регрессия: реплей записанных прогонов"]
    J["📒 Зафиксировать «предполагалось / измерено»<br/>в params.yaml"]
    M --> P --> T --> R --> J --> M
```

Три инварианта, залоченные в Фазе 0 и больше не меняющиеся:

| Инвариант | Где | Зачем |
|---|---|---|
| 4 интерфейса `Sensor/Detector/RangeFinder/Actuator` | [interfaces.py](tracker/interfaces.py) | один код управления для sim и железа |
| Схема телеметрии CSV (25 колонок) | [telemetry/](tracker/telemetry/) | регрессия реплеем до выкатки на железо |
| Журнал параметров `assumed → measured` | [params.yaml](params.yaml) | мера зрелости: сколько строк стало `measured` |

---

## 📍 Состояние проекта

> **Фаза 0 (Фундамент) — завершена.** 18 тестов зелёных, ruff чист, stub-pipeline
> пишет 120 кадров и проходит round-trip через реплей.

| Фаза | Что | Статус |
|---|---|:---:|
| **0. Фундамент** | геометрия, интерфейсы, телеметрия, журнал параметров, stub-pipeline | ✅ |
| **1. Цифровой двойник** | модель цели/сенсора/платформы, Калман + упреждение, автомат состояний | ⏳ |
| **2. Восприятие на данных** | YOLOv8 + CSRT, классификация, оценка дальности по размеру | ⬜ |
| **3. Железо (петля)** | задержки → дальномер → приводы → замкнутый контур | ⬜ |
| **4. Регрессионный стенд** | полный pipeline на железе, набор записанных прогонов | ⬜ |
| **5. Полевые испытания** | RC-мишень → планер → квадрокоптер → самолётный дрон | ⬜ |

---

## 🗂️ Структура репозитория

```
skyeye/
├── tracker/                    # основной пакет
│   ├── interfaces.py           # 🔒 Sensor / Detector / RangeFinder / Actuator — шов
│   ├── datatypes.py            # Frame, Detection
│   ├── geometry.py             # 3 кадра координат + переходы (round-trip тесты)
│   ├── params.py               # загрузчик params.yaml
│   ├── stubs.py                # Phase-0 заглушки четырёх интерфейсов
│   ├── main.py                 # скелет pipeline
│   ├── perception/             # Фаза 2: detector, tracker, range_finder
│   ├── prediction/             # Фаза 1: kalman
│   ├── control/                # Фаза 1: gimbal (visual servoing), state_machine
│   ├── alerting/               # notifier
│   ├── simulation/             # Фаза 1: drone_sim, sensor_sim, platform_sim, visualizer
│   ├── analysis/               # отдельно: pursuit_dynamics, interception_economics
│   └── telemetry/              # logger (запись CSV) + replay (чтение)
├── tests/                      # pytest: геометрия, телеметрия, соответствие интерфейсам
├── analytics/                  # бриф v3.0 + план реализации
├── params.yaml                 # 📒 журнал параметров (assumed / measured)
├── pyproject.toml              # деп-ы, ruff, pytest
└── requirements.txt
```

---

## ⚙️ Установка

Проект построен на **Python 3.11** (не 3.13 — скомпилированные колёса opencv/ultralytics/torch
отстают от свежего интерпретатора).

```powershell
# Windows / PowerShell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bash
# Linux / macOS
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Фаза 0 тянет только лёгкое ядро (`numpy`, `pyyaml`) + dev (`pytest`, `ruff`). Тяжёлый
CV-стек (`opencv-python`, `ultralytics`) подключается в Фазе 2 через
`pip install -e ".[perception]"`.

---

## ▶️ Запуск

```powershell
# Тесты: геометрия + телеметрия + соответствие интерфейсам
.venv\Scripts\python.exe -m pytest

# Stub-pipeline: sensor → detector → geometry → actuator → log
# пишет runs/stub.csv и проверяет round-trip через реплей
.venv\Scripts\python.exe -m tracker.main

# Линт
.venv\Scripts\ruff.exe check tracker tests
```

Ожидаемый вывод pipeline:

```
wrote runs\stub.csv : 120 frames, 120 with detection
replay round-trip OK
```

---

## 🧭 Системы координат

Самая частая причина боли в таких проектах — путаница кадров. Определены три и все
переходы между ними **в одном модуле** [geometry.py](tracker/geometry.py), под охраной
круговых тестов:

| Кадр | Описание |
|---|---|
| **Мир (ENU)** | восток-север-вверх, начало в точке установки платформы; цель живёт здесь |
| **Платформа** | `(pan, tilt)` — азимут по часовой от севера + возвышение над горизонтом |
| **Изображение** | пиксели, главная точка `(cx, cy)`, pinhole-модель OpenCV |

Гарантируемые тождества (тесты в [tests/test_geometry.py](tests/test_geometry.py)):

```
мир → углы → мир           == исходная точка
мир → пиксель → мир        == исходная точка
оптическая ось → пиксель   == (cx, cy)
```

---

## 📊 Контракт телеметрии

Каждый кадр любого прогона (симулятор или поле) пишется в **фиксированную CSV-схему**
из 25 колонок (бриф §9). Схема заморожена в Фазе 0 и не ломается — на ней держится
регрессия реплеем.

```
timestamp_ms, detected, class, confidence,
bbox_x, bbox_y, bbox_w, bbox_h,
range_m, range_source,
world_x, world_y, world_z,
kalman_x, kalman_y, kalman_z, kalman_vx, kalman_vy, kalman_vz,
pan_cmd, tilt_cmd, pan_actual, tilt_actual,
state, alert_raised
```

[`TelemetryLogger`](tracker/telemetry/logger.py) пишет, [`read_run`](tracker/telemetry/replay.py)
читает обратно с коэрцией типов. Запись → чтение → запись возвращает идентичные записи
(тест в [tests/test_telemetry.py](tests/test_telemetry.py)).

---

## 📒 Журнал параметров

[params.yaml](params.yaml) — живой артефакт, мера зрелости проекта. Чем больше строк
перешло из `assumed` в `measured`, тем ближе симулятор к реальности.

```yaml
processing_latency_ms:   {value: 120,  status: assumed, next: H1}  # → измерится в итерации H1
range_error_pct:         {value: 5,    status: assumed, next: H2}
platform_max_speed_dps:  {value: 400,  status: assumed, next: H3}
...
```

`status` показывает, что ещё на оценке; `next` — какая аппаратная итерация это измерит.

---

## 🧪 Тестирование

```powershell
.venv\Scripts\python.exe -m pytest
# 18 passed in 0.09s
```

| Файл | Что проверяет |
|---|---|
| [test_geometry.py](tests/test_geometry.py) | круговые преобразования, известные направления, ортонормальность базиса, «за камерой» → ошибка |
| [test_telemetry.py](tests/test_telemetry.py) | round-trip записи, заголовок == схема, обработка `None` |
| [test_interfaces.py](tests/test_interfaces.py) | заглушки удовлетворяют `Protocol`-ам (`isinstance`) |

---

## 🗺️ Дорожная карта

### Фаза 1 — Цифровой двойник
- **S1** `simulation/drone_sim.py` — три профиля цели, траектории Dubins
- **S2** `simulation/sensor_sim.py` — проекция 3D→bbox, шум центроида, задержка, отсечение по FOV
- **S3** `simulation/platform_sim.py` — привод 2-го порядка с лимитами скорости/ускорения
- **S4** `prediction/kalman.py` + `control/` — Калман + упреждение + visual servoing (IBVS/PBVS)
- **S5** `control/state_machine.py` — автомат + прогон 100 сценариев × 3 профиля → «карта работоспособности»

### Фаза 2 — Восприятие
- **P1** детекция на датасете Anti-UAV (YOLOv8n)
- **P2** гибрид YOLO + CSRT
- **P3** классификация + оценка дальности по размеру

### Фаза 3 — Железо (петля sim↔real)
- **H1** камера + RPi: реальные задержки → перетюнить упреждение
- **H2** дальномер TFmini Plus → реальная ошибка дальности
- **H3** характеризация приводов → пересчёт «карты работоспособности»
- **H4** замкнутый контур на живой близкой цели

### Фазы 4–5
Регрессионный стенд → полевые испытания (RC-мишень → планер → квадрокоптер → самолётный дрон).

---

## 🔬 Аналитический слой

Полностью отделён от управления (бриф §12, план §8). Работает на смоделированных или
записанных траекториях, ничего не приводит в действие:

- **`analysis/pursuit_dynamics.py`** — кривые погони vs упреждение, пропорциональная
  навигация, дифференциальные игры преследования-уклонения.
- **`analysis/interception_economics.py`** — модель асимметрии стоимости, сценарный
  анализ «когда пассивные меры выгоднее активных», распределение сенсоров под бюджет.

---

## ⚖️ Правовые аспекты

Пассивное оптическое наблюдение со своей территории своими сенсорами — в правовом поле.
Платформа не воздействует на объекты и не вмешивается в воздушное пространство. Активные
меры против воздушных судов и дронов — компетенция государства. При съёмке учитывать
приватность и местные нормы видеозаписи.

---

## 🙏 База для разработки

| Проект | Что берём |
|---|---|
| [UAV Kalman Tracker](https://github.com/yudhisteer/UAV-Drone-Object-Tracking-using-Kalman-Filter) | фильтр Калмана для дрона, предсказание при потере трека |
| [Anti-UAV Challenge](https://anti-uav.github.io) | датасеты видео с дронами для разработки без живой цели |
| [HackerShack Tracking Turret](https://github.com/HackerShackOfficial/Tracking-Turret) | механика пан-тилт и связка RPi + приводы |
| PID / visual servoing туториалы OpenCV | контур удержания объекта в центре кадра |

---

## 📜 Лицензия

TBD.

<div align="center">
<sub>Следующий шаг — Фаза 1, итерация S1: <code>simulation/drone_sim.py</code></sub>
</div>
