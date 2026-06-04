# P0 — источники датасета: доступ и аудит лицензий

Машиночитаемый реестр: [`catalog/datasets.json`](../catalog/datasets.json).
Аудит лицензий/доступа от 2026-06-04 по официальным репо — **перепроверить перед
скачиванием** (условия меняются между установками челленджей).

> Принцип: **медиа НЕ коммитим** в git (research-only или тяжёлое). В репо живут
> только реестр, адаптеры лейблов и манифесты-указатели. `data/` уже в `.gitignore`.

## Сводная таблица

| Набор | Медиа | Каналы | POV | Лицензия | Коммерч. | Доступ | Формат лейблов | Приор. |
|---|---|---|---|---|---|---|---|---|
| **Drone-vs-Bird** | видео | RGB | наземн., движ. камера, птицы | research-only | ✗ | email-соглашение | `frame n (x y w h cls)*` | **1** |
| **Anti-UAV** | видео | RGB+ИК | наземн., трекинг | MIT | ✓ | прямое | json bbox+attrs+exists | 2 |
| **NPS-Drones** | видео | RGB | наземн., небо, далеко | BSD-3 ✓ | ✓ | прямое | xyxy gt (`Clip_N_gt.txt`) | 3 |
| **Det-Fly** | фото | RGB | **air-to-air** | MIT | ✓ | прямое | VOC-XML | 4 |
| FL-Drones | видео | RGB | наземн. | по запросу автора | ✗ | непублично | bbox | 9 |

## По наборам

### 1. Drone-vs-Bird (WOSDETC) — старт
- **Доступ:** письмо на `wosdetc@googlegroups.com`, подписать data-usage agreement.
- **Лицензия:** только research, non-commercial. В публичный репо медиа/лейблы **нельзя**.
- **Формат:** текст по кадрам `framenum num_objs (obj_x obj_y obj_w obj_h obj_class)*`
  — **совпадает с нашим внутренним bbox** → адаптер тривиален.
- **Почему первый:** реальные сцены, движущаяся камера, **птицы как hard-negatives**
  (прямо бьёт по «не спутать дрон с птицей»). Ближе всего к боевой задаче.

### 2. Anti-UAV
- **Доступ:** прямые ссылки (Google Drive / Baidu pw `sagx` / ModelScope) с
  [репо](https://github.com/ZhaoJ9014/Anti-UAV). Брать **Anti-UAV300** (RGB+ИК);
  410/600 — только ИК.
- **Лицензия:** MIT (коммерч. ок + атрибуция).
- **Формат:** per-frame bbox + атрибуты + флаг наличия цели. Single-target → даёт
  **MOTA/IDF1** и ИК-канал (бонус для будущего).

### 3. NPS-Drones
- **Доступ:** видео — [Purdue/Bouman](https://engineering.purdue.edu/~bouman/UAV_Dataset/);
  аннотации — [Dogfight repo](https://github.com/mwaseema/Drone-Detection#annotations).
- **Лицензия:** **BSD-3-Clause** (Bouman 2022, подтверждена `LICENSE.txt`) — коммерч. ок + атрибуция.
- **Формат:** оригинал — `Clip_N_gt.txt`: `time_layer: <кадр> detections: (x1 y1 x2 y2)` (xyxy);
  Dogfight-репо даёт YOLO-конверсию. `Videos.zip` 2.03 ГБ, 50 клипов, bbox ~18×22px.
- **Сильное:** мелкий объект (15–40 px) на чистом небе — то, чего не было в наших роликах.

### 4. Det-Fly
- **Доступ:** OneDrive (Westlake) / Baidu (токены в [репо](https://github.com/Jake-WU/Det-Fly)),
  зеркало на Roboflow. 13k+ фото.
- **Лицензия:** MIT.
- **Оговорка:** **air-to-air** (камера в воздухе снимает другой дрон) — НЕ наземный
  наблюдатель. Годен для обучения YOLO на фоне/мелком объекте, слаб для геометрии
  наземного POV. Только фото (нет непрерывности треков).

### FL-Drones — отложить
Непубличный, только по разрешению авторов.

## Чеклист P0 (действия человека — я не могу подписывать соглашения/качать за тебя)

- [ ] Отправить запрос на `wosdetc@googlegroups.com`, подписать DUA (Drone-vs-Bird).
- [ ] Скачать Anti-UAV300 (RGB+ИК) с офиц. репо.
- [ ] Скачать NPS-Drones: видео (Purdue) + аннотации (Dogfight); **уточнить лицензию**.
- [ ] Скачать Det-Fly (OneDrive/Baidu/Roboflow).
- [ ] Сложить сырьё под `data/datasets/<id>/` (вне git).
- [ ] Подтвердить лицензии в [`catalog/datasets.json`](../catalog/datasets.json)
      (снять флаги «VERIFY»).

## Что коммитим vs нет

| Можно в git | Нельзя в git |
|---|---|
| `catalog/datasets.json`, адаптеры, eval-харнесс | видео/кадры (research-only/тяжёлое) |
| манифесты-указатели (`<clip>.json` без медиа) | лейблы research-only наборов |
| метрики, отчёты | сырые DUA-данные |

## Переход к P1

После доступа: адаптеры лейблов (wosdetc-txt / json-attrs / visdrone / voc-xml →
внутренний bbox), quality-gate линтер клипов (POV/overlay/размер/лицензия),
реестр манифестов со сплитами **по роликам**. Старт адаптера — Drone-vs-Bird
(формат уже наш).
