# Runbook для настольного Claude Code — обработка скачанных роликов дрона

> Прочитай этот файл целиком, затем выполняй по шагам. Ты работаешь **на машине
> пользователя** (полный доступ к сети, в отличие от облачной песочницы), репозиторий
> уже склонирован. Цель: превратить ссылки/файлы роликов в размеченные видео с оценкой
> вероятности поражения пейнтболом (ветка C, `main_assess.py`).
>
> Контекст проекта: это **исследование/симуляция** (бриф 2.1 §19), не наведение по живым
> целям. P(hit) по моно-видео будет **низким** (дальность по размеру ±20–40%) — это
> ожидаемый, честный результат, демонстрирующий, что дальность — узкое место. **Не
> подгоняй и не выдумывай попадания.** Если ролик непригоден — так и напиши.

Команды ниже даны для Linux/macOS (`.venv/bin/...`). На Windows — `.venv\Scripts\python.exe`.

---

## 0. Что тебе нужно от пользователя (спроси, если не задано)

На **каждый** клип нужны три числа, иначе дальность бессмысленна:
- `wingspan` — реальный размах крыла дрона, м (определи по модели в описании ролика; если
  неизвестно — спроси или возьми правдоподобное, напр. 1.0, и пометь как оценку);
- `fov` — горизонтальный угол обзора камеры (телефон ~60–70°, GoPro/экшн ~120°);
- `tilt` — наклон камеры вверх при съёмке, град (если неизвестно — 0–10°).

И диапазон обрезки (`--start/--duration`) — выбери участок, где дрон реально пролетает.

---

## 1. Окружение (один раз)

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ".[perception,swifts,dev]"
.venv/bin/python -m pip install yt-dlp          # ffmpeg идёт с imageio-ffmpeg
.venv/bin/python -m pytest -q                   # базовая проверка: всё зелёное (209 passed)
```

---

## 2. Подготовка клипа (скачать + обрезать + манифест)

`scripts/prepare_clip.py` качает (≤720p), режет/ужимает (ffmpeg) и пишет
`samples/<name>.mp4` + `samples/<name>.json`. URL или локальный файл:

```bash
.venv/bin/python scripts/prepare_clip.py "<URL-или-файл>" --name <name> \
    --wingspan <м> --fov <град> --tilt <град> --start 00:02 --duration 6 \
    --license "<лицензия>"
```

---

## 3. Оценка (разметка + HUD + анимация выстрела)

```bash
# Группа 1 (штатив/статика): сначала без стабилизации
.venv/bin/python main_assess.py samples/<name>.mp4 --center --out runs/<name>
# Группа 2 (динамика) или если в группе 1 детекция плохая: со стабилизацией
.venv/bin/python main_assess.py samples/<name>.mp4 --stabilize --center --out runs/<name>
```
Параметры клипа берутся из `samples/<name>.json` автоматически (флаги переопределяют).
Результат в `runs/<name>/`: `annotated.mp4`, `centered.mp4`, `assess.csv`, `assess.json`,
`assess_meta.json`.

---

## 4. Проверка результата (открой и оцени)

Открой `runs/<name>/annotated.mp4` и `assess.json`. Хороший прогон:
- `detected_frames / frames` ≳ 0.3 и **рамка реально на дроне** (а не на облаке/птице);
- трек один и стабильный по ходу пролёта; `min_range_m` правдоподобна;
- в `assess.json` заполнены `shots`, `mean_p_hit`, `mean_p_hit_with_rangefinder`.

Если детекция плохая (рамка прыгает по фону, дрон не пойман):
1. добавь `--stabilize` (особенно для динамики);
2. сузь `--start/--duration` до чистого участка с небом;
3. проверь `--fov`/`--wingspan` (неверный FOV → дальность в разы мимо);
4. если фон загромождён или дрон <~15 px — MOG2 не вытянет; пометь клип как непригодный
   для этого детектора (вариант на будущее — YOLO-детектор дронов, ветка `yolo` extra).

Не правь пороги ради красивых цифр. Низкий P(hit) — это корректный вывод, а не баг.

---

## 5. Регрессия (если меняешь код)

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check skyeye tests
```
Должно быть зелёно. Ветки A/B (платформа, стрижи) трогать не нужно.

---

## 6. Коммит результатов

- `runs/` в `.gitignore` — размеченные видео **не** коммить (это артефакты прогона; при
  желании приложи их пользователю отдельно или через релиз).
- В `samples/` коммить **только** клипы с лицензией CC-BY / собственные (проверь поле
  лицензии каждого ролика!) + их `.json`. Видео — через **Git LFS**:
  ```bash
  git lfs install
  git add .gitattributes samples/<name>.mp4 samples/<name>.json
  ```
- Спроси пользователя про ветку перед push (не пушь в `main` без явного разрешения).

---

## 7. Отчёт пользователю

Дай короткую таблицу по каждому клипу:

| клип | стабилизация | detected % | min range | P(hit) размер / дальномер | shots/hits | вывод |
|---|---|---|---|---|---|---|
| flyby1 | нет | 42% | 28 м | 0.2% / 3.1% | 2/0 | дрон пойман; дальность по размеру занижена |

Плюс 1–2 фразы: где сработало, где нет, и общий вывод (дальность — узкое место;
с дальномером P(hit) выше в ~10–30×). Приложи `annotated.mp4`/`centered.mp4` лучших клипов.

---

## Готовые команды под присланные ссылки

Заполни `<wingspan>/<fov>/<tilt>` и диапазон обрезки под каждый ролик.

```bash
# Группа 1 — штатив/статика (assess без --stabilize, при плохой детекции — добавь)
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/watch?v=5jTkdmug_8o" --name s1 --wingspan 1.0 --fov 66 --tilt 5 --start 00:02 --duration 6
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/shorts/hzxFjfl6A9U" --name s2 --wingspan 1.0 --fov 66
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/watch?v=0nyYaL0dGAA" --name s3 --wingspan 1.0 --fov 66
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/watch?v=YHWX1-wlrLY" --name s4 --wingspan 1.0 --fov 66
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/shorts/BjGbFIp5VLQ" --name s5 --wingspan 1.0 --fov 66
for n in s1 s2 s3 s4 s5; do .venv/bin/python main_assess.py samples/$n.mp4 --center --out runs/$n; done

# Группа 2 — динамика (assess с --stabilize)
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/watch?v=PvZnMVKunGk" --name d1 --wingspan 1.0 --fov 66
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/watch?v=d3UR2bREg4c" --name d2 --wingspan 1.0 --fov 66
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/watch?v=qsjDp1YbUbI" --name d3 --wingspan 1.0 --fov 66
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/watch?v=NTBZJVRfVxo" --name d4 --wingspan 1.0 --fov 66
.venv/bin/python scripts/prepare_clip.py "https://www.youtube.com/watch?v=lj9TY8hRIpw" --name d5 --wingspan 1.0 --fov 66
for n in d1 d2 d3 d4 d5; do .venv/bin/python main_assess.py samples/$n.mp4 --stabilize --center --out runs/$n; done
```

---

### Короткий промпт, который можно вставить в настольный Claude Code

> Прочитай `docs/desktop_runbook.md` и выполни его: настрой окружение, подготовь
> присланные ролики через `scripts/prepare_clip.py` (уточни у меня wingspan/FOV/наклон и
> участок обрезки на каждый), прогони `main_assess.py` (группа 1 — без `--stabilize`,
> группа 2 — с `--stabilize`, обе с `--center`), проверь качество детекции, при
> необходимости подстрой стабилизацию/обрезку, затем покажи таблицу результатов и
> приложи лучшие `annotated.mp4`/`centered.mp4`. Лицензии и Git LFS — по руководству; в
> `main` без моего разрешения не пушь.
