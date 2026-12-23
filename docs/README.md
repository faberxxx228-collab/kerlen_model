# Kerlen · STAGE 001

Команды PowerShell из D:\Kerlen-4b. Все вычисления локальные, один GPU. Для повторного запуска в готовом окружении сеть не требуется.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py security/fetch.py --verify
& $py -m pip check
& $py -m training.data
& $py -m evaluation.run --output reports/new-base.jsonl
& $py -m training.run --run demo --steps 1
& $py -m training.run --run demo --steps 2 --resume checkpoints/demo/step-1
& $py -m inference.run "Как тебя зовут?" --adapter models/kerlen/demo-2
& $py -m inference.run "ID на этикетке" --file datasets/eval/doc.png
& $py -m inference.run "Квадрат движется" --video --file datasets/eval/move.mp4
& $py -m evaluation.run --adapter models/kerlen/demo-2 --output reports/demo.jsonl
```

Имя запуска и путь отчёта должны быть новыми. steps означает итоговое число шагов. Сравнивать только при одинаковых флагах оценки. По умолчанию оценка BF16, продолжение текста, greedy, максимум 16 токенов. Флаги --chat и --quant4 меняют условия. Консольный запуск по умолчанию NF4, при наличии адаптера включает разметку диалога. Базовая модель не прошла инструкционную настройку.

## Воспроизведение с сетью

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --only-binary=:all: torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install --only-binary=:all: -r requirements.txt
& $py security/fetch.py
& $py security/deps.py
```

Манифест security/base.json зафиксирован при инициализации. fetch сверяет SHA-256, при изменении master остановится. deps запрашивает публичные карточки PyPI по именам и версиям пакетов выделенной среды. Для CUDA-сборок проверяет номер релиза без суффикса. Не запускать на окружении с закрытыми пакетами.

## Данные

Только при создании примеров с нуля выполнить `& $py -m training.data --seed`. Команда перезаписывает одноимённые синтетические файлы. Обычная подготовка пересобирает processed из raw/*.jsonl. Каждая строка UTF-8 содержит один обмен репликами, например

```json
{"kind":"identity","q":"Как тебя зовут?","a":"Я Kerlen."}
{"kind":"document","q":"Прочти номер.","a":"K29","file":"datasets/raw/doc.png"}
```

Допустимы dialog, identity, terms, document, image, video, structured, tool, logic, invalid, security, logistics. Для tool и structured ответ содержит сериализованный объект JSON. Инструменты не исполняются. Для медиа нужен локальный путь внутри datasets. Группу связанных примеров можно маркировать полем group. При совпадении вопроса, файла или группы берётся только первый пример, приоритет у datasets/eval. Перефразирования и повторное кодирование медиа требуют отдельной проверки. Для целевого SFT допускается --data datasets/raw/identity.jsonl, после этого требуется заново определить независимый тест вне этого файла.

## Настройки

Скопируйте configs/smoke.json и передайте --config. quant4=false включает LoRA без квантизации. language управляет targets языковых слоёв, vision и projector включают линейные слои энкодера и merger соответственно. Все три переключателя относятся к адаптерам. Для обучения только визуальной части используйте набор с медиа в каждом шаге. rank, alpha, dropout задают LoRA. accum задаёт количество микробатчей по одному примеру, lr постоянна. save_every задаёт интервал в шагах. Лимит context учитывает визуальные токены и ответ. Слишком длинные примеры отклоняются. pixels задаёт бюджет площади изображения, для видео общий бюджет зависит от frames. Выбор кадров равномерный. Декодирование исходных файлов требует памяти на CPU. Используйте доверенные локальные файлы.

Загружайте state.pt только из собственных запусков. Адаптер хранится в safetensors. При возобновлении сохраняйте конфигурацию, исходные медиа и порядок строк неизменными. Не распространяйте адаптер как оригинальные веса Qwen. При передаче производных материалов приложите оригинальную LICENSE, уведомления и описание изменений DK Works.


Для проверки окружения выполните `& $py -m security.preflight`. Для записи сетевых наблюдений замените `-m` в команде запуска на `security/monitor.py`. Отдельный короткий тест всех трёх групп выполняется командой `& $py -m training.run --run demo_full --config configs/lora.json --steps 1`.
