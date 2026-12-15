# Paper 6 — 06C environment recovery R02 (reference only)

Статус: PASS_FREEZE_BINDING_HOLD_SECURITY_AND_HOST.

Это архив справочных данных, а не установщик и не разрешение на запуск. Оригинальный FREEZE не изменён. Все сведения об окружении извлечены из него. R-список содержит только восемь зафиксированных пакетов, а не полную транзитивную зависимость.

Python 3.12 — кандидат для согласованной миграции; `*_CANDIDATE_CORE_PINS.txt` — научные версии для проверки совместимости, не готовый безопасный lockfile. Нужны выбранная доверенная платформа, проверка актуальных уязвимостей, полное разрешение зависимостей и independently verified SHA-256 дистрибутивов. Не устанавливать автоматически. Не переносить старые venv, R-библиотеки, бинарные файлы или исполняемые кеши. Не обходить XProtect и не запускать заблокированный компонент. Решение о безопасной среде принимает IT/ответственный за безопасность.

48 строк REPLAY_ROSTER.tsv точно совпадают с R01; 144 записи REPLAY_REFERENCE_HASHES.json извлечены из предыдущего аудита. Это только хеши, не прогнозы и не метрики. Не считать их выполненными replay. Для реального сравнения потребуются проверенные исходные артефакты (SEED_REGISTRY, BOOTSTRAP_PLAN, необходимые 06B/06C receipts and arrays, source and vendor provenance); перенос и загрузка разрешаются после проверки безопасности. Сохранить original failure statuses. Не ослаблять exact-replay guard. При несовместимости — отдельная регистрация полного rerun; не объединять несовместимые результаты.

На доверенной/проверенной машине (Mac/Linux/WSL) сообщить результат: `uname -srm`; `command -v python3.12`; `command -v Rscript`. Пока не выполнять исследовательский код. Если текущий Mac ещё не проверен, команды на нём не нужны. При отсутствии доверенной машины остаётся HOLD.

Документация: https://devguide.python.org/versions/ ; https://numpy.org/devdocs/release/2.0.2-notes.html ; https://docs.scipy.org/doc/scipy-1.15.0/dev/toolchain.html ; https://pytorch.org/get-started/previous-versions/ ; https://scikit-survival.readthedocs.io/en/v0.23.1/install.html ; https://pip.pypa.io/en/stable/topics/secure-installs/ . Совместимость по документации не является проверкой доступности всех бинарных пакетов или безопасности конкретной версии.
