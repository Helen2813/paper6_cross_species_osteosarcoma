# Paper 6 — клинический движок r06, R02: evaluator и P3

**Статус:** `PASS_SYNTHETIC_EVAL_AND_AGGREGATION_HOLD_OFFICIAL_REFERENCE_CLINICAL_FITS`.

R01 сохранён полностью. Новый пакет добавляет candidate prediction lock, evaluator, агрегацию P1–P4 и обе метрики вреда P3a/P3b. Он не замораживает r06, не запускает научные модели и не является проверкой безопасности Mac. На текущем Mac со старым security HOLD запускать пакет сейчас не требуется.

Основные новые файлы:

- `P6_06B_SIM_EVAL_CONTRACT_r01.py` — оригинальный код 06B, SHA совпадает с FREEZE; не изменён.
- `p6_clinical_prediction_lock_candidate.py` — проверяемая публикация прогнозов и отсутствующих задач с привязкой к плану и хешам; не production runner.
- `p6_clinical_eval_candidate.py` — обязательный официальный Uno C (sksurv 0.23.1), сверка с оригинальной формулой, общий tau, три IPCW схемы, проверка масштаба calibration slope. Без требуемой библиотеки нет оценки.
- `p6_clinical_aggregate_candidate.py` — P1/P2/P3a/P3b/P4, строгая и частичная поддержка, явные пропуски и границы, номинальное правило направлений.
- `p6_06b_gate_support_audit.py` — проверка исторического архива 06B и подсчёт разрешений с доступной парной utility; реальный архив ещё нужен.
- `test_p6_clinical_r06_eval.py`, `R02_INITIAL_TEST_LOG.txt`, `R02_R01_REGRESSION_LOG.txt`, `R02_TECHNICAL_RECEIPT.json`, `R02_ENVIRONMENT_RECEIPT.json` — технические доказательства.
- `P6_PROTOCOL_06B_CLIN_P3_SUPPORT_DECISION_NOTE_DRAFT_r01.md` — проект уточнения, исходный P3 не заменён.

В Linux уже пройдены все 45 прежних тестов и 35 новых; один reference test пропущен, поскольку scikit-survival 0.23.1 отсутствует. Тесты с mock reference проверяют маршрутизацию, а не совпадение с настоящей библиотекой. В будущей доверенной рабочей среде нужно повторить `python test_p6_clinical_r06.py` и `python test_p6_clinical_r06_eval.py`, причём пропущенный reference test должен пройти. Не устанавливать пакеты и не обходить XProtect ради этих тестов.

Следующее действие: найти и передать `P6_06B_SIM_SCIENTIFIC_EVAL_RECOVERY_wcunl9nf_review.zip`. Оригинальный SHA-256: `73a4e75f12e31bf60b285ce73db626a3267f47cd3bec1c59353de5e9ec6ac097`. Этот файл уже был привязан к 06C. Можно передать только его, без всех 9000 массивов прогнозов и исходных данных пациентов. Аудитор может быть вызван на доверенной машине с двумя аргументами: путь к архиву и `--output` с новым путём JSON; результаты содержат только счётчики и происхождение. Не требуется запускать его на Mac сейчас: проверку можно выполнить здесь после получения архива. Если настоящий ZIP отличается от замороженного хеша, сохраняем HOLD, а не заменяем доказательство.

Дальше: реальные MetaGx crosswalk, фиксация списка источников/целей и технических критериев, production data/identity adapter, полный реестр, checkpoint scheduler, evaluation receipt, generalization gap и остальные diagnostics, проверка официальной метрики, и только затем scientific freeze. Все ранее запланированные направления сохранены.
