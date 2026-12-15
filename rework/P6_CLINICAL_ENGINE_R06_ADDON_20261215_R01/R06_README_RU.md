# Paper 6 — R06: runner и checkpoints (технический кандидат)

Сохрани архив. Пока не запускать на Mac в непроверенной среде. Все файлы R05 неизменны. R06 добавляет runner, десять тестов, реальный частичный синтетический прогон PAN1/R2 (2 блока из 250), отчёт и контрольные суммы. Реальных пациентов и клинических метрик нет. `R06_TECHNICAL_RECEIPT.json` и `R06_IMPLEMENTATION_REPORT.md` — точный статус. Проверены 129/132 тестов, 3 reference tests HOLD.

В доверенной среде из распакованного полного архива:

```
shasum -a 256 -c R06_SHA256SUMS.txt
P6_R06_SYNTHETIC_PILOT="$PWD/R06_PILOT_PAN1_R2" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m unittest discover -v -p 'test_p6_clinical*.py'
```

Новый, отдельный синтетический прогон (не scientific clinical runner):

```
python p6_clinical_full_synthetic_runner_r06.py --target PAN1 --regime R2 --output NEW_R06_PAN1_R2 --max-new-blocks 1
```

Повтор той же команды на том же проверенном окружении возобновляет работу на следующем блоке. Без ограничения `--max-new-blocks` запланирован полный roster из 250 блоков. Для проверки `--phase verify` (убрать `--max-new-blocks`). Для `--phase evaluate` нужен полный master lock и его независимый SHA-256 (`--expected-lock-sha256 ...`), плюс официальный sksurv 0.23.1; частичный запуск не допускается к метрикам. Не использовать уже заархивированную fixture как новый output. В случае технической ошибки сохранять отчёт, ничего не удалять и не менять freeze. Пока scientific evaluation HOLD. Полная регрессия выполнена на Linux, не на Mac.

Для GitHub использовать отдельное R06-дополнение, не перезаписывающее R05. Сами большие реальные научные результаты хранятся отдельно; этот архив содержит только синтетические доказательства.
