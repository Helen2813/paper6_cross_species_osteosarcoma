# Paper 6 — R04 INNER + SOURCE DIAGNOSTICS

Сейчас архив нужно только сохранить. Не запускайте его в затронутом окружении Mac. Новая версия не является разрешением на научные fits.

Добавлены `p6_clinical_inner_source_candidate.py` и `test_p6_clinical_inner_source_r04.py`; предыдущие файлы R03 не изменены. Полный отчёт — `R04_IMPLEMENTATION_REPORT.md`. `R04_TECHNICAL_RECEIPT.json` фиксирует среду, родительский архив и результаты.

В доверенной среде с утверждёнными версиями зависимостей после отдельной проверки безопасности выполните из распакованного каталога:

```bash
sha256sum -c R04_SHA256SUMS.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_p6_clinical_r06 test_p6_clinical_r06_eval test_p6_clinical_generalization_r03 test_p6_clinical_inner_source_r04
```

На macOS вместо sha256sum можно использовать `shasum -a 256 -c R04_SHA256SUMS.txt`. Тесты искусственные, не требуют доступа к клиническим данным или R. В проверенной здесь Linux-среде 119 PASS, 3 SKIP/HOLD (scikit-survival 0.23.1 отсутствует). Для научного запуска нужны также реальные референсные проверки, повторный прогон на рабочей среде, утверждённые данные и протокол, единый runner, численная поддержка и отдельный freeze.

Не пересылайте индивидуальные данные, реальные диагностические prediction sidecars или пациентские ID. Будущий review ZIP должен содержать агрегаты и хеши, а не индивидуальные записи. Все исторические и дополнительные направления Paper 6 сохраняются.
