# Paper 6 — R03 diagnostic candidate (15 December 2026)

Архив содержит предыдущий R02 без изменения его исходников, дополнения R03, фактический аудит 06B и проект решения по P3. Старый `SHA256SUMS.txt` сохранён; полный новый манифест — `R03_SHA256SUMS.txt`.

Пока только сохранить. Не запускать в затронутом окружении Mac. Нет разрешения на клинические научные fits или возобновление 06C. Никакого доступа к новым 06C/клиническим метрикам не было.

## Новые результаты

- `P6_06B_GATE_SUPPORT_ACTUAL_R01.json`: фактический прогон неизменённого R02 extractor по оригинальному ZIP 06B.
- `P6_06B_GATE_HARM_ACTUAL_R01.json`, `.tsv`: результаты всех 18 ячеек, P3a/P3b, missingness bounds. Пересчёт из сохранённых метрик, не из raw risk arrays.
- `P6_PROTOCOL_06B_CLIN_P3_SUPPORT_ACTUAL_DECISION_DRAFT_r02.md`: предложение сохранить P3a и отдельно зафиксировать P3b, без изменения прежних основных гипотез и без ослабления критериев.
- `p6_06b_actual_harm_audit.py`: воспроизводимый read-only анализ зафиксированного архива, не научный fit.
- `p6_clinical_generalization_candidate.py`: дополнительный capture и append-only sidecar для apparent scores, training-only неотрицательного коэффициента Cox для ориентированного source score и evaluation-only apparent–outer Uno C gap; первоначальные прогнозы не меняются.
- `test_p6_clinical_generalization_r03.py`: новые искусственные тесты. Отдельный slope для перенесённого score только при конечном положительном коэффициенте; нулевой коэффициент, separation, отсутствие поддержки не заменяются произвольной оценкой. Исходные rank predictions остаются неизменными.

## Ограничения

17 новых тестов PASS, 1 SKIP (официальный scikit-survival 0.23.1 отсутствует). R02 evaluator suite: 35 PASS, 1 SKIP по той же причине. Повтор R01: 41 PASS до прерывания по лимиту времени; 4 не подтверждены повторно в этом прогоне. Исходный R01 receipt с 45 PASS сохранён. Смотри фактические логи. Mock/reference plumbing не является подтверждением численного совпадения с официальным sksurv. Две reference-dependent проверки остаются HOLD. Новые тесты выполнялись на Linux; не подтверждают безопасность или воспроизводимость Mac. До реального запуска повторить все тесты в утверждённой среде.

R03 является отдельным диагностическим модулем, не полностью интегрированным реальным runner. Capture рассчитан на успешные целиком fit/decision receipts; неполный fit может быть отмечен явным UNAVAILABLE; независимое сохранение диагностики частично доступных baseline при source failure ещё нужно реализовать. Sidecar привязан к полному supplied parent task plan, fit receipt и отдельно закреплённому digest, но сама полнота научного task plan и identity исходных матриц требуют отдельного проверенного execution manifest. Реальное отсутствие утечек не доказывается только тестами. Inner held-out predictions и selection-associated gap, source-only held-out QC, stability, абсолютные survival probabilities/IBS, количественная диагностика на реальных данных, клиническая eligibility и все scientific locks пока PENDING. Не сокращаем ни одно направление.

Для воспроизведения после разрешения безопасности: сначала `python -m unittest -v test_p6_clinical_r06 test_p6_clinical_r06_eval test_p6_clinical_generalization_r03` в утверждённом окружении. Для повторения read-only аудита: `python p6_06b_actual_harm_audit.py /path/to/original.zip --json NEW_REPORT.json --tsv NEW_REPORT.tsv` (новые файлы, без перезаписи). Не открывать новые клинические или 06C результаты до соответствующего lock.
