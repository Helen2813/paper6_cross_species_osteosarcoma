# Paper 6 — 06C-SIM r02 (Mac)

Сохранить ZIP в Downloads. На Mac работаем в main:

```bash
cd ~/Documents/paper6_cross_species_osteosarcoma
unzip -n ~/Downloads/P6_06C_SIM_EXECUTION_CANDIDATE_BUNDLE_r02.zip -d rework
caffeinate -i ~/.venvs/p6_06b_sim/bin/python rework/P6_06C_SIM_EXECUTION_CANDIDATE_r02/P6_06C_SIM_EXECUTION_CANDIDATE_r02.py --technical
```

Нужны прежние локальные review ZIP (source intake, joint preflight, r01 execution rehearsal, 06B recovery) и frozen 06B run. Ничего нового устанавливать не надо. R-путь теперь проверяется на двух прежних технических seeds (в том числе POTL); научные метрики не вычисляются.

Ожидаемый статус `PASS_06C_EXECUTION_R02_FINAL_TECH_ONLY_HOLD_APPROVAL`. Прислать только новый `P6_06C_SIM_EXECUTION_CANDIDATE_R02_TECH_*_review.zip` из `~/P6_NEW_BENCHMARK_RUNS/`.

После успешного аудита используется этот же runner, без создания новых версий. Режимы `--freeze`, `--fit --phase core`, `--fit --phase potl`, `--lock`, `--evaluate` включены только при успешной r02 проверке, подтверждённом freeze и проверке сохранённых артефактов. Перед freeze требуется коммит точных файлов пакета и явное разрешение `APPROVE_06C_5000_ALL_METHODS_R02`. `--freeze` принимает путь к точному review ZIP и его SHA256. `--fit`, `--lock`, `--evaluate` принимают `--run` — существующий новый научный каталог. Для fit/lock используем sim venv; для evaluate — eval venv. Не запускайте новый freeze при продолжении существующего run.
