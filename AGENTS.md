# AGENTS.md

Краткая карта архитектуры, контрактов и проверок репозитория `ai-kit` (Python >= 3.11, без runtime-зависимостей, только stdlib).

## Карта слоёв (`commands/` -> `core/`)

Точки входа CLI (`src/ai_kit/commands/`) остаются тонкими и делегируют логику в `src/ai_kit/core/`:

- `commands/apply.py` (`ai-apply`) -> `core/{clipboard,config,contracts,git_repo,patcher,undo,watcher}` *(временное исключение: `ai_kit.commands.apply -> ai_kit.commands.diff`)*
- `commands/ctx.py` (`ai-ctx`) -> `core/{android,cli_io,config,contracts,ctx_builder,ctx_deps,git_repo,packer,secrets,stack,task_plan}`
- `commands/diff.py` (`ai-diff`) -> `core/{android,cli_io,clipboard,config,contracts,diff_enrich,git_repo,secrets,stack}`
- `commands/fix.py` (`ai-fix`) -> `core/{android,cli_io,clipboard,config,contracts,git_repo,packer,secrets,stack,trace_parser}`
- `commands/gradle.py` (`ai-gradle`) -> `core/{android,config,gradle_runner}`
- `commands/test.py` (`ai-test`) -> `core/{android,cli_io,config,contracts,git_repo,packer,secrets,stack,test_context}`

Модули `src/ai_kit/core/`:

- Инфраструктура и I/O: `android`, `cli_io`, `clipboard`, `config`, `git_repo`, `stack`, `toolchains`
- Протоколы и безопасность: `contracts`, `secrets`, `packer`, `signatures`, `request`
- Логика команд: `ctx_builder`, `ctx_deps`, `diff_enrich`, `gradle_runner`, `patcher`, `task_plan`, `test_context`, `trace_parser`, `undo`, `verify_output`, `watcher`

Тесты расположены в `tests/test_*.py` и зеркалят модули `commands/` и `core/`.

## Архитектурные контракты и правила

- **Слои (`import-linter`):**
  - `ai_kit.core` не должен импортировать `ai_kit.commands`.
  - Модули `ai_kit.commands.*` независимы друг от друга; единственное временное исключение в `pyproject.toml` — `ai_kit.commands.apply -> ai_kit.commands.diff` (до выноса общего diff-хелпера).
- **Зависимости (`deptry`):** runtime-код использует только stdlib; инструменты разработки объявляются в `[project.optional-dependencies].dev` (`pytest`, `ruff`, `mypy`) и перечислены в `[tool.deptry.per_rule_ignores].DEP002`.
- **Типы и стиль:** `from __future__ import annotations`, union через `|`, строгие аннотации параметров/возвратов (`mypy`), `ruff` (`line-length = 100`, `target-version = "py311"`), когнитивная сложность `complexipy <= 15`.
- **Инварианты CLI и безопасности:**
  - Сохранять совместимость публичных CLI-флагов, формата вывода и exit-кодов.
  - Прогонять выводимые payload'ы и ответы `REQUEST` через `check_secrets` (exit `2`, обход только `--allow-secrets`).
  - Сохранять `[sha:]`-проверку, атомарность патчей, запрет `WRITE:` поверх существующих файлов вне `.ai/` без `--force-write` и отказ от смешанных `REQUEST` + `FILE:`/`WRITE:`.
  - Ограничивать `REQUEST` и чтение файлов корнем репозитория без симлинков; `TEST:` разрешать только с `--allow-test`.
  - Поддерживать авто-`stdout` при пайпах и `AI_AGENT=1`.

## Команды проверки

Единая команда верификации задана в `.ai/config.toml` (`verify_cmd`):

```bash
pytest -q --tb=short
ruff check .
mypy src/ai_kit
lint-imports
deptry .
complexipy src/ai_kit --max-complexity-allowed 15
pyscn check --max-complexity 15 src/ai_kit
```
