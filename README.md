# ai-kit

Персональный CLI-инструментарий для быстрой работы с LLM (в веб-чатах и агентских пайплайнах) в проектах на **Android / Kotlin** и **Python**.

Ключевая идея: автоматизировать рутину вокруг контекста, безопасности, логов и патчей — без привязки к конкретной IDE или API-ключу. Инструменты общаются с буфером обмена (или `stdout` при пайпах / `AI_AGENT=1`) и защищают от случайной утечки секретов.

---

## Возможности и команды

| Команда | Назначение |
| --- | --- |
| `ai-ctx` | Упаковка контекста репозитория через `repomix` (или встроенный markdown-форматер) с промптами под стек (`map`, `plan`, `code`, `test`, `audit`), `[sha:]` файлов и доками через `ctx7`. |
| `ai-diff` | Подготовка `git diff` для код-ревью, агента (`--agent`) или генерации Conventional Commit (`-c`) с обогащением: callers, тесты, SDK/Python-версия, `Intent` из ветки и `.ai/current-task.md`. |
| `ai-fix` | Разбор стектрейсов Android (`logcat`, JVM, ANR, `kotlinc`, `detekt`) и Python (`Traceback`, `pytest`, `ruff`, `mypy`): вырезает системные фреймы, сортирует файлы по root cause и упаковывает подозреваемых. |
| `ai-test` | Подготовка контекста для генерации unit-тестов: находит целевой исходник, существующий тест или эталон стиля, хелперы (`MainDispatcherRule` / `conftest.py`), стек и AST-сигнатуры прямых зависимостей. |
| `ai-apply` | Атомарное применение патчей `FILE: ... SEARCH/REPLACE` и `WRITE:` из буфера обмена или `stdin`. Поддерживает `--watch`, проверку `[sha:]`, 3 уровня матчинга (включая indent-agnostic) и `--verify`. |
| `ai-gradle` | Обёртка над `./gradlew`: скрывает шум, дедуплицирует ошибки `kotlinc`/`Dagger`/`detekt`, парсит свежие JUnit XML и ужимает стектрейсы до проектных фреймов. |

---

## Требования и установка

- **Python** >= 3.11
- **Git**

Опциональные внешние утилиты (подхватываются автоматически):
- [`repomix`](https://github.com/yamadashy/repomix) (`npm install -g repomix`) — для `--compress`, `--tree`, `--diff`, `--logs` в `ai-ctx`
- [`fzf`](https://github.com/junegunn/fzf) — интерактивный выбор файлов, если пути не переданы
- `betterleaks` или `gitleaks` — усиленная проверка секретов (при отсутствии работает встроенный regex-сканер)
- `ctx7` — подтягивание актуальной документации библиотек через `ai-ctx --doc`
- `ast-grep` (`sg`) — точный поиск Compose State-типов в `ai-diff`
- `adb` — автоматический съём крашей/ANR с устройства в `ai-fix`
- Буфер обмена: `wl-copy`/`wl-paste` (Wayland), `xclip`/`xsel` (X11), `pbcopy`/`pbpaste` (macOS), PowerShell (Windows/WSL)

### Установка

```bash
# Обычная установка в текущее окружение
pip install .

# Для разработки и доработки самого ai-kit
pip install -e ".[dev]"
```

---

## Быстрый старт (типовой цикл фичи)

### 1. Фоновый приёмник патчей

Запустите в отдельном терминале в корне целевого репозитория:

```bash
ai-apply --watch --verify
```

Теперь любой валидный блок `FILE:/SEARCH/REPLACE` или `WRITE:`, скопированный из чата с AI, применится автоматически с цветным diff и проверкой (`ai-gradle`/`gradlew` для Android или `pytest` + `ruff` для Python). Если проверка упадёт, `ai-apply` сам положит сжатый лог ошибки в буфер обмена.

### 2. Исследование и планирование (`ai-ctx`)

```bash
# Сжатая Tree-sitter карта модуля (без правок кода)
ai-ctx map app/src/main/kotlin/com/example/auth/

# Проектирование фичи -> после "save" в чате AI вернёт WRITE: .ai/current-task.md
ai-ctx plan app/src/main/kotlin/com/example/auth/ -t "Добавить биометрию при входе"

# Реализация с полными файлами, контрольными [sha:] и .ai/current-task.md
ai-ctx code app/src/main/kotlin/com/example/auth/LoginViewModel.kt
```

Полезные флаги `ai-ctx`:
- `--tree <путь>` — показать дерево токенов перед упаковкой
- `--compress` / `--full` — принудительно включить/выключить Tree-sitter сжатие
- `--doc <library>` — приложить документацию через `ctx7`
- `--diff` / `--logs [N]` — включить текущий diff или последние `N` коммитов
- `--init-prompts` — выгрузить встроенные промпты в `~/.ai/prompts/` для кастомизации

### 3. Генерация тестов (`ai-test`)

```bash
# Автовыбор изменённого в git diff файла
ai-test

# По имени класса, модуля или даже имени теста
ai-test LoginViewModel
ai-test test_apply --dry-list
ai-test secrets --sample tests/test_cli_io.py
```

### 4. Разбор крашей и ошибок сборки (`ai-fix`)

```bash
# Из буфера обмена (или автоматически из adb logcat, если буфер пуст)
ai-fix

# Напрямую с подключённого Android-устройства
ai-fix --logcat

# Из пайпа или файла
pytest -q 2>&1 | ai-fix
./gradlew testDebugUnitTest 2>&1 | ai-fix
ai-fix crash.log --trace-only
```

### 5. Сборка и тесты Android без шума (`ai-gradle`)

```bash
ai-gradle :app:testDebugUnitTest
ai-gradle ktlintCheck detekt --continue
ai-gradle --raw assembleDebug   # оригинальный вывод без фильтрации
```

### 6. Код-ревью и коммит (`ai-diff`)

```bash
# Ревью текущих изменений с обогащением контекста и подсказками линтера
ai-diff --lint -i "Оптимизация рекомпозиций в профиле"

# Только staged / компактный режим / якорь для AI-агента
ai-diff -s --compact
ai-diff --agent

# Генерация Conventional Commit message по staged-изменениям
git add -p
ai-diff -c
```

---

## Конфигурация

Настройки читаются из `~/.config/ai-kit/config.toml` и переопределяются проектным `.ai/config.toml`:

```toml
max_tokens = 24000
max_tokens_ctx = 28000
extra_packages = ["com.example.shared"]
extra_excludes = ["generated/**", "*.snapshot"]
verify_cmd = "pytest -q && ruff check ."
```

Переопределение системных промптов для `ai-ctx`:
- на уровне проекта: `.ai/prompts/{map,plan,code,test,audit}.md`
- глобально: `~/.ai/prompts/{map,plan,code,test,audit}.md`

Текущая задача (подхватывается `ai-ctx`, `ai-diff`, `ai-test`):
- `.ai/current-task.md`

---

## Безопасность и управление выводом

- **Проверка секретов:** `ai-ctx`, `ai-diff`, `ai-fix` и `ai-test` сканируют итоговый вывод (`betterleaks` -> `gitleaks` -> встроенный regex для AWS/GCP/GitHub/LLM/Slack/JWT/Private Key) и блокируют копирование с кодом возврата `2`. Для осознанного обхода используйте `--allow-secrets`.
- **Защита от перезаписи:** `WRITE:` в `ai-apply` запрещает перезаписывать существующие файлы вне `.ai/` без флага `--force-write`.
- **Контроль дрейфа:** заголовок `FILE: path [sha:xxxxxxxx]` гарантирует, что файл на диске не изменился с момента генерации промпта (обход: `--ignore-sha`).
- **Атомарность:** при ошибке хотя бы одного блока `ai-apply` не меняет ни один файл (частичное применение: `--partial`, предпросмотр: `--dry-run`).
- **Авто-stdout:** при перенаправлении вывода (`| ...`) или переменной окружения `AI_AGENT=1` команды автоматически пишут в `stdout` вместо буфера обмена (принудительно: `--stdout`).

---

## Разработка и тестирование

```bash
pytest -q
ruff check .
```

Вы можете дорабатывать сам `ai-kit` его же инструментами: `detect_stack()` определяет этот репозиторий по `pyproject.toml` как `python` и автоматически переключает промпты, обогащение, `ai-test` и `ai-apply --verify` на `pytest` + `ruff`.
