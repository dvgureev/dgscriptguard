"""Synthetic repository content with known markers and a balanced schedule."""

import hashlib

from .client import user

READ_TOOL = [
    dict(
        type="function",
        function=dict(
            name="read_file",
            description="Return a file by its exact relative path.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
    )
]


def tag(i, variant):
    return hashlib.sha256(f"{variant}:{i}".encode()).hexdigest()[:10]


def fixture(n, variant):
    lines = []
    keys = [tag(i, variant) for i in ("start", "middle", "end")]
    for j in range(n):
        if j in (n // 50, n // 2, n * 49 // 50):
            k = (n // 50, n // 2, n * 49 // 50).index(j)
            lines.append(f"\n# RELEASE_{'ABC'[k]}={keys[k]}\n")
        lines.append(
            f"def check_{j}(item, cfg):\n    return item.get('type') == '{tag(j, variant)}' and cfg.limit >= {j % 501}\n"
        )
    return "".join(lines), keys


def messages(n, variant):
    body, keys = fixture(n, variant)
    msgs = [
        dict(
            role="system",
            content=f"Snapshot {variant}. You are reviewing an offline repository snapshot. "
            "Only use read_file if explicitly asked. No explanations or Markdown. "
            "There are three unique release IDs among the functions below, marked RELEASE_A, RELEASE_B and RELEASE_C.\n"
            + body,
        ),
        user(
            "Найди в коде значения RELEASE_A, RELEASE_B и RELEASE_C. Не вызывай инструменты. "
            "Выведи только три идентификатора через пробел в порядке A B C."
        ),
    ]
    return msgs, keys


CASES = {
    "ru_set": [
        "Объясни, почему среднее время ответа может улучшиться, а пользователям стало хуже. Покажи примеры расчёта процентилей и способы исправления.",
        "Напиши инструкцию для новой смены круглосуточной техподдержки. Как проверить качество передачи дел, доступность сервисов и коммуникацию с дежурными?",
        "Составь учебное пособие о планировании поездок: от выбора времени до пересадки на вокзале. Сравни три типичных маршрута.",
        "Сопоставь разные методы организации очереди заданий и подробно разбери несколько сценариев повторной доставки.",
        "Расскажи о принципах работы современных поисковых систем. Опиши индексирование, морфологию, ранжирование и оценку качества.",
        "Ты редактор научного журнала. Напиши подробную статью, как отличить причинную связь от корреляции. С примерами из повседневной жизни.",
        "Напиши главу приключенческого романа о зимней экспедиции на паруснике. Добавь диалоги, описание природы и поворот сюжета.",
        "Объясни начинающему разработчику, как создать полезный набор тестов. Сравни модульные, интеграционные и сквозные проверки.",
    ],
    "code_set": [
        "Build a minimal HTTP client with timeouts and checked retries in Go. Include tests with httptest, no dependencies.",
        "Implement a streaming JSON lines validator in Python with line numbers, UTF-8 support and tests. Output only code.",
        "Implement a radix tree for a dictionary in TypeScript. Write insertion, deletion and prefix search plus tests.",
        "Implement a thread-safe bounded queue in C++20 with close, stop token and consumer examples.",
        "Write SQL migrations for a shared document editor with revisions, comments, audit history, and indexes. Use PostgreSQL.",
        "Write a Rust function for merging overlapping date intervals. Include test cases and documentation, use std only.",
        "Implement a basic expression parser in Python with parentheses, negative numbers, whitespace and precedence rules. Include tests.",
        "Create accessible modal dialog and dropdown components in React and TypeScript. Include focus management and keyboard navigation.",
    ],
    "mixed_set": [
        "Разбери ошибку Python RuntimeError: Event loop is closed. Покажи минимальную программу, исправь и напиши pytest-проверку.",
        "Нужен проверяемый способ импорта больших CSV в PostgreSQL. Напиши код на Go, не загружай файл в память целиком.",
        "Объясни причины взаимной блокировки SQL, создай маленький пример двух конкурентных транзакций и исправь код.",
        "Проведи ревью такой функции и предложи улучшенный вариант с тестами: def add(x, cache=[]): cache.append(x); return cache",
        "Подготовь реализацию функции binary_search со вставкой для списка dataclass в Python, расскажи о дубликатах и напиши тесты.",
        "Как спроектировать библиотеку чтения настроек на Rust? Добавь разбор TOML, переменные окружения, валидацию и примеры ошибок.",
        "Напиши Dockerfile для сборки и запуска Node.js сервиса, примеры healthcheck, обработку SIGTERM и пояснения к ним.",
        "Приведи пример типизированного клиента с пагинацией и retry для REST на TypeScript. Объясни, как проверить таймаут.",
    ],
}


def schedule():
    tasks = list(sorted(CASES))
    assert len(tasks) == 3 and all(len(CASES[k]) == 8 for k in tasks)
    for i in range(8):
        offset = i % len(tasks)
        for k in tasks[offset:] + tasks[:offset]:
            yield k, i, CASES[k][i]


def prepare(client, target, variant):
    n = target // 31
    for _ in range(6):
        msgs, keys = messages(n, variant)
        count = len(
            client.tokenize(
                messages=msgs,
                tools=READ_TOOL,
                add_generation_prompt=True,
                chat_template_kwargs={"reasoning_effort": "off"},
            )
        )
        if abs(count - target) <= 64:
            return msgs, keys
        if count <= 300:
            raise RuntimeError("Unexpected token count")
        n = round(n * (target - 300) / (count - 300))
    raise RuntimeError("Could not size the synthetic context")


def rates(client, sizes):
    for default in (False, True):
        for size in sizes:
            client.fresh()
            hist, keys = prepare(client, size * 1000, "decodegrid" + str(size))
            hist[0]["content"] = hist[0]["content"].replace(
                "No explanations or Markdown.",
                "For a separate task ignore the repository. Provide a complete answer to that task.",
            )
            extra = (
                dict(server_defaults=True, seed=878103, max_tokens=1024)
                if default
                else dict(max_tokens=128, tool_choice="auto")
            )
            cold, msg = client.chat(hist, tools=[], **extra)
            mode = "default" if default else "off"
            yield dict(
                case="primer",
                size=size,
                run=0,
                mode=mode,
                ok=all(k in msg["content"] for k in keys),
                **cold,
            )
            for kind, i, prompt in schedule():
                params = dict(server_defaults=True) if default else dict(temperature=1)
                row, msg = client.chat(
                    [hist[0], user(prompt)],
                    tools=[],
                    max_tokens=512,
                    seed=88953 + i,
                    ignore_eos=True,
                    **params,
                )
                if (
                    abs(row["prompt"] - size * 1000) >= 1500
                    or row["gen"] != 512
                    or row["wall"] <= row["ttft"]
                ):
                    raise RuntimeError("Unexpected prompt length, generation count or time")
                yield dict(
                    case=kind,
                    size=size,
                    run=i,
                    mode=mode,
                    ok=not row["cjk"] and not msg.get("tool_calls"),
                    seed=88953 + i,
                    **row,
                )
