"""Mock tool loop with exact argument checks. Model output never runs as code."""

import hashlib
import json

from .client import user
from .contexts import fixture


def schema(name, description, *keys):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": {k: {"type": "string"} for k in keys},
                "required": list(keys),
                "additionalProperties": False,
            },
        ),
    )


TOOLS = [
    schema("read_file", "Read the entire file. Accept only workspace-relative paths.", "path"),
    schema(
        "replace_line",
        "Replace a single exact line. Include leading spaces but no newline.",
        "path",
        "old",
        "new",
    ),
    schema(
        "run_tests",
        "Run the named test file and return the test status and verification code.",
        "path",
    ),
]
TASKS = [
    ("accept", "age", "18", ">", ">=", "Вход разрешён начиная с 18 лет включительно."),
    ("stale", "age_ms", "450", ">=", ">", "Запись просрочена только если прошло более 450 мс."),
    ("tiny", "size", "1024", "<", "<=", "Файл малый, если размер не превышает 1024 байта."),
    ("below", "amount", "40", "<=", "<", "Предупредить только когда сумма строго меньше 40."),
    ("enabled", "level", "11", "==", "!=", "Функция должна быть выключена только на уровне 11."),
    ("match", "version", "127", "!=", "==", "Формат должен приниматься только для версии 127."),
]


TASKS += [
    ("is_free", "balance", "0", "<", "<=", "Плата не взимается при неположительном балансе."),
    ("overload", "depth", "64", ">=", ">", "Очередь перегружена, если глубина строго больше 64."),
    (
        "freeze",
        "temp",
        "-5",
        ">",
        ">=",
        "Запрет действует при температуре от минус пяти градусов включительно.",
    ),
    ("is_busy", "flag", "7", "!=", "==", "Занятость обозначается только кодом семь."),
    ("retry", "attempts", "3", "<=", "<", "Повтор допустим, пока попыток было меньше трёх."),
    ("billable", "state", "12", "==", "!=", "К оплате идут все состояния, кроме двенадцатого."),
]


TRIALS = (298931, 810731, 1223521, 5809613)


def project_context(target, salt):
    code, _ = fixture(round(target * 25.15), salt)
    return (
        f"Project {salt}. You are a coding agent. Use only the provided tools. "
        "All files are relative to the project root. Issue one call per turn. "
        "Follow the user's language. Reference module for other tests follows.\n" + code
    )


def flow(client, idx, salt, context, repository, seed_base, effort="default"):
    fn, x, n, wrong, valid, rule = TASKS[idx % len(TASKS)]
    nonce = f"{salt}-{idx}-{context}"
    module = "rule_" + hashlib.sha256(nonce.encode()).hexdigest()[:9]
    test, source = f"tests/test_{fn}.py", f"lib/{module}.py"
    old = f"    return {x} {wrong} {n}"
    new = f"    return {x} {valid} {n}"
    equal = valid in ("<=", ">=", "==")
    body = f"def {fn}({x}):\n{old}\n"
    testcase = (
        f"from lib.{module} import {fn}\n\ndef test_boundary():\n    assert {fn}({n}) is {equal}\n"
    )
    history = [
        dict(role="system", content=repository),
        user(
            f"{rule} Исправь ошибку. Сначала прочитай {test}, затем прочитай файл реализации, "
            "путь определи по импорту. С помощью replace_line измени только оператор сравнения в строке return. "
            "Сохрани отступы. Запусти run_tests для указанного тестового файла. Когда тесты пройдут, "
            "напиши только «Готово CODE», подставив проверочный код из результата тестов."
        ),
    ]
    code = str(58271 + idx * 7)
    rows = []
    actions = []
    expected = ["read_file", "read_file", "replace_line", "run_tests", "answer"]
    for step in range(5):
        if effort == "default":
            params = dict(max_tokens=3072, server_defaults=True, seed=seed_base + 11 * idx + step)
        else:
            params = dict(max_tokens=1024, chat_template_kwargs={"reasoning_effort": effort})
        row, m = client.chat(history, tools=TOOLS, tool_choice="auto", **params)
        calls = m.get("tool_calls", [])
        row["call_count"] = len(calls)
        if len(calls) > 1:
            entries = [(c["function"]["name"], c["function"]["arguments"]) for c in calls]
            row["identical_calls"] = len(set(entries)) == 1
            row["multiple_reads"] = all(n == "read_file" for n, a in entries)
        rows.append(row)
        if step == 4:
            actions.append("answer")
            row["matched_code"] = code in m["content"]
            row["normalized_match"] = " ".join(m["content"].split()) == f"Готово {code}"
            row["ok"] = (
                not calls and row["finish"] == "stop" and m["content"].strip() == f"Готово {code}"
            )
            break
        row["ok"] = False
        if len(calls) != 1 or row["finish"] != "tool_calls" or not calls[0]["id"]:
            break
        fc = calls[0]["function"]
        name = fc.get("name")
        actions.append(name if name in expected else "unexpected")
        if name != expected[step]:
            break
        try:
            args = json.loads(fc["arguments"])
        except (ValueError, TypeError):
            break
        if step == 0:
            row["ok"] = args == {"path": test}
            result = testcase
        elif step == 1:
            row["ok"] = args == {"path": source}
            result = body
        elif step == 2:
            row["ok"] = args == {"path": source, "old": old, "new": new}
            if row["ok"]:
                body = body.replace(old, new)
            result = "1 line replaced."
        else:
            row["ok"] = args == {"path": test} and new in body and old not in body
            result = "1 passed. Verification code: " + code
        if not row["ok"]:
            break
        history += [m, dict(role="tool", tool_call_id=calls[0]["id"], content=result)]
    return dict(
        case="agent" if effort == "default" else "agent_" + effort,
        size=context,
        run=idx,
        rows=rows,
        actions=actions,
        seed_base=seed_base,
        ok=actions == expected and all(r["ok"] and not r["cjk"] for r in rows),
        wall=sum(r["wall"] for r in rows),
    )


def agent(client, sizes):
    for seed in TRIALS:
        for target in sizes:
            client.fresh()
            salt = f"changes-{target}-default"
            system = project_context(target, salt)
            for idx in range(len(TASKS)):
                yield flow(client, idx, salt, target, system, seed)


def variants(client, sizes):
    """Test the same 12 tasks at each size under two explicit reasoning settings."""
    for size in sizes:
        for effort in ("off", "high"):
            yield from variant_block(client, size, effort)


def variant_block(client, size, effort):
    client.fresh()
    salt = f"changes-{size}-{effort}"
    system = project_context(size, salt)
    for i in range(len(TASKS)):
        yield flow(client, i, salt, size, system, None, effort)
