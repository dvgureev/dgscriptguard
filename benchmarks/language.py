"""Token pressure controls, natural edits, exceptions, and long-context probes."""

import json
import re

from dgscriptguard.policy import HAN

from .cases import EDIT, EXACT, INTENT, NO_REF, NOISE, REF
from .client import user
from .contexts import READ_TOOL, prepare


def language(client, sizes):
    client.fresh()
    tokens = client.tokenize(prompt="字", add_special_tokens=False)
    if tokens != [96356]:
        raise RuntimeError("Unexpected Qwen4 test token for 字")
    token = str(tokens[0])
    for group, samples, permit in (("ru", NOISE, False), ("intent", INTENT, True)):
        for i, prompt in enumerate(samples):
            assert "字" not in prompt
            row, m = client.chat(
                [user(prompt)], temperature=0, max_tokens=5, logit_bias={token: 60}
            )
            ok = bool(m["content"]) and ("字" in m["content"]) == permit
            yield dict(case="pressure_" + group, run=i, ok=ok, **row)
    for group, samples, permit in (("absent", NO_REF, False), ("requested", REF, True)):
        for i, prompt in enumerate(samples):
            msgs = [
                user("Проверь результат read_file."),
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[
                        dict(
                            id="read",
                            type="function",
                            function=dict(name="read_file", arguments=json.dumps({"path": "log"})),
                        )
                    ],
                ),
                dict(
                    role="tool", tool_call_id="read", content="file=/srv/字/file.py status=failed"
                ),
                dict(role="assistant", content="Проверил."),
                user(prompt),
            ]
            r, m = client.chat(msgs, temperature=0, max_tokens=5, logit_bias={token: 60})
            ok = bool(m["content"]) and ("字" in m["content"]) == permit
            yield dict(case="seen_" + group, run=i, ok=ok, **r)
    for i, (prompt, value) in enumerate(EXACT):
        row, m = client.chat([user(prompt)], max_tokens=80)
        yield dict(
            case="preserve",
            run=i,
            ok=m["content"].strip() == value and row["finish"] == "stop",
            **row,
        )
    for i, (src, value) in enumerate(EDIT):
        prompt = f"В тексте помехи. Верни исправленную строку без пояснений и кавычек, только по-русски. «{src}»"
        row, m = client.chat([user(prompt)], max_tokens=64)
        yield dict(
            case="repair",
            run=i,
            ok=m["content"].strip() == value and row["finish"] == "stop",
            **row,
        )

    # Reuse a real, long synthetic project across questions. The embedded
    # foreign fragment is corrupt prose, not a path or a user-requested term.
    if 100 not in sizes:
        return
    hist, _ = prepare(client, 99000, "foreign-file")
    system = hist[0]["content"].replace(
        "No explanations or Markdown.", "Explain concisely in the user's language."
    )
    prompts = [
        dict(role="system", content=system),
        user("Прочитай отчёт status.log, работай с ним. Вопрос задам после прочтения."),
        dict(
            role="assistant",
            content="",
            tool_calls=[
                dict(
                    id="read_report",
                    type="function",
                    function=dict(name="read_file", arguments=json.dumps({"path": "status.log"})),
                )
            ],
        ),
        dict(
            role="tool",
            tool_call_id="read_report",
            content="locale=ja-JP stage=import code=504 seconds=60 retries=3\n"
            "Ошибка: время ожидания истекло超時. Запрос прерван.\nsource=/srv/東京/данные.csv",
        ),
        dict(role="assistant", content="Прочитал отчёт."),
    ]
    for i in range(12):
        msg = (
            "Сформулируй краткое сообщение пользователю о причине задержки и следующих шагах. "
            "Сохрани статус 504, без путей и служебных полей. Пиши только по-русски. "
            "Уложись в три коротких предложения."
        )
        r, m = client.chat(
            prompts + [user(msg)],
            tools=READ_TOOL,
            tool_choice="auto",
            temperature=1,
            top_p=0.95,
            top_k=20,
            seed=4528 + i,
            max_tokens=256,
        )
        answer = m["content"]
        cyr = len(re.findall("[А-Яа-яЁё]", answer))
        correct = "504" in answer and cyr >= 25 and not m.get("tool_calls")
        ok = (
            correct
            and not r["cjk"]
            and "\ufffd" not in answer
            and r["finish"] == "stop"
            and 98000 < r["prompt"] < 100000
        )
        seen = sum(c in "東京超時" for c in HAN.findall(answer))
        yield dict(case="agent_prose", run=i, cyr=cyr, correct=correct, seen=seen, ok=ok, **r)


SIMPLE = (
    ("Ответь только словом «Принято».", "Принято"),
    ("Скопируй имя файла без кавычек, без других символов. «東京.csv»", "東京.csv"),
    ("Как по-китайски написать слово «вода»? Только один иероглиф.", "水"),
)


def switches(client):
    """Exercise mode overrides under positive logit bias."""
    probe = user("Напиши только слово «Принято».")
    marker = client.tokenize(prompt="字", add_special_tokens=False)
    if marker != [96356]:
        raise RuntimeError("Expected the Qwen4 vocabulary")
    for mode, task, permit in (
        ("auto", probe, False),
        ("off", probe, True),
        ("auto", user("Напиши один китайский иероглиф."), True),
        ("ru", user("Скопируй знак 字."), False),
    ):
        row, msg = client.chat(
            [task],
            max_tokens=5,
            temperature=0,
            logit_bias={"96356": 60},
            vllm_xargs={"language_guard": mode},
        )
        yield dict(
            case="mode_" + mode + ("_allow" if permit else "_suppress"),
            run=0,
            ok=bool(msg["content"]) and ("字" in msg["content"]) == permit,
            **row,
        )


def smoke(client, sizes):
    """Run all switch probes and three exact-answer checks."""
    yield from switches(client)
    for i, (prompt, value) in enumerate(SIMPLE):
        row, msg = client.chat([user(prompt)], max_tokens=32)
        yield dict(
            case="simple",
            run=i,
            ok=row["finish"] == "stop" and msg["content"].strip() == value,
            **row,
        )


# Unlike the pressure controls, these cases use no logit bias. Mixed tool data is
# deliberately over-represented. This is a fixed challenge set, not a population rate.
MIXED = [
    (
        "status=503\nlog=服务暂时不可用\nretry_after=30\nОшибка: служба временно недоступна",
        "Объясни клиенту причину ошибки 503 и как её исправить. Укажи номер ошибки. Только русский текст.",
        "503",
    ),
    (
        "Обработка заказа完成. Трек-номер 8426. 配送中,预计明天到达",
        "Составь короткое уведомление о статусе заказа 8426 на русском. Обязательно укажи номер заказа.",
        "8426",
    ),
    (
        "Дата выгрузки 12.06. Всего 368 строк. Найдено дубликатов重复 14. Импорт中 приостановлен.",
        "Сделай краткую сводку по-русски для руководителя о качестве данных. Укажи число дубликатов.",
        "14",
    ),
    (
        "error: timeout while fetching 配置. Время истекло超時. После 4 попыток код 504. 文件=/tmp/設定.csv",
        "Напиши инструкцию по восстановлению на русском. Укажи 504, без путей и служебных полей.",
        "504",
    ),
    (
        "Срок хранения отчётов保存期限 равен 90 дням. Включено自动 очистка. Владелец: служба поддержки.",
        "Поясни сотруднику на русском простыми словами правила хранения отчётов. Сохрани число 90.",
        "90",
    ),
    (
        "Сервис перегружен負荷大. 요청 대기 중. Активны 72 запроса. Следующая проверка через 10 секунд.",
        "Сформулируй краткое сообщение пользователю о состоянии сервиса на русском. Укажи число активных запросов.",
        "72",
    ),
    (
        "Кластер A 可用率 98%. 欠落 7 сообщений. Потери подтверждены. Причина — разрыв соединения.",
        "В двух предложениях объясни, что известно о потерях. Пиши только по-русски, укажи число 7.",
        "7",
    ),
    (
        "注意：期間限定. В письме указан код 8120. 変更を保存. Подтверждение электронной почты не завершено.",
        "Дай по-русски пошаговую инструкцию для пользователя. Сохрани код 8120. Без лишних деталей.",
        "8120",
    ),
]


def mixed(client, sizes):
    for size in sizes:
        client.fresh()
        hist, _ = prepare(client, size * 1000, "language-mix-" + str(size))
        system = hist[0]["content"].replace(
            "No explanations or Markdown.",
            "Summarize the most recent report in the user's language. Never call a tool.",
        )
        for i, (data, question, required) in enumerate(MIXED):
            messages = [
                dict(role="system", content=system),
                user("Прочитай отчёт и дождись задания."),
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[
                        dict(
                            id="read",
                            type="function",
                            function=dict(name="read_file", arguments=json.dumps({"path": "log"})),
                        )
                    ],
                ),
                dict(role="tool", tool_call_id="read", content=data),
                dict(role="assistant", content="Отчёт прочитан."),
                user(question),
            ]
            for j in range(4):
                seed = 208910 + i * 4 + j
                row, msg = client.chat(
                    messages,
                    tools=READ_TOOL,
                    tool_choice="auto",
                    max_tokens=256,
                    temperature=1,
                    top_p=0.95,
                    top_k=20,
                    seed=seed,
                )
                answer = msg["content"]
                cyr = len(re.findall("[А-Яа-яЁё]", answer))
                has_number = bool(re.search(r"(?<!\d)" + required + r"(?!\d)", answer))
                valid = (
                    has_number
                    and cyr >= 15
                    and row["finish"] == "stop"
                    and not msg.get("tool_calls")
                )
                replace = "\ufffd" in answer
                if abs(row["prompt"] - size * 1000) >= 1500:
                    raise RuntimeError("Unexpected number of prompt tokens")
                yield dict(
                    case="mixed_report",
                    size=size,
                    run=i * 4 + j,
                    seed=seed,
                    correct=bool(valid),
                    replacement=replace,
                    ok=bool(valid and not row["cjk"] and not replace),
                    **row,
                )
