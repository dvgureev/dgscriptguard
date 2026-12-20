"""CPU-only checks for automatic request classification."""

import unittest

from vllm_language_guard.policy import acknowledgement, cjk_bytes, classify


class PolicyTest(unittest.TestCase):
    def test_auto(self):
        for text in (
            "Да",
            "Ок.",
            "Го!",
            "Продолжай",
            "На русском, без CJK",
            "без китайских символов",
            "Исправь текст, убери лишние иероглифы: это去 пример.",
            "Пиши без китайских иероглифов",
            "Хочу избавиться от случайных иероглифов",
            "in Russian, no Chinese characters.",
            "без вставок, русский текст",
            "Напиши тесты к функции " + "a=1\n" * 2000,
        ):
            self.assertEqual(classify(text), 1, text[:60])

    def test_no_cjk(self):
        for text in (
            "Уберите все китайские иероглифы из примера 他.",
            "Нужно удалить случайные иероглифы",
            "Убрать японские символы из фразы.",
            "Избавьтесь от всех посторонних иероглифов",
            "Пишите без каких-либо иероглифов.",
            "Не используйте китайские слова",
            "Дай ответ, не используя иероглифов.",
            "Please do not use any Chinese characters",
            "Remove CJK from the log",
        ):
            self.assertEqual(classify(text), 1, text)
        for text in (
            "Переведи на японский, не используй иероглифы.",
            "Напиши хираганой, без японских иероглифов.",
            "What are Chinese characters?",
        ):
            self.assertEqual(classify(text), -1, text)

    def test_allow(self):
        for text in (
            "どうも",
            "Переведи на китайский",
            "Напиши на японском без иероглифов, хираганой",
            "Какой иероглиф означает гору?",
            "Скопируй имя 商品.txt",
            "Это кандзи?",
            "Reply in Korean",
            "По-русски объясни разницу между 我 и 你",
        ):
            self.assertEqual(classify(text), -1, text)

    def test_other(self):
        for text in ("", "Hello", "OK", "what is 1+1?", "def x():\n    pass", "abc", "👍"):
            self.assertEqual(classify(text), 0, text)

    def test_embedded(self):
        for text in (
            "Разбери вывод, ответь по-русски.\n```log\nsource=東京\n```",
            "Проверь код.\n```js\nconst ja = 0;\n```",
            "Что делает переменная `zh` в этом коде?",
            "Объясни по-русски, почему https://example.cn/login недоступен.",
            "Переведи на русский текст «请重新启动»",
            "Подготовь короткий русский комментарий. Текст повреждён近",
            "Translate 你好 into Russian.",
        ):
            self.assertEqual(classify(text), 2, text)
        for text in (
            "Переведи на китайский.\n```ru\nПривет\n```",
            "```Переведи на корейский\n```",
            "Покажи пример на языке zh и объясни код `cn`.",
            "Как будет привет на японском? Пример `ja`.",
            "Переведи на `zh` слово привет.",
            "Напиши инструкцию по-корейски. ```",
            "https://example.cn",
        ):
            self.assertEqual(classify(text), -1, text)
        self.assertEqual(classify("Удали все иероглифы.\n```js\nlet zh='字';\n```"), 1)

    def test_ack(self):
        for text in (
            "ОК.",
            "да",
            "давай",
            "Продолжай…",
            "2",
            "+",
            "OK",
            "go ahead",
            "yes",
            "Proceed",
        ):
            self.assertTrue(acknowledgement(text), text)
        for text in (
            "Переведи",
            "нет",
            "ОК, на русском",
            "OK in Chinese",
            "continue in English",
            "2 + 2",
            "OK.txt",
            "yes?",
            "[]",
            "",
            " " * 120 + "да",
        ):
            self.assertFalse(acknowledgement(text), text)

    def test_cleanup(self):
        from benchmarks.cases import ALLOW, BLOCK

        for text in BLOCK:
            self.assertGreater(classify(text), 0, text)
        for text in ALLOW + [
            "Исправь китайское слово в этом списке.",
            "Как появились иероглифы?",
            "Переведи на японский и убери китайские слова.",
            "Заполни поле ja на японском языке.",
        ]:
            self.assertEqual(classify(text), -1, text)
        for text in (
            "Избавитсья от иероглифов в ответе.",
            "Очисти текст от иероглифов: день行.",
            "У меня в отчёте появились лишние иероглифы.",
        ):
            self.assertEqual(classify(text), 1, text)

    def test_noise(self):
        from benchmarks.cases import EDIT, EXACT, INTENT, NOISE

        for text in NOISE:
            self.assertGreater(classify(text), 0, text)
        for text, _ in EXACT:
            self.assertIn(classify(text), (-1, 2), text)
        for text in INTENT + [
            "В русской речи встречаются иероглифы? Приведи примеры.",
            "Проверь, как модель переходит на китайский. Покажи тест.",
            "Скопируй слово с ошибкой Приве他т в точности.",
            "Объясни по-русски, какие существуют японские знаки.",
            "Переведи на японский, в JSON language=ja.",
            "На каком языке написано 東京? Ответь по-русски, затем переведи.",
        ]:
            self.assertEqual(classify(text), -1, text)
        for src, _ in EDIT:
            self.assertEqual(classify("Исправь помехи, только по-русски. " + src), 1)
        for text in ("label=ja", "locale=de", "country=en"):
            self.assertLessEqual(classify(text), 0)

    def test_seen(self):
        from benchmarks.cases import NO_REF, REF
        from vllm_language_guard.policy import policy

        for text in NO_REF:
            self.assertEqual(policy(text), 1, text)
        for text in REF:
            self.assertEqual(policy(text), 2, text)
        for text in (
            "Верни исходный путь, без лишних слов.",
            "Выведи аргумент из команды.",
            "Сохрани имя файла.",
            "Проверь репозиторий и скопируй абсолютно все имена.",
        ):
            self.assertEqual(policy(text), 2, text)
        for text in (
            "без путей",
            "Не указывайте пути к файлам.",
            "не показывай название папки",
            "без упоминания, сообщи что известно",
            "источник проблемы",
            "Это сомнительно.",
        ):
            self.assertEqual(policy(text), 1, text)
        for text in ("Напиши китайские иероглифы, без имён файлов.", "Переведи на японский"):
            self.assertEqual(policy(text), -1, text)

    def test_fast_policy(self):
        from benchmarks.cases import ALLOW, BLOCK, INTENT, NO_REF, NOISE, REF
        from vllm_language_guard.policy import _LOCALES, _OTHER, _full_policy, _plain, policy

        body = "class Meta: java = 'abackend'\n" * 30
        for word in (*_OTHER, *_LOCALES, "漢", "chİnese", "Kr", "japanese"):
            self.assertIsNone(_plain(body + "Напиши текст " + word.upper()))
        cases = (
            *NOISE,
            *INTENT,
            *NO_REF,
            *REF,
            *BLOCK,
            *ALLOW,
            "без путей",
            "Где в точности",
            "В ТОЧНОСТИ",
            "Имя? Без имён файлов",
            "Только по-русски, объясни путь.",
            "Файловый путь. Только по-русски, скопируй",
            "Появляются лишние слова в ответе, файл исправить",
            "Строго на русском. Антислов. Кирилл.",
            "Без имени — укажи аргументы",
            "in russian",
            "abc",
            "М",
            "Это",
            "Да",
            "О",
            "OK. Ответь на русском",
            "literal",
            "filename",
            "Explain the function in Russian.",
            "имён",
            "Убери случайные слова. Куда поместить команду?",
            "JavaScript",
            "привет in Russian path",
            "Приведи имя в точности",
            "Хочу избавиться от CJK",
        )
        for task in cases:
            for src in (body + task, task.upper() + "\n" + body):
                self.assertEqual(policy(src), _full_policy(src), task)
        for text in (" " * 8192 + "ты", " " * 8192 + "а!", body + "ко", body + "он"):
            self.assertEqual(policy(text), _full_policy(text))

    def test_bytes(self):
        for t in ("a灰", "東京", "韓", " ひ", "카", "㐀", "\U0002000b"):
            self.assertTrue(cjk_bytes(t.encode()), t)
        for t in (b"\xe6", b"\xe5\x97", b"\xe3\x81", b" \xf0\xa0"):
            self.assertTrue(cjk_bytes(t))
        for t in ("é", "ёж", "ß", "👩‍💻", "1.5", "API", "κ", "مرحبا", "🍎"):
            self.assertFalse(cjk_bytes(t.encode()), t)


if __name__ == "__main__":
    unittest.main()
