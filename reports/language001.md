# Kerlen · проверка пилота Language 001

Автокоррекция и поиск отключены. Обе версии отвечали на одинаковые вопросы с чистой историей между заданиями. Внутри задания история сохранялась.

| Проверка | Foundation | После QLoRA |
|---|---:|---:|
| Точные исправления RU | 3/6 | 3/6 |
| Точные исправления EN | 6/6 | 6/6 |
| Урок 3 (c0a65c48438b, 2476c13113f3) | 13/14 | 12/14 |
| Урок 4 (5558cc3af64b, 596ea1878f9a) | 12/14 | 12/14 |

Кандидат `models\kerlen\language001-2a10d2ac04a3\step-4`. Validation loss на 6 примерах снизился с 0.04294 до 0.03398. Четыре шага по четыре примера из 18. Оценка ChatGPT субъективна, строгая сверка строки может отклонять допустимые варианты. Выборка мала для вывода о росте качества.

## Новые фразы

| Эталон | До | После |
|---|---|---|
| Я не поеду туда сегодня. | Я не приеду туда сегодня. | Я не приеду туда сегодня. |
| Маш, я не смогу забрать посылку. | Маш, я не смогу забрать посылку. | Маш, я не смогу забрать посылку. |
| Почему ты не пишешь мне? | Почему ты не пишешь мне? | Почему ты не пишешь мне? |
| Мы будем дома через полчаса. | Мы будем дома через пол часа. | Мы будем дома через пол часа. |
| Ты уже купил билеты на завтра? | Ты уже купил билеты на завтра? | Ты уже купил билеты на завтра? |
| Звони мне, когда освободишься. | Звони мне, когда освоишься. | Звони мне, когда асвабадишься. |
| I can't come to the party. | I can't come to the party. | I can't come to the party. |
| Please don't forget your keys. | Please don't forget your keys. | Please don't forget your keys. |
| Are you still waiting for me? | Are you still waiting for me? | Are you still waiting for me? |
| I will not be home before six. | I will not be home before six. | I will not be home before six. |
| Where did you put my jacket? | Where did you put my jacket? | Where did you put my jacket? |
| Let's meet at the library tomorrow. | Let's meet at the library tomorrow. | Let's meet at the library tomorrow. |