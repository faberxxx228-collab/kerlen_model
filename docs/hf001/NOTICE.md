# Kerlen Foundation Dataset 001 · DK Works

Локальная выборка, использованы только train. Преобразования включают отбор, удаление служебных рассуждений и дубликатов, нормализацию диалогов и повторную токенизацию. В строках source и idx указаны источник и идентификатор или номер строки с нуля. Ревизии, SHA-256 и карточки хранятся рядом в *.meta.json и *.md. Данные не публикуются.

* ru — [Cartik/Ru-train-dataset](https://huggingface.co/datasets/Cartik/Ru-train-dataset), MIT. Только attn-signs/russian-easy-instructions, Apache 2.0. Взята часть первого шарда. Весь train содержит 1 710 601 строку разных лицензий.
* deep — [agcs-development/ru-instructions-deep](https://huggingface.co/datasets/agcs-development/ru-instructions-deep), Apache 2.0. Контрольная сумма совпала с оригинальным attn-signs/ru-instructions, синтез GPT-OSS-120B.
* tulu — [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture), Lambert et al., 2024, ODC-BY 1.0, только ai2-adapt-dev/oasst1_converted, OpenAssistant/oasst1 (Köpf et al., Apache 2.0). Все остальные источники, включая No Robots NC, исключены.
* oa — [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2), OpenAssistant contributors, Apache 2.0, одобренные несинтетические ответы первого ранга. ruschat — IlyaGusev/oasst2_ru_main_branch, Apache 2.0, проверен, в конечной смеси отсутствует.
* gsm — [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k), Cobbe et al., MIT, main/train.
* dolly — [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), Databricks employees и авторы Wikipedia, только задания с контекстом. [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Адаптированные записи остаются CC BY-SA 3.0. Коммерческое применение допускается с соблюдением атрибуции и ShareAlike. До распространения проверить атрибуцию исходных фрагментов и применимость ShareAlike к результату.
* DK Works — собственные примеры идентичности и неопределённости. teknium/OpenHermes-2.5 не включён, сквозная коммерческая лицензия для смеси не установлена.

Фильтрация эвристическая, не гарантирует устранения всех ошибок и перефразировок. Проверки лицензий основаны на опубликованных карточках и не удостоверяют права на каждую строку. Отложенные реальные примеры дополнены отдельными локальными проверками идентичности, неопределённости и медиа. Метрика — усреднённая по размеченным токенам кросс-энтропия. Выбор лучшего по validation, test только в конце.
