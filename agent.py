"""Command-line entry point for the requirements review agent."""

import argparse
from pathlib import Path
import sys

from engine import Gemini, ReviewError, audit, read_config, read_document
from report import write_report


def main():
    parser = argparse.ArgumentParser(description="Статическое ревью требований с цитатами.")
    parser.add_argument("input", type=Path, help="PDF, Markdown или TXT")
    parser.add_argument("output", type=Path, help="Отчёт HTML, Markdown или JSON")
    parser.add_argument("--json", type=Path, help="Дополнительно сохранить структурированный отчёт")
    parser.add_argument("--model", help="Переопределить GEMINI_MODEL")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3,
                        metavar="1–4", help="Число одновременных запросов")
    args = parser.parse_args()

    outputs = [args.output, args.json] if args.json else [args.output]
    if any(path.suffix.lower() not in {".html", ".md", ".json"} for path in outputs):
        parser.error("Используйте расширение .html, .md или .json для отчёта.")
    if args.json and args.json.suffix.lower() != ".json":
        parser.error("--json принимает путь к файлу .json.")
    if len({path.resolve() for path in [args.input, *outputs]}) != len(outputs) + 1:
        parser.error("Входной файл и выходные файлы должны иметь разные пути.")

    try:
        settings = read_config()
        client = Gemini(settings["GEMINI_API_KEY"], args.model or settings["GEMINI_MODEL"])
        document = read_document(args.input)
        result = audit(document, client, lambda text: print(text, flush=True), args.workers)
        for path in outputs:
            write_report(result, path)
        print(f"Готово · {len(result['requirements'])} требований · "
              f"{len(result['issues'])} замечаний · {args.output.resolve()}")
    except (ReviewError, OSError, ValueError) as exc:
        print(f"Прогон завершился ошибкой: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
