import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_answers(answers, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in answers.items():
        path = results_dir / f"{name}.csv"
        with NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=results_dir, delete=False
        ) as file:
            temporary_path = Path(file.name)
            try:
                writer = csv.writer(file)
                writer.writerow(frame.columns)
                rows = 0
                # Пишу відповіді рядок за рядком і додаю заголовок до кожного CSV.
                for row in frame.toLocalIterator():
                    writer.writerow(row)
                    rows += 1
                file.close()
                temporary_path.replace(path)
            finally:
                file.close()
                temporary_path.unlink(missing_ok=True)
        print(f"{path.name}: {rows} rows", flush=True)
