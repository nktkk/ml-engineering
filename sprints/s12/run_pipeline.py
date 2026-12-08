import sys
import time
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DOWNLOAD_SCRIPT = BASE_DIR / "scripts" / "download_creditcard_fraud.py"
SPRINT_DIR = BASE_DIR / "sprints" / "s12"

NOTEBOOKS = [
    '01_metrics.ipynb',
    '02_imbalance.ipynb',
    '03_calibration.ipynb',
    '04_cost_threshold.ipynb'
]

def print_status(status: str, message: str):
    status_colors = {
        "WAIT": "\033[93m[ WAIT ]\033[0m",
        " OK ": "\033[92m[  OK  ]\033[0m",
        "SKIP": "\033[94m[ SKIP ]\033[0m",
        "FAIL": "\033[91m[ FAIL ]\033[0m",
    }
    print(f"{status_colors.get(status, status)} {message}")

def run_step(description: str, command: list, cwd: Path = None, timeout: int = None):
    print_status("WAIT", f"Запуск: {description}")
    start_time = time.time()
    
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=True,
            timeout=timeout
        )
        elapsed = time.time() - start_time
        print_status(" OK ", f"{description} (завершено за {elapsed:.1f} сек)")
        print()
        return True
    except subprocess.CalledProcessError as e:
        print_status("FAIL", f"Ошибка в: {description} (код возврата {e.returncode})")
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print_status("FAIL", f"Таймаут при выполнении: {description} (>{timeout} сек)")
        sys.exit(1)
    except Exception as e:
        print_status("FAIL", f"Системная ошибка в {description}: {e}")
        sys.exit(1)

def main():
    if DOWNLOAD_SCRIPT.exists():
        run_step(
            "Скачивание и подготовка данных",
            [sys.executable, str(DOWNLOAD_SCRIPT)]
        )
    else:
        print_status("SKIP", f"Скрипт скачивания не найден: {DOWNLOAD_SCRIPT}")
        print()

    if not SPRINT_DIR.exists():
        print_status("FAIL", f"Директория спринта не найдена: {SPRINT_DIR}")
        sys.exit(1)

    for nb_name in NOTEBOOKS:
        nb_path = SPRINT_DIR / nb_name
        
        if not nb_path.exists():
            print_status("SKIP", f"Блокнот не найден: {nb_name}")
            print()
            continue

        command = [
            sys.executable, "-m", "jupyter", "nbconvert",
            "--to", "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=1200",
            str(nb_path)
        ]
        
        run_step(
            f"Выполнение блокнота {nb_name}",
            command,
            cwd=SPRINT_DIR
        )

    print("Проект успешно пересобран")

if __name__ == "__main__":
    main()