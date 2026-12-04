import time
import schedule
from batch_predict import run_batch_prediction

INTERVAL_MINUTES = 5


def main():
    print(f"Starting batch scheduler (runs every {INTERVAL_MINUTES} minutes)...")
    run_batch_prediction()

    schedule.every(INTERVAL_MINUTES).minutes.do(run_batch_prediction)

    while True:
        schedule.run_pending()
        time.sleep(1)


if __name__ == "__main__":
    main()
