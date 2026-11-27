import json

from backend.dataset_models import train_and_save_models


def main() -> None:
    evaluation = train_and_save_models()
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
