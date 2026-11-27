import json

from backend.text_prediction import train_text_model


def main() -> None:
    metrics = train_text_model()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
