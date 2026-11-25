from pathlib import Path


def extract_features(audio_path: Path | None) -> dict[str, float]:
    """Return illustrative values only; audio feature extraction is not implemented."""
    del audio_path
    return {
        "Pause Duration": 0.0,
        "Pronoun-to-Noun Ratio": 0.0,
        "Hesitation Count": 0.0,
        "Lexical Diversity": 0.0,
        "Speech Rate": 0.0,
    }
