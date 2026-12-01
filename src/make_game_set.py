"""Build the "Beat the model" set for the app's triage game.

Takes complaints from the distillation TEST split (the models never trained on
them), keeps readable ones, and stores the true team plus the large teacher's
prediction (the teacher is too big to ship, so its answers are saved here). The
small student runs live in the app.
"""
import joblib
from sklearn.model_selection import train_test_split

from config import GOLD_DIR, MODEL_DIR, RANDOM_SEED
from distill import load_dataset

GAME_SIZE = 300


def main():
    df = load_dataset()
    _, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=RANDOM_SEED)
    readable = test[test.narrative.str.len().between(250, 1400)
                    & (test.narrative.str.count(r"\[redacted\]") <= 4)]
    game = readable.sample(GAME_SIZE, random_state=RANDOM_SEED).copy()

    teacher = joblib.load(MODEL_DIR / "teacher.joblib")
    game["teacher_prediction"] = teacher.predict(game.narrative)
    game[["complaint_id", "label", "teacher_prediction", "narrative"]].to_csv(
        GOLD_DIR / "triage_game.csv", index=False)
    print(f"game    {len(game)} held-out complaints; teacher right on "
          f"{(game.teacher_prediction == game.label).mean():.0%}")


if __name__ == "__main__":
    main()
