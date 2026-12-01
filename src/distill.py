"""Knowledge distillation: teach a tiny model to copy a big one.

The job: read a complaint narrative and route it to the right team, i.e.
predict its product + issue (e.g. "Credit card: Fees or interest"). A bank
would use this to triage incoming complaints automatically.

Teacher: a large text classifier (word pairs + character patterns, ~310k
         features). Accurate, but big and slower.
Student: a small model (32k hashed word stems, no vocabulary to store). It is
         trained two ways so the effect of distillation is measured, not assumed:
           - "hard labels": learns only from the CFPB issue labels
           - "distilled":   learns from the teacher's probabilities ("soft
             labels"), which carry more information than a single right answer,
             e.g. "70% fees, 25% payments" for an ambiguous complaint.

Soft labels are fed to an ordinary classifier by repeating each training
complaint once per likely class with the teacher's probability as its weight;
that is the same loss as training on the probabilities directly.

Results: reports/distillation_results.csv and models/*.joblib
"""
import json
import time

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline

from config import MODEL_DIR, RANDOM_SEED, REPORTS_DIR, SILVER_DIR
from rag.index import analyze

MIN_CLASS_SIZE = 300
TEMPERATURE = 2.0     # >1 softens the teacher so the student sees its "second choices"
TOP_K_SOFT = 3        # classes per complaint passed to the student
STUDENT_FEATURES = 2 ** 15


def load_dataset():
    df = duckdb.connect().execute(f"""
        SELECT complaint_id, product || ': ' || issue AS label, narrative
        FROM read_parquet('{SILVER_DIR / "complaints.parquet"}')
        WHERE has_narrative AND narrative_chars >= 50 AND NOT is_credit_bureau
        QUALIFY row_number() OVER (PARTITION BY narrative ORDER BY complaint_id) = 1
    """).df()
    sizes = df.label.value_counts()
    return df[df.label.isin(sizes[sizes >= MIN_CLASS_SIZE].index)].reset_index(drop=True)


def make_teacher():
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=250_000,
                                  sublinear_tf=True, stop_words="english")),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                                  max_features=150_000, sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=4.0, max_iter=300, class_weight="balanced")
    return make_pipeline(features, clf)


def student_features():
    return make_pipeline(
        HashingVectorizer(analyzer=analyze, n_features=STUDENT_FEATURES,
                          alternate_sign=False, norm=None),
        TfidfTransformer(sublinear_tf=True),
    )


def soften(proba, t=TEMPERATURE):
    p = np.power(np.clip(proba, 1e-9, 1), 1 / t)
    return p / p.sum(axis=1, keepdims=True)


def soft_label_rows(X, proba, classes, k=TOP_K_SOFT):
    """Repeat each row for its top-k teacher classes, weighted by probability."""
    top = np.argsort(-proba, axis=1)[:, :k]
    rows = np.repeat(np.arange(X.shape[0]), k)
    labels = classes[top.ravel()]
    weights = np.take_along_axis(proba, top, axis=1).ravel()
    return X[rows], labels, weights


def new_student():
    return SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=None,
                         class_weight=None, random_state=RANDOM_SEED)


def model_kb(obj):
    path = MODEL_DIR / "_size_check.joblib"
    joblib.dump(obj, path, compress=3)
    kb = path.stat().st_size / 1024
    path.unlink()
    return round(kb, 1)


def latency_ms_per_1000(predict, texts, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        predict(texts)
        best = min(best, time.perf_counter() - t)
    return round(best / len(texts) * 1000 * 1000, 1)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    train, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=RANDOM_SEED)
    print(f"distill {len(df):,} complaints, {df.label.nunique()} classes, "
          f"{len(train):,} train / {len(test):,} test")

    # ---- teacher
    t = time.time()
    teacher = make_teacher().fit(train.narrative, train.label)
    teacher_train_s = time.time() - t
    classes = teacher.classes_
    teacher_test_pred = teacher.predict(test.narrative)
    teacher_train_proba = soften(teacher.predict_proba(train.narrative))
    print(f"distill teacher trained in {teacher_train_s:.0f}s")

    # ---- students share the same small feature pipeline
    feats = student_features().fit(train.narrative)
    Xtr, Xte = feats.transform(train.narrative), feats.transform(test.narrative)

    t = time.time()
    hard = new_student().fit(Xtr, train.label)
    hard_s = time.time() - t

    t = time.time()
    Xs, ys, ws = soft_label_rows(Xtr, teacher_train_proba, classes)
    distilled = new_student().fit(Xs, ys, sample_weight=ws)
    distilled_s = time.time() - t

    sample = test.narrative.tolist()[:2000]
    models = {
        "Teacher (large)": (teacher, lambda x: teacher.predict(x), teacher_train_s),
        "Student, hard labels": (make_pipeline(feats, hard), None, hard_s),
        "Student, distilled from teacher": (make_pipeline(feats, distilled), None, distilled_s),
    }
    rows, preds = [], {}
    for name, (model, predict, secs) in models.items():
        predict = predict or model.predict
        y = predict(test.narrative)
        preds[name] = y
        rows.append({
            "model": name,
            "accuracy": round(accuracy_score(test.label, y), 4),
            "macro_f1": round(f1_score(test.label, y, average="macro"), 4),
            "agreement_with_teacher": round((y == teacher_test_pred).mean(), 4),
            "size_kb": model_kb(model),
            "ms_per_1000_complaints": latency_ms_per_1000(predict, sample),
            "train_seconds": round(secs, 1),
        })
        print(f"distill {name:<34} acc {rows[-1]['accuracy']:.3f}  F1 {rows[-1]['macro_f1']:.3f}  "
              f"{rows[-1]['size_kb']:>9,.0f} KB  {rows[-1]['ms_per_1000_complaints']:>7,.0f} ms/1k")

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS_DIR / "distillation_results.csv", index=False)
    report = classification_report(test.label, preds["Student, distilled from teacher"],
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.round(3).to_csv(REPORTS_DIR / "student_per_class.csv")
    (REPORTS_DIR / "distillation_setup.json").write_text(json.dumps({
        "complaints": int(len(df)), "classes": int(df.label.nunique()),
        "train": int(len(train)), "test": int(len(test)),
        "min_class_size": MIN_CLASS_SIZE, "temperature": TEMPERATURE,
        "top_k_soft_labels": TOP_K_SOFT, "student_hash_features": STUDENT_FEATURES,
        "teacher_features": int(sum(len(v.vocabulary_) for _, v in
                                    teacher.steps[0][1].transformer_list)),
        "seed": RANDOM_SEED,
    }, indent=2))

    joblib.dump(teacher, MODEL_DIR / "teacher.joblib", compress=3)
    joblib.dump(models["Student, distilled from teacher"][0], MODEL_DIR / "student.joblib", compress=3)


if __name__ == "__main__":
    main()
