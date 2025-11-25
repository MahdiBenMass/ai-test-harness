import os
import tempfile

from ai_test_harness import model


def test_train_and_predict():
    texts, labels = model.demo_dataset()
    m = model.train_model(texts, labels)
    preds = model.predict(m, [texts[0], texts[1]])
    assert len(preds) == 2
    assert preds[0] in ("pos", "neg")


def test_save_and_load():
    texts, labels = model.demo_dataset()
    m = model.train_model(texts, labels)
    fd, path = tempfile.mkstemp(suffix=".joblib")
    os.close(fd)
    try:
        model.save_model(m, path)
        loaded = model.load_model(path)
        preds = model.predict(loaded, [texts[2]])
        assert preds[0] in ("pos", "neg")
    finally:
        os.remove(path)
