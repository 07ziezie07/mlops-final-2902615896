from sklearn.metrics import f1_score
from train import load_data, split_data, train_model

def run():
    X_train, X_test, y_train, y_test = split_data(*load_data())
    return y_test, train_model(X_train, y_train).predict(X_test)

def test_data_shape():
    assert load_data()[0].shape == (10000, 5)

def test_no_missing_values():
    X, y = load_data()
    assert not X.isna().any().any() and not y.isna().any()

def test_predictions():
    y_test, pred = run()
    assert len(pred) == len(y_test)
    assert set(pred) <= {0, 1}

def test_f1_score():
    y_test, pred = run()
    assert f1_score(y_test, pred) >= 0.70
