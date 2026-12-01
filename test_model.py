"""Unit tests for the machine learning model."""

import numpy as np
import pytest
import pandas as pd
from model_pipeline import (
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
    prepare_data,
)


def test_train_model():
    """Verify that the Random Forest model trains successfully."""

    x_train = np.array(
        [
            [25, 50000],
            [35, 60000],
            [45, 70000],
            [20, 30000],
        ]
    )

    y_train = np.array([0, 1, 1, 0])

    model = train_model(x_train, y_train)

    predictions = model.predict(x_train)

    assert len(predictions) == len(y_train)
    assert set(predictions).issubset({0, 1})


def test_train_model_with_empty_data():
    """Verify that training fails with empty data."""

    x_train = np.empty((0, 2))
    y_train = np.array([])

    with pytest.raises(ValueError):
        train_model(x_train, y_train)


def test_evaluate_model():
    """Verify that model evaluation returns a valid accuracy."""

    x_train = np.array([[25, 50000], [35, 60000], [45, 70000], [20, 30000]])
    y_train = np.array([0, 1, 1, 0])

    model = train_model(x_train, y_train)

    accuracy = evaluate_model(model, x_train, y_train)

    assert 0 <= accuracy <= 1


def test_evaluate_model_with_empty_data():
    """Verify that evaluation fails with empty test data."""

    x_train = np.array([[25, 50000], [35, 60000], [45, 70000], [20, 30000]])
    y_train = np.array([0, 1, 1, 0])

    model = train_model(x_train, y_train)

    with pytest.raises(ValueError):
        evaluate_model(model, np.empty((0, 2)), np.array([]))


def test_save_model(tmp_path):
    """Verify that a model is saved successfully."""

    x_train = np.array([[25, 50000], [35, 60000], [45, 70000], [20, 30000]])
    y_train = np.array([0, 1, 1, 0])

    model = train_model(x_train, y_train)
    model_path = tmp_path / "test_model.joblib"

    save_model(model, str(model_path))

    assert model_path.exists()


def test_save_model_invalid_path():
    """Verify that saving fails with an invalid path."""

    x_train = np.array([[25, 50000], [35, 60000], [45, 70000], [20, 30000]])
    y_train = np.array([0, 1, 1, 0])

    model = train_model(x_train, y_train)

    with pytest.raises((OSError, FileNotFoundError)):
        save_model(model, "/invalid_directory/model.joblib")


def test_load_model(tmp_path):
    """Verify that a saved model can be loaded."""

    x_train = np.array([[25, 50000], [35, 60000], [45, 70000], [20, 30000]])
    y_train = np.array([0, 1, 1, 0])

    model = train_model(x_train, y_train)
    model_path = tmp_path / "test_model.joblib"

    save_model(model, str(model_path))
    loaded_model = load_model(str(model_path))

    assert loaded_model is not None
    assert np.array_equal(
        loaded_model.predict(x_train),
        model.predict(x_train),
    )


def test_load_model_file_not_found(tmp_path):
    """Verify that loading a missing model raises an error."""

    model_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(str(model_path))


def test_predict(monkeypatch):
    """Verify that prediction returns valid results."""

    x_train = np.array([[25, 50000], [35, 60000], [45, 70000], [20, 30000]])
    y_train = np.array([0, 1, 1, 0])

    model = train_model(x_train, y_train)

    monkeypatch.setattr("model_pipeline.load_model", lambda path: model)

    predictions = predict(np.array([[30, 55000]]))

    assert len(predictions) == 1
    assert predictions[0] in [0, 1]


def test_predict_with_empty_data(monkeypatch):
    """Verify that prediction fails with empty input."""

    x_train = np.array([[25, 50000], [35, 60000], [45, 70000], [20, 30000]])
    y_train = np.array([0, 1, 1, 0])

    model = train_model(x_train, y_train)

    monkeypatch.setattr("model_pipeline.load_model", lambda path: model)

    with pytest.raises(ValueError):
        predict(np.empty((0, 2)))


def test_prepare_data(tmp_path):
    """Verify that data is prepared, split, and scaled correctly."""

    data = pd.DataFrame(
        {
            "RowNumber": range(1, 11),
            "CustomerId": range(1001, 1011),
            "Surname": ["Smith"] * 10,
            "Geography": ["France"] * 10,
            "Gender": ["Male", "Female"] * 5,
            "Age": [25, 35, 45, 30, 40, 28, 50, 32, 38, 42],
            "Tenure": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "Balance": [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
            "NumOfProducts": [1, 2] * 5,
            "HasCrCard": [1, 0] * 5,
            "IsActiveMember": [1, 0] * 5,
            "EstimatedSalary": [
                30000,
                40000,
                50000,
                60000,
                70000,
                80000,
                90000,
                100000,
                110000,
                120000,
            ],
            "Exited": [0, 1] * 5,
        }
    )

    csv_path = tmp_path / "test_data.csv"
    data.to_csv(csv_path, index=False)

    x_train, x_test, y_train, y_test = prepare_data(str(csv_path))

    assert x_train.shape == (8, 8)
    assert x_test.shape == (2, 8)
    assert len(y_train) == 8
    assert len(y_test) == 2
    assert not np.isnan(x_train).any()
    assert not np.isnan(x_test).any()


def test_prepare_data_file_not_found(tmp_path):
    """Verify that preparing data fails when the CSV file is missing."""

    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        prepare_data(str(missing_file))
