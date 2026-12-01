"""Unit tests for the machine learning model."""

import numpy as np

from model_pipeline import train_model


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
