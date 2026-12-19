
import joblib
import pandas as pd
import mlflow.pyfunc


class NPFModelWrapper(mlflow.pyfunc.PythonModel):
    """Адаптер классификатора для MLflow serving."""

    def load_context(self, context):
        self.model = joblib.load(
            context.artifacts["classifier"]
        )

    def predict(self, context, model_input, params=None):

        if isinstance(model_input, pd.DataFrame):
            texts = model_input["text"].tolist()

        elif isinstance(model_input, list):
            texts = model_input

        else:
            raise TypeError("Unsupported input format")

        if not all(isinstance(text, str) for text in texts):
            raise ValueError("All inputs must be strings")

        return self.model.predict(texts).tolist()
