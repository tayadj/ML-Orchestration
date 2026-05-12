import mlflow



class Model(mlflow.pyfunc.PythonModel):

    def load_context(self, context):

        import pickle

        with open(context.artifacts["pipeline"], "rb") as file:

            self.pipeline = pickle.load(file)

        with open(context.artifacts["encoder"], "rb") as file:

            self.encoder = pickle.load(file)

    def predict(self, context, model_input):

        prediction = self.pipeline.predict(model_input)
        prediction = self.encoder.inverse_transform(prediction)

        return prediction