import fastapi
import mlflow
import pandas
import pydantic
import uvicorn



class Request(pydantic.BaseModel):

    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class Response(pydantic.BaseModel):

    species: str



class Application:

    def __init__(self):

        self.application = fastapi.FastAPI()
        self.classifier = None

        @self.application.post("/api/inference")
        async def inference(request: Request) -> Response:

            model_input = pandas.DataFrame([request.model_dump()])
            prediction = self.classifier.predict(model_input)[0]

            return Response(species = prediction)

        @self.application.post("/api/service")
        async def service():

            mlflow.set_tracking_uri("http://mlflow:5000")
            self.classifier = mlflow.pyfunc.load_model("models:/classifier@champion")

        uvicorn.run(self.application, host = "0.0.0.0", port = 10000)



if __name__ == "__main__":

    application = Application()
