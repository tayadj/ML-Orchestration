from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator
from airflow.providers.common.sql.hooks.sql import DbApiHook

import mlflow
import os
import pandas
import pickle
import requests
import sklearn

from model import Model



def ingest(**context):

    hook = DbApiHook.get_hook(conn_id = "postgres")
    data = hook.get_pandas_df("SELECT sepal_length, sepal_width, petal_length, petal_width, species FROM iris;")

    label_encoder = sklearn.preprocessing.LabelEncoder()
    label_encoder.fit(data["species"])

    train, data = sklearn.model_selection.train_test_split(data, test_size = 0.2, random_state = 42)
    test, validation = sklearn.model_selection.train_test_split(data, test_size = 0.5, random_state = 42)

    train_path = "/tmp/train.csv"
    validation_path = "/tmp/validation.csv"
    test_path = "/tmp/test.csv"
    encoder_path = "/tmp/encoder.pkl"

    train.to_csv(train_path, index = False)
    validation.to_csv(validation_path, index = False)
    test.to_csv(test_path, index = False)

    with open(encoder_path, "wb") as file:

        pickle.dump(label_encoder, file)

    return {
        "train_path": train_path,
        "validation_path": validation_path,
        "test_path": test_path,
        "encoder_path": encoder_path
    }



def train(model, **context):

    xcom = context["ti"].xcom_pull(task_ids = "ingestion")
    train_path = xcom["train_path"]
    validation_path = xcom["validation_path"]
    encoder_path = xcom["encoder_path"]
    pipeline_path = f"/tmp/pipeline-{model}.pkl"

    train = pandas.read_csv(train_path)
    train_X = train.drop("species", axis = 1)
    train_y = train["species"]

    validation = pandas.read_csv(validation_path)
    validation_X = validation.drop("species", axis = 1)
    validation_y = validation["species"]

    with open(encoder_path, "rb") as file:

        label_encoder = pickle.load(file)

    train_y = label_encoder.transform(train_y)
    validation_y = label_encoder.transform(validation_y)

    match model:
        case "LR":  classifier = sklearn.linear_model.LogisticRegression(max_iter = 128)
        case "RF":  classifier = sklearn.ensemble.RandomForestClassifier(n_estimators = 32, random_state = 42)
        case "SVM": classifier = sklearn.svm.SVC()
        case _:     raise Exception(f"Unknown model type: {model}") 

    pipeline = sklearn.pipeline.Pipeline([
        ("scaler", sklearn.preprocessing.StandardScaler()),
        ("classifier", classifier)
    ])

    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("iris")

    with mlflow.start_run(run_name = "train-pipeline") as run:

        pipeline.fit(train_X, train_y)
        predictions = pipeline.predict(validation_X)
        accuracy = sklearn.metrics.accuracy_score(validation_y, predictions)

        mlflow.log_metric("accuracy", accuracy)

        with open(pipeline_path, "wb") as file:

            pickle.dump(pipeline, file)

        reflexion = mlflow.pyfunc.log_model(
            artifact_path = f"classifier-{model}",
            python_model = Model(),
            artifacts = {
                "pipeline": pipeline_path,
                "encoder": encoder_path
            },
            code_paths = ["/opt/airflow/dags/model.py"]
        )

        os.remove(pipeline_path)

        return {
            "model_uri": reflexion.model_uri
        }



def evaluate(**context):

    xcom = context["ti"].xcom_pull(task_ids = "ingestion")
    train_path = xcom["train_path"]
    validation_path = xcom["validation_path"]
    test_path = xcom["test_path"]
    encoder_path = xcom["encoder_path"]

    test = pandas.read_csv(test_path)
    test_X = test.drop("species", axis = 1)
    test_y = test["species"]

    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("iris")

    best_accuracy = 0.0
    best_model_uri = None

    for task_id in ["train-LR", "train-RF", "train-SVM"]:

        xcom = context["ti"].xcom_pull(task_ids = task_id)
        model_uri = xcom["model_uri"]

        classifier = mlflow.pyfunc.load_model(model_uri)

        predictions = classifier.predict(test_X)
        accuracy = sklearn.metrics.accuracy_score(test_y, predictions)

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_model_uri = model_uri

    client = mlflow.tracking.MlflowClient()
    reflexion = mlflow.register_model(
        name = "classifier",
        model_uri = best_model_uri
    )
    client.set_registered_model_alias(
        name = "classifier",
        alias = "champion",
        version = reflexion.version
    )

    os.remove(train_path)
    os.remove(validation_path)
    os.remove(test_path)
    os.remove(encoder_path)



def deploy(**context):

    response = requests.post("http://fastapi:10000/api/service")
    response.raise_for_status()



with DAG(
    dag_id = "pipeline",
    schedule = "0 0 * * *"
) as graph:

    ingestion_task = PythonOperator(
        task_id = "ingestion",
        python_callable = ingest
    )

    trainLR_task = PythonOperator(
        task_id = "train-LR",
        python_callable = train,
        op_kwargs = {"model": "LR"}
    )

    trainRF_task = PythonOperator(
        task_id = "train-RF",
        python_callable = train,
        op_kwargs = {"model": "RF"}
    )

    trainSVM_task = PythonOperator(
        task_id = "train-SVM",
        python_callable = train,
        op_kwargs = {"model": "SVM"}
    )

    evaluate_task = PythonOperator(
        task_id = "evaluate",
        python_callable = evaluate
    )

    deploy_task = PythonOperator(
        task_id = "deploy",
        python_callable = deploy
    )

    ingestion_task >> [trainLR_task, trainRF_task, trainSVM_task] >> evaluate_task >> deploy_task
