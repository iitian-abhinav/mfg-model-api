Use a standard Python 3.9 image as the base

FROM python:3.9

Set the working directory inside the container

WORKDIR /code

Copy the requirements file first

COPY ./requirements.txt /code/requirements.txt

Install all the Python libraries

RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

Copy all your other files (app.py, final_model_for_api.pkl)

COPY . /code/

Tell the container what command to run to start the API

NOTE: Hugging Face Spaces expose port 7860 by default

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]