# Atmosphera

## How to run server with HuggingFace?
- cd C:\Users\kovko\Atmosphera\Atmosphera\HuggingFace>
- uvicorn api:app --reload --port 8001
In browser got to http://127.0.0.1:8001/docs and feel free to test any query.
If we can normalize entities -> we do it, if not - we leave it as it is.

## How to run server with SpaCY?
- cd C:\Users\kovko\Atmosphera\Atmosphera\spaCy_project>
- uvicorn api:app --reload  --port 8002
In browser got to http://127.0.0.1:8002/docs and feel free to test any query.
If we can normalize entities -> we do it, if not - we leave it as it is.