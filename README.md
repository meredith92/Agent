EdgeSAM service start
python -m uvicorn services.edgesam_service:app --port 8001

Agent service start
python -m uvicorn services.agent_service:app --reload --port 8002
Ollama service start
ollama run llama3.1:8b

http://127.0.0.1:8002/docs#/

http://127.0.0.1:8001/docs#/

http://127.0.0.1:8002/ui