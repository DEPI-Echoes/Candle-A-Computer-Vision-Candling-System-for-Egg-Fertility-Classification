#!/bin/bash
# Start the API in the background, then the website in the foreground.
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 &
exec python -m streamlit run ui/app.py --server.port 7860 --server.address 0.0.0.0 \
     --server.enableXsrfProtection false --server.enableCORS false
