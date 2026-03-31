---
title: Text Summarizer App
emoji: 📝
colorFrom: yellow
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Text summarization app using FastAPI and T5.
---

# Text Summarizer App

Text summarization web application built with FastAPI, Hugging Face Transformers, and a fine-tuned T5 model.

## Extended Description

This project is an end-to-end NLP application that takes long-form input text and generates concise summaries through a browser-based interface. It combines a FastAPI backend with a lightweight frontend and uses a fine-tuned T5 Transformer model for abstractive summarization. The application demonstrates the full workflow of deploying an ML-powered web app, from model integration and text preprocessing to inference serving and cloud deployment on Hugging Face Spaces.

Designed as a resume-oriented project, it highlights practical skills in natural language processing, deep learning model deployment, API development, and user-facing application design. The project shows how Transformer architectures can be adapted for real-world summarization tasks and exposed through an accessible web interface for interactive use.

## Features

- Summarizes long-form text through a simple web interface
- Serves a FastAPI backend with an HTML frontend
- Uses a locally stored T5 model for inference
- Ready to deploy on Hugging Face Spaces

## Tech Stack

- Python
- FastAPI
- Hugging Face Transformers
- PyTorch
- HTML, CSS, JavaScript

## Local Run

```bash
python -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`.

## API Endpoints

- `GET /` renders the web interface
- `POST /summarize/` returns a generated summary
- `GET /health` returns a simple health response

## Deploy To Hugging Face Spaces

1. Create a new Space and choose `Docker` as the SDK.
2. Upload this project, including the `saved_summary_model` folder.
3. Hugging Face will build the Docker image and expose the app on port `7860`.

## Resume-Friendly Project Summary

Built and deployed a Transformer-based text summarization application using FastAPI and Hugging Face Transformers, serving a fine-tuned T5 model through an interactive web interface.
