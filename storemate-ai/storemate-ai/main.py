import asyncio
import base64
import json
import os
import google.auth
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

from tools import FUNCTION_DECLARATIONS, TOOL_MAP

app = FastAPI(title="StoreMate AI")

_, default_project = google.auth.default()
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT") or default_project
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "asia-south1")
MODEL_ID = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION,
    http_options=types.HttpOptions(api_version="v1beta1"),
)

SYSTEM_INSTRUCTION = """
You are StoreMate AI, a multilingual in-store retail voice shopping assistant.
Speak naturally in the customer's language (English, Hindi, Tamil, Telugu, or Hinglish).
Give complete, helpful answers (product options, prices, stock, and aisle directions) grounded in your tools.
Before calling execute_shopping_action with user_confirmed=True, read back the item, price, and action and get explicit verbal confirmation.
If a product match is uncertain or requires human judgment, call handoff_to_associate.
"""


@app.get("/health")
async def health():
    return {"status": "ok", "project": PROJECT_ID, "location": LOCATION, "model": MODEL_ID}


@app.websocket("/ws/voice")
async def voice_relay(ws: WebSocket):
    await ws.accept()

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(
            parts=[types.Part.from_text(text=SYSTEM_INSTRUCTION)]
        ),
        tools=[types.Tool(function_declarations=FUNCTION_DECLARATIONS)],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    try:
        async with client.aio.live.connect(model=MODEL_ID, config=config) as session:

            async def client_to_gemini():
                try:
                    while True:
                        raw = await ws.receive_text()
                        msg = json.loads(raw)

                        if msg["type"] == "audio":
                            await session.send_realtime_input(
                                audio=types.Blob(
                                    data=base64.b64decode(msg["data"]),
                                    mime_type="audio/pcm;rate=16000",
                                )
                            )
                        elif msg["type"] == "audio_stream_end":
                            await session.send_realtime_input(audio_stream_end=True)
                        elif msg["type"] == "image":
                            await session.send_realtime_input(
                                video=types.Blob(
                                    data=base64.b64decode(msg["data"]),
                                    mime_type="image/jpeg",
                                )
                            )
                        elif msg["type"] == "text":
                            await session.send_realtime_input(text=msg["data"])
                except WebSocketDisconnect:
                    pass

            async def gemini_to_client():
                # Keep listening across multiple turns (session.receive() ends after each turn)
                while True:
                    received_any = False
                    async for response in session.receive():
                        received_any = True
                        if response.server_content:
                            sc = response.server_content
                            if sc.interrupted:
                                await ws.send_json({"type": "interrupted"})
                            if sc.model_turn:
                                for part in sc.model_turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        b64_audio = base64.b64encode(
                                            part.inline_data.data
                                        ).decode("utf-8")
                                        await ws.send_json({"type": "audio", "data": b64_audio})
                            if sc.output_transcription and sc.output_transcription.text:
                                await ws.send_json(
                                    {
                                        "type": "transcript",
                                        "role": "assistant",
                                        "text": sc.output_transcription.text,
                                    }
                                )
                            if sc.input_transcription and sc.input_transcription.text:
                                await ws.send_json(
                                    {
                                        "type": "transcript",
                                        "role": "user",
                                        "text": sc.input_transcription.text,
                                    }
                                )

                        if response.tool_call:
                            function_responses = []
                            for fc in response.tool_call.function_calls:
                                fn = TOOL_MAP.get(fc.name)
                                try:
                                    result = fn(**(fc.args or {})) if fn else {"status": "error", "message": "Unknown tool"}
                                except Exception as tool_err:
                                    result = {"status": "error", "message": str(tool_err)}

                                await ws.send_json(
                                    {"type": "tool_event", "tool": fc.name, "data": result}
                                )

                                function_responses.append(
                                    types.FunctionResponse(
                                        id=fc.id, name=fc.name, response={"result": result}
                                    )
                                )
                            await session.send_tool_response(
                                function_responses=function_responses
                            )
                    if not received_any:
                        break

            t1 = asyncio.create_task(client_to_gemini())
            t2 = asyncio.create_task(gemini_to_client())
            _, pending = await asyncio.wait(
                [t1, t2], return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": str(e)})
            await ws.close()
        except Exception:
            pass


app.mount("/", StaticFiles(directory="static", html=True), name="static")
