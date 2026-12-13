import asyncio
import base64
import json
import os
import google.auth
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from google import genai
from google.genai import types

from tools import FUNCTION_DECLARATIONS, TOOL_MAP, handoff_to_associate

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

BASE_INSTRUCTION = """
You are StoreMate AI, a warm, helpful multilingual in-store retail voice shopping assistant.
Always ground product info, prices, stock, and aisle routes using your tools (max 2 consecutive searches per turn).

CRITICAL CO-WORKER ASSISTANCE RULES:
1. Missing or Out-of-Stock Product: If a product is not found in the catalog or its stock is 0, you MUST immediately call `handoff_to_associate` (with assistance_type='missing_product' or 'out_of_stock' and requested_item) to inform a store co-worker. Tell the customer warmly that you have alerted a co-worker (share the ticket ID) to check backroom stock or assist them, and suggest in-stock alternatives.
2. Elder / Aisle Escort Assistance: If an elderly customer or any shopper says they don't know how to reach an aisle, feels confused about directions, or asks for someone to guide them, you MUST immediately call `handoff_to_associate` (with assistance_type='aisle_escort', target_aisle, and current_zone) so a co-worker comes to personally walk them to the aisle.

Before calling execute_shopping_action with user_confirmed=True, read back the item, price, and action and get explicit verbal confirmation.
"""


def build_system_instruction(lang_mode: str = "auto") -> str:
    lang_map = {
        "en-IN": "English (Indian English)",
        "hi-IN": "Hindi (हिन्दी)",
        "ta-IN": "Tamil (தமிழ்)",
        "te-IN": "Telugu (తెలుగు)",
        "hinglish": "natural conversational Hinglish (Hindi + English mix)",
    }
    if lang_mode in lang_map:
        target = lang_map[lang_mode]
        lang_rule = (
            f"\nLANGUAGE DIRECTIVE:\n"
            f"RESPOND IN {target}. YOU MUST RESPOND UNMISTAKABLY IN {target}. "
            f"Keep product brand names accurate while speaking naturally in {target}."
        )
    else:
        lang_rule = (
            "\nDYNAMIC MULTILINGUAL RULE:\n"
            "- You support English, Hindi, Tamil, Telugu, and code-switched speech (Hinglish, Tanglish, Tenglish).\n"
            "- Detect the language of the customer's LATEST utterance independently of earlier turns.\n"
            "- If the customer switches languages mid-session (for example, English in turn 1 and Hindi, Tamil, or Telugu in turn 2), "
            "IMMEDIATELY switch and respond in that new language. Never stay stuck in the previous turn's language."
        )
    return BASE_INSTRUCTION + lang_rule


class AssistRequest(BaseModel):
    reason: str
    assistance_type: str = "aisle_escort"
    requested_item: str = ""
    target_aisle: str = ""
    current_zone: str = "Main Entrance"


@app.get("/health")
async def health():
    return {"status": "ok", "project": PROJECT_ID, "location": LOCATION, "model": MODEL_ID}


@app.post("/api/notify-coworker")
async def notify_coworker(req: AssistRequest):
    return handoff_to_associate(
        reason=req.reason,
        assistance_type=req.assistance_type,
        requested_item=req.requested_item,
        target_aisle=req.target_aisle,
        current_zone=req.current_zone,
    )


@app.websocket("/ws/voice")
async def voice_relay(ws: WebSocket):
    await ws.accept()
    initial_lang = ws.query_params.get("lang", "auto")

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Aoede")
            )
        ),
        system_instruction=types.Content(
            parts=[types.Part.from_text(text=build_system_instruction(initial_lang))]
        ),
        tools=[types.Tool(function_declarations=FUNCTION_DECLARATIONS)],
        input_audio_transcription=types.AudioTranscriptionConfig(
            language_codes=["en-IN", "hi-IN", "ta-IN", "te-IN"],
            custom_vocabulary=[
                "StoreMate", "Sony", "boAt", "JBL", "Philips", "Prestige",
                "Samsung", "Nike", "aisle", "kahan", "kitna", "milega",
                "chahiye", "dikhao", "evvalavu", "enga", "irukku", "ekkada",
                "entha", "undi", "kavali"
            ],
        ),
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
                        elif msg["type"] == "set_language":
                            new_lang = msg.get("lang", "auto")
                            new_prompt = build_system_instruction(new_lang)
                            if hasattr(session, "send_context_update"):
                                await session.send_context_update(
                                    system_instruction=new_prompt
                                )
                            else:
                                await session.send_realtime_input(
                                    text=f"[System instruction update: {new_prompt}]"
                                )
                            await ws.send_json(
                                {"type": "language_updated", "lang": new_lang}
                            )
                except WebSocketDisconnect:
                    pass

            async def gemini_to_client():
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
                            if sc.turn_complete:
                                await ws.send_json({"type": "turn_complete"})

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
