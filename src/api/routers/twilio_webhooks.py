"""Twilio webhooks for inbound voice calls."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, Form, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from loguru import logger

from src.api.deps import (
    get_backend_client,
    get_conversation_engine,
    get_elevenlabs_client,
    get_settings_dep,
    get_twilio_client,
    rate_limit_webhook,
)
from src.config import Settings, get_settings
from src.core.conversation.engine import ConversationEngine
from src.core.conversation.handlers import execute_tool_call
from src.core.services.backend_client import BackendClient
from src.core.services.elevenlabs import ElevenLabsClient
from src.core.services.openai_realtime import RealtimeSession
from src.core.services.twilio_client import TwilioClient

router = APIRouter(prefix="/twilio", tags=["twilio"])

TERMINAL_STATUSES = {"completed", "failed", "busy", "no-answer", "canceled"}
TWIML_CONTENT_TYPE = "application/xml"


def _signed_url(request: Request, settings: Settings) -> str:
    if settings.public_base_url:
        base = settings.public_base_url.rstrip("/")
        query = f"?{request.url.query}" if request.url.query else ""
        return f"{base}{request.url.path}{query}"
    return str(request.url)


def _action_url(request: Request, settings: Settings) -> str:
    query = f"?{request.url.query}" if request.url.query else ""
    if settings.public_base_url:
        return f"{settings.public_base_url.rstrip('/')}{request.url.path}{query}"
    return f"{request.url_for('twilio_incoming_call')}{query}"


def _request_value(request: Request, form_data: dict[str, str], *names: str) -> str:
    lower_form = {key.lower(): value for key, value in form_data.items()}
    lower_query = {key.lower(): value for key, value in request.query_params.items()}
    for name in names:
        key = name.lower()
        value = lower_form.get(key) or lower_query.get(key)
        if value:
            return str(value).strip()
    return ""


async def _build_play_url(
    *,
    text: str,
    call_id: str,
    settings: Settings,
    engine: ConversationEngine,
    elevenlabs_client: ElevenLabsClient,
) -> str | None:
    if not text or not settings.public_base_url:
        return None

    voice_id = None
    session = await engine.sessions.get(call_id)
    if session is not None:
        preferred_language = session.preferred_language or session.agent_config.default_greeting_language or session.agent_config.language
        voice_id = session.agent_config.language_voice_map.get((preferred_language or "en").lower())

    try:
        audio_bytes = await elevenlabs_client.synthesize_audio_bytes(text, voice_id=voice_id)
    except Exception:  # noqa: BLE001
        logger.bind(call_id=call_id).warning("ElevenLabs synthesis failed for Twilio playback")
        return None

    audio_id = ElevenLabsClient.cache_audio_bytes(audio_bytes)
    return f"{settings.public_base_url.rstrip('/')}/api/v1/voice/cache/{audio_id}"


@router.post("/webhook/incoming", name="twilio_incoming_call")
async def incoming_call(
    request: Request,
    _: None = Depends(rate_limit_webhook),
    settings: Settings = Depends(get_settings_dep),
    engine: ConversationEngine = Depends(get_conversation_engine),
    twilio_client: TwilioClient = Depends(get_twilio_client),
    elevenlabs_client: ElevenLabsClient = Depends(get_elevenlabs_client),
    backend_client: BackendClient = Depends(get_backend_client),
    agent_id: str | None = Query(default=None),
    CallSid: str = Form(""),
    From: str = Form(""),
    To: str = Form(""),
    SpeechResult: str = Form(""),
) -> Response:
    call_id = CallSid.strip() or "unknown-call"
    action_url = _action_url(request, settings)

    try:
        form_data = {k: str(v) for k, v in (await request.form()).items()}
        call_id = _request_value(
            request,
            form_data,
            "CallSid",
            "callSid",
            "call_sid",
            "sid",
            "s_id",
            "StreamSid",
            "streamSid",
        ) or call_id
        from_number = _request_value(request, form_data, "From", "from") or From
        to_number = _request_value(request, form_data, "To", "to") or To
        speech_text = (_request_value(request, form_data, "SpeechResult", "speechResult") or SpeechResult).strip()

        if settings.twilio_validate_signature:
            signature = request.headers.get("X-Twilio-Signature", "")
            valid = twilio_client.verify_signature(
                auth_token=settings.twilio_auth_token,
                signature=signature,
                url=_signed_url(request, settings),
                params=form_data,
            )
            if not valid:
                logger.bind(call_id=call_id).warning("Rejected Twilio webhook: invalid signature")
                return Response(content="Invalid Twilio signature", status_code=403)

        logger.bind(call_id=call_id).info(
            "Twilio inbound webhook",
            has_speech=bool(speech_text),
            from_number=from_number,
            to_number=to_number,
        )

        if not await engine.has_session(call_id):
            resolved_agent_id = agent_id or await backend_client.resolve_agent_id_for_inbound(to_number)

            # Realtime API path — return <Connect><Stream> immediately,
            # session is initialised inside the WebSocket handler.
            if settings.use_realtime_api and settings.public_base_url:
                ws_url = f"{settings.public_base_url.rstrip('/').replace('https://', 'wss://').replace('http://', 'ws://')}/api/v1/twilio/media-stream"
                if agent_id:
                    ws_url += f"?agent_id={agent_id}"
                # Store agent resolution so the WS handler can look it up by call_id
                engine_state = getattr(engine, "_pending_agent_ids", None)
                if engine_state is None:
                    engine._pending_agent_ids = {}
                engine._pending_agent_ids[call_id] = resolved_agent_id
                twiml = twilio_client.build_media_stream_twiml(websocket_url=ws_url)
                return Response(content=twiml, media_type=TWIML_CONTENT_TYPE)

            greeting = await engine.start_session(
                call_id=call_id,
                agent_id=resolved_agent_id,
                caller_number=from_number,
                called_number=to_number,
                synthesize_greeting_audio=False,
            )
            if greeting.get("action") == "hangup":
                play_url = await _build_play_url(
                    text=greeting["text"],
                    call_id=call_id,
                    settings=settings,
                    engine=engine,
                    elevenlabs_client=elevenlabs_client,
                )
                await engine.end_call(call_id)
                twiml = twilio_client.build_action_twiml(
                    action={"action": "hangup", "text_to_speak": greeting["text"], "transfer_number": None},
                    action_url=action_url,
                    play_url=play_url,
                )
                return Response(content=twiml, media_type=TWIML_CONTENT_TYPE)

            if not speech_text:
                play_url = await _build_play_url(
                    text=greeting["text"],
                    call_id=call_id,
                    settings=settings,
                    engine=engine,
                    elevenlabs_client=elevenlabs_client,
                )
                twiml = twilio_client.build_gather_twiml(
                    text=greeting["text"],
                    action_url=action_url,
                    play_url=play_url,
                )
                return Response(content=twiml, media_type=TWIML_CONTENT_TYPE)

        if not speech_text:
            play_url = await _build_play_url(
                text="I did not catch that. Please go ahead.",
                call_id=call_id,
                settings=settings,
                engine=engine,
                elevenlabs_client=elevenlabs_client,
            )
            twiml = twilio_client.build_gather_twiml(
                text="I did not catch that. Please go ahead.",
                action_url=action_url,
                play_url=play_url,
            )
            return Response(content=twiml, media_type=TWIML_CONTENT_TYPE)

        action = await engine.process_user_input(call_id=call_id, transcribed_text=speech_text, agent_id=agent_id)
        play_url = await _build_play_url(
            text=str(action.get("text_to_speak") or ""),
            call_id=call_id,
            settings=settings,
            engine=engine,
            elevenlabs_client=elevenlabs_client,
        )
        twiml = twilio_client.build_action_twiml(action=action, action_url=action_url, play_url=play_url)

        if action.get("action") == "hangup":
            await engine.end_call(call_id)

        return Response(content=twiml, media_type=TWIML_CONTENT_TYPE)
    except Exception:  # noqa: BLE001
        logger.bind(call_id=call_id).exception("Twilio incoming webhook failed")
        play_url = await _build_play_url(
            text="Sorry, something went wrong. Please try again.",
            call_id=call_id,
            settings=settings,
            engine=engine,
            elevenlabs_client=elevenlabs_client,
        )
        fallback = twilio_client.build_gather_twiml(
            text="Sorry, something went wrong. Please try again.",
            action_url=action_url,
            play_url=play_url,
        )
        return Response(content=fallback, media_type=TWIML_CONTENT_TYPE)


@router.post("/webhook/status")
async def call_status(
    request: Request,
    __: None = Depends(rate_limit_webhook),
    engine: ConversationEngine = Depends(get_conversation_engine),
    CallSid: str = Form(""),
    CallStatus: str = Form(""),
    CallDuration: str = Form(""),
) -> dict[str, str]:
    form_data = {k: str(v) for k, v in (await request.form()).items()}
    call_id = _request_value(
        request,
        form_data,
        "CallSid",
        "callSid",
        "call_sid",
        "sid",
        "s_id",
        "StreamSid",
        "streamSid",
    ) or CallSid.strip()
    status = (_request_value(request, form_data, "CallStatus", "callStatus", "status") or CallStatus).strip().lower()
    duration = _request_value(request, form_data, "CallDuration", "callDuration", "duration") or CallDuration
    if status in TERMINAL_STATUSES:
        await engine.end_call(call_id)
        logger.bind(call_id=call_id).info("Twilio call ended", status=status, duration=duration)
    return {"status": status or "unknown"}


@router.post("/webhook/diagnostic")
async def diagnostic_call(
    twilio_client: TwilioClient = Depends(get_twilio_client),
) -> Response:
    twiml = twilio_client.build_diagnostic_twiml(
        "This is a Twilio diagnostic call. If you hear this message, call audio is working.",
    )
    return Response(content=twiml, media_type=TWIML_CONTENT_TYPE)


@router.websocket("/media-stream")
async def media_stream(
    websocket: WebSocket,
    agent_id: str | None = None,
) -> None:
    """Twilio Media Stream WebSocket — bridges audio to OpenAI Realtime API.

    Twilio connects here after the incoming_call handler returns
    <Connect><Stream url="wss://.../media-stream"/>. Audio flows
    bidirectionally in g711_ulaw format with zero transcoding.
    """
    await websocket.accept()

    settings = get_settings()
    app = websocket.app
    engine: ConversationEngine = getattr(app.state, "conversation_engine", None)

    stream_sid: str = ""
    call_id: str = ""
    from_number: str = ""
    to_number: str = ""
    realtime: RealtimeSession | None = None
    transfer_number: str | None = None

    async def _bridge_twilio_to_openai() -> None:
        nonlocal stream_sid, call_id, from_number, to_number, realtime

        try:
            async for raw in websocket.iter_text():
                msg = json.loads(raw)
                event = msg.get("event")

                if event == "start":
                    start = msg.get("start", {})
                    stream_sid = start.get("streamSid", "")
                    call_sid = start.get("callSid", "")
                    call_id = call_sid or stream_sid
                    custom = start.get("customParameters", {})
                    from_number = custom.get("from", "")
                    to_number = custom.get("to", "")

                    resolved_agent_id = agent_id
                    if engine and not resolved_agent_id:
                        pending = getattr(engine, "_pending_agent_ids", {})
                        resolved_agent_id = pending.pop(call_id, None)

                    # Fetch agent config and build system prompt
                    backend = getattr(app.state, "backend_client", None)
                    agent_config = None
                    system_prompt = "You are an AI phone receptionist. Keep replies short."
                    greeting_text = "Hello, how can I help you today?"
                    voice = settings.openai_realtime_voice

                    if backend:
                        try:
                            agent_config = await backend.fetch_agent_config(resolved_agent_id)
                            from src.core.conversation import prompts
                            system_prompt = prompts.build_system_prompt(agent_config)
                            greeting_text = agent_config.greeting or greeting_text
                            lang = (agent_config.default_greeting_language or "en").lower()
                            voice = agent_config.language_voice_map.get(lang, settings.openai_realtime_voice)
                        except Exception:
                            logger.warning("Failed to fetch agent config for Realtime session", call_id=call_id)

                    if engine:
                        await engine.start_session(
                            call_id=call_id,
                            agent_id=resolved_agent_id,
                            caller_number=from_number,
                            called_number=to_number,
                            synthesize_greeting_audio=False,
                        )

                    realtime = RealtimeSession(
                        api_key=settings.openai_api_key,
                        model=settings.openai_realtime_model,
                        system_prompt=system_prompt,
                        voice=voice,
                    )
                    await realtime.connect()
                    asyncio.create_task(_bridge_openai_to_twilio(realtime, agent_config))
                    logger.bind(call_id=call_id).info("Realtime session started", agent_id=resolved_agent_id)

                elif event == "media" and realtime:
                    payload = msg.get("media", {}).get("payload", "")
                    if payload:
                        await realtime.send_audio(payload)

                elif event == "stop":
                    break

        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("Twilio→OpenAI bridge error", call_id=call_id)
        finally:
            if realtime:
                await realtime.close()
            if engine and call_id:
                await engine.end_call(call_id)

    async def _bridge_openai_to_twilio(
        session: RealtimeSession,
        agent_config: object,
    ) -> None:
        nonlocal transfer_number

        backend = getattr(app.state, "backend_client", None)
        session_state: dict = {}
        if engine:
            sess = await engine.sessions.get(call_id)
            if sess:
                session_state = sess.state

        try:
            async for event in session.events():
                etype = event.get("type", "")

                if etype == "response.audio.delta":
                    delta = event.get("delta", "")
                    if delta and stream_sid:
                        await websocket.send_text(json.dumps({
                            "event": "media",
                            "streamSid": stream_sid,
                            "media": {"payload": delta},
                        }))

                elif etype == "input_audio_buffer.speech_started":
                    # Barge-in: stop playing current audio
                    if stream_sid:
                        await websocket.send_text(json.dumps({
                            "event": "clear",
                            "streamSid": stream_sid,
                        }))

                elif etype == "response.function_call_arguments.done":
                    tool_name = event.get("name", "")
                    call_item_id = event.get("call_id", "")
                    try:
                        arguments = json.loads(event.get("arguments", "{}"))
                    except json.JSONDecodeError:
                        arguments = {}

                    # Send acknowledgement immediately while tool executes
                    _ACK = {
                        "submit_booking": "Let me confirm that booking for you...",
                        "track_booking": "Let me check that booking status...",
                        "modify_booking": "Let me update that booking...",
                        "cancel_booking": "Let me process that cancellation...",
                        "transfer_to_human": "Transferring you now, please hold...",
                    }
                    if tool_name in _ACK:
                        await session.send_acknowledgement(_ACK[tool_name])

                    # Execute tool
                    try:
                        result = await execute_tool_call(
                            tool_name=tool_name,
                            arguments=arguments,
                            backend_client=backend,
                            agent_config=agent_config,
                            session_state=session_state,
                        )
                    except Exception:
                        logger.exception("Tool execution failed in Realtime session", tool=tool_name)
                        result = {"status": "error", "message": "Something went wrong. Please try again."}

                    await session.send_tool_result(call_item_id, result)

                    # Handle terminal actions
                    if tool_name == "transfer_to_human":
                        transfer_number = result.get("transfer_number")
                    elif tool_name == "end_call":
                        await websocket.close()
                        break

                elif etype == "error":
                    logger.error("OpenAI Realtime error", error=event.get("error"), call_id=call_id)

        except Exception:
            logger.exception("OpenAI→Twilio bridge error", call_id=call_id)

    await _bridge_twilio_to_openai()
