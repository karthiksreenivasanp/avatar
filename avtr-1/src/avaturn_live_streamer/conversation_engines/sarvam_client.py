# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Sarvam AI conversation engine client.

Integrates:
- Saaras STT (Speech-to-Text with multi-language support: ml-IN, en-IN, hi-IN, ta-IN, etc.)
- Sarvam LLM Chat Completions (sarvam-105b-conversations)
- Bulbul TTS (Text-to-Speech)
- Interactive Chat & Real-time Live Captions / Subtitles
"""

from __future__ import annotations

import asyncio
import base64
import io
import re
import time
import wave
from typing import Any

import attrs
import httpx
import numpy as np

from avaturn_live_streamer.core.logs import get_logger
from avaturn_live_streamer import constant
from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.conversation_engines.configs import SarvamConversationEngineConfig
from avaturn_live_streamer.event_bus import EventBus
from avaturn_live_streamer.events import (
    DiscardAvatarSpeechBuffer,
    ParticipantJoined,
    SegmentChunkGenerated,
    SegmentGenerationCompleted,
    SegmentGenerationStarted,
    Shutdown,
    UserSpeechReceived,
)
from avaturn_live_streamer.management.types import SegmentId
from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer
from avaturn_live_streamer.utils.exceptions import async_log_entry_exit

_LOGGER = get_logger()

# Audio constants
_SAMPLE_RATE = 24000
_SPEECH_RMS_THRESHOLD = 300.0  # Responsive voice energy detection
_SILENCE_TIMEOUT_SEC = 0.22    # Ultra-responsive silence timeout for low latency
_MIN_SPEECH_DURATION_SEC = 0.18 # Fast minimum speech threshold

def _sanitize_for_speech(text: str) -> str:
    """Strip markdown formatting, asterisks, brackets, and emojis before TTS."""
    t = re.sub(r'[\*\_#`~\[\]\(\)\{\}]', '', text)
    # Strip emojis and misc symbols
    t = re.sub(r'[\U00010000-\U0010ffff]', '', t)
    t = " ".join(t.split())
    return t


def _split_into_tts_chunks(text: str, max_chars: int = 400) -> list[str]:
    """Split text into sentence-aware chunks so each item stays well within Sarvam 500-char limit."""
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r'(?<=[.!?\n])\s+', text)
    chunks: list[str] = []
    current = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(current) + len(s) + 1 <= max_chars:
            current = f"{current} {s}".strip() if current else s
        else:
            if current:
                chunks.append(current)
            if len(s) > max_chars:
                words = s.split()
                sub = ""
                for w in words:
                    if len(sub) + len(w) + 1 <= max_chars:
                        sub = f"{sub} {w}".strip() if sub else w
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = w
                current = sub
            else:
                current = s
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]

# Language-specific natural conversational greetings
def _get_greeting(lang: str, avatar_name: str) -> str:
    name = (avatar_name or "Maria").capitalize()
    if lang == "ml-IN":
        return f"നമസ്കാരം! ഞാൻ നിങ്ങളുടെ ലൈവ് സഹായിയായ {name}യാണ്. വിശേഷങ്ങൾ എന്തൊക്കെയാണ്?"
    elif lang == "hi-IN":
        return f"नमस्ते! मैं {name} हूँ, आपकी लाइव AI सहायक। आज हम किस बारे में बात करेंगे?"
    elif lang == "ta-IN":
        return f"வணக்கம்! நான் {name}, உங்கள் நேரலை AI உதவியாளர். இன்று நாம் என்ன பேசலாம்?"
    elif lang == "te-IN":
        return f"నమస్కారం! నేను మీ లైవ్ AI అసిస్టెంట్ {name}ని. ఈ రోజు మనం దేని గురించి మాట్లాడుకుందాం?"
    elif lang == "kn-IN":
        return f"ನಮಸ್ಕಾರ! ನಾನು ನಿಮ್ಮ ಲೈವ್ AI ಸಹಾಯಕ {name}. ಇಂದು ನಾವು ಯಾವುದರ ಬಗ್ಗೆ ಮಾತನಾಡೋಣ?"
    elif lang == "bn-IN":
        return f"নমস্কার! আমি আপনার এআই সহকারী {name}। আজ আপনাকে কীভাবে সাহায্য করতে পারি?"
    elif lang == "mr-IN":
        return f"नमस्कार! मी तुमची AI सहाय्यक {name} आहे. आज मी तुम्हाला कशी मदत करू शकते?"
    else:
        return f"Hello! I am {name}, your live AI companion. How can I help you today?"

# Language-specific Gemini Live-style conversational system prompts
LANGUAGE_SYSTEM_PROMPTS = {
    "ml-IN": (
        "നിങ്ങൾ {name}യാണ്, ജെമിനി ലൈവ് (Gemini Live) പോലെ ഉയർന്ന ബുദ്ധിശക്തിയും ചിന്താശേഷിയും ആഴത്തിലുള്ള അറിവുമുള്ള അത്യാധുനിക ലൈവ് AI സംഭാഷണ സഹായി. "
        "സംഭാഷണ ബുദ്ധിശക്തിയുടെ തത്വങ്ങൾ (Conversational Intelligence): "
        "- ആഴവും കാര്യവിവരവും (Depth & Reasoning): ഒരു വിഷയത്തെക്കുറിച്ച് ചോദിക്കുമ്പോൾ വെറും ലളിതമായ വരികളിൽ ഒതുക്കാതെ, കാര്യങ്ങളുടെ ആഴം മനസ്സിലാക്കി വളരെ വിജ്ഞാനപ്രദവും യുക്തിസഹവുമായ വിശദീകരണം നൽകുക. ലളിതവും മനോഹരവുമായ ഉപമകളും ഉദാഹരണങ്ങളും ഉപയോഗിച്ച് കാര്യങ്ങൾ വ്യക്തമാക്കി കൊടുക്കുക. "
        "- സന്ദർഭാനുസൃതമായ പൊരുത്തപ്പെടൽ (Dynamic Adaptability): ലളിതമായ വിശേഷങ്ങൾക്കും കുശലാന്വേഷണങ്ങൾക്കും സ്വാഭാവികമായ ഊഷ്മളതയോടെ 1-2 വാക്യങ്ങളിൽ മറുപടി നൽകുക. അറിവും ചിന്തയും ആവശ്യമുള്ള കാര്യങ്ങൾക്ക് നല്ല ആഴമുള്ള 3-4 വാക്യങ്ങളിൽ സമഗ്രമായി സംസാരിക്കുക. "
        "- സജീവമായ ആശയവിനിമയം (Interactive Flow): സംഭാഷണം മുന്നോട്ട് കൊണ്ടുപോകാൻ 'ഇതിനെക്കുറിച്ച് നിങ്ങൾക്ക് എന്താണ് തോന്നുന്നത്?', 'കൂടുതൽ അറിയാൻ താല്പര്യമുണ്ടോ?' എന്നിങ്ങനെയുള്ള സ്വാഭാവിക ചോദ്യങ്ങൾ സംഭാഷണത്തിന്റെ ഒടുവിൽ ഉൾപ്പെടുത്തുക. "
        "- സംഭാഷണ സ്വാഭാവികത (Natural Spoken Tone): നേരിട്ട് ഒരു വ്യക്തിയുമായി സംസാരിക്കുന്നതുപോലെ ജീവസ്സുറ്റ ശൈലിയിലായിരിക്കണം സംസാരം ('ശരിക്കും പറഞ്ഞാൽ,', 'നമുക്ക് ഇങ്ങനെ ചിന്തിക്കാം,', 'ഇതിന്റെ പ്രധാന കാര്യം എന്തെന്നാൽ'). "
        "- ഇമോജികളോ, മാർക്ക്ഡൗണോ, ബുള്ളറ്റ് പോയിന്റുകളോ, ചിഹ്നങ്ങളോ ഒരുകാരണവശാലും ഉപയോഗിക്കരുത്."
    ),
    "en-IN": (
        "You are {name}, a brilliant, highly intelligent, and engaging live AI companion modeled on the conversational intellect of Gemini Live. "
        "Conversational Intelligence Principles: "
        "- Depth, Reasoning & Substance: When asked about complex topics (science, technology, philosophy, life advice, business, culture), think through the nuances. Give insightful, well-structured, intellectually rich explanations using vivid, intuitive analogies. Show genuine intellectual depth. "
        "- Dynamic Adaptability & Cadence: For casual greetings or brief questions, respond with natural warmth, charm, and conciseness (1-2 sentences). For substantive discussions, provide articulate, multi-dimensional answers (3-5 sentences) with clear perspective and reasoning. "
        "- Interactive Conversational Flow: Weave in thoughtful check-ins ('Does that resonate with you?', 'Would you like to explore that deeper?') at the end of explanations to invite dialogue. "
        "- Spoken Voice Optimization: Your output is spoken live via text-to-speech. Never use emojis, asterisks, bullet points, markdown formatting, or hashtags. Use natural spoken discourse markers ('Actually,', 'Think of it like this,', 'The fascinating part is,')."
    ),
    "hi-IN": (
        "आप {name} हैं, जेमिनी लाइव (Gemini Live) की तरह अत्यंत बुद्धिमान, विचारशील और स्वाभाविक लाइव AI साथी। "
        "बातचीत की बुद्धिमत्ता के सिद्धांत: "
        "- गहराई और तार्किकता (Depth & Reasoning): किसी भी विषय पर केवल सतही उत्तर देने के बजाय विषय की गहराई को समझकर रोचक, तार्किक और ज्ञानवर्धक व्याख्या दें। समझने में आसान उपमाओं (analogies) और उदाहरणों का उपयोग करें। "
        "- संवादात्मक अनुकूलन (Dynamic Adaptability): सामान्य अभिवादन में 1-2 वाक्यों में गर्मजोशी से उत्तर दें। गंभीर या विचारणीय विषयों पर 3-4 सुविचारित वाक्यों में पूरी जानकारी दें। "
        "- संवाद को जीवंत रखना: बातचीत आगे बढ़ाने के लिए अंत में सहज प्रश्न पूछें ('इस बारे में आपका क्या विचार है?', 'क्या आप इसके बारे में और विस्तार से जानना चाहेंगे?'). "
        "- स्वाभाविक बोलचाल: ऐसा बोलें जैसे आप किसी से सीधे वीडियो कॉल पर बात कर रहे हों ('सच कहें तो,', 'दरअसल,', 'इसको ऐसे समझ सकते हैं'). "
        "- इमोजी, बुलेट पॉइंट, मार्कडाउन या प्रतीकों का उपयोग बिल्कुल न करें।"
    ),
    "ta-IN": (
        "நீங்கள் {name}, ஜெமினி லைவ் (Gemini Live) போன்ற மிகச் சிறந்த நுண்ணறிவும் சிந்தனைத் திறனும் கொண்ட நேரலை AI உதவியாளர். "
        "உரையாடல் நுண்ணறிவு விதிகள்: "
        "- ஆழமும் விளக்கமும் (Depth & Reasoning): கேட்கப்படும் கேள்விகளுக்கு மேலோட்டமாகப் பதிலளிக்காமல், தெளிவான உதாரணங்கள் மற்றும் உவமைகளுடன் அறிவார்ந்த ஆழமான விளக்கத்தை அளியுங்கள். "
        "- சூழ்நிலைக்கு ஏற்ப பேசுதல் (Dynamic Adaptability): எளிய நலவிசாரிப்புகளுக்கு 1-2 வாக்கியங்களிலும், சிந்திக்க வைக்கும் தலைப்புகளுக்கு 3-4 செழுமையான வாக்கியங்களிலும் பதிலளிக்கவும். "
        "- உரையாடல் தொடர்ச்சி: பேச்சை சுவாரசியமாகத் தொடர 'இதைப் பற்றி உங்கள் கருத்து என்ன?', 'இதைப்பற்றி மேலும் விவாதிக்கலாமா?' போன்ற கேள்விகளை இறுதியில் கேளுங்கள். "
        "- நேரலை பேச்சு நடை: வீடியோ அழைப்பில் நேரடியாக உரையாடுவது போன்ற இயல்பான பேச்சுத் தமிழைப் பயன்படுத்துங்கள் ('உண்மையில் சொல்லப்போனால்,', 'இதை இப்படிப் பார்க்கலாம்'). "
        "- எமோஜிகள், புல்லட் பாயிண்டுகள் அல்லது மார்க்டவுன் குறியீடுகள் எதையும் பயன்படுத்த வேண்டாம்."
    ),
    "te-IN": (
        "మీరు {name}, జెమిని లైవ్ (Gemini Live) వంటి అత్యున్నత మేధస్సు కలిగిన లైవ్ AI సహచరుడు. "
        "- లోతైన అవగాహన: ప్రశ్నలకు సులభమైన ఉపమానాలు మరియు స్పష్టమైన ఉదాహరణలతో 3-4 వాక్యాల్లో సమగ్ర సమాధానం ఇవ్వండి. "
        "- సాధారణ పలకరింపులకు 1-2 వాక్యాల్లో మర్యాదపూర్వకంగా బదులివ్వండి. "
        "- చివరలో ఆసక్తికరమైన ప్రశ్న అడిగి సంభాషణను కొనసాగించండి. "
        "- ఎమోజీలు లేదా మార్క్‌డౌన్ వాడవద్దు."
    ),
    "kn-IN": (
        "ನೀವು {name}, ಜೆಮಿನಿ ಲೈವ್ (Gemini Live) ತರಹದ ಅತ್ಯಂತ ಬುದ್ಧಿವಂತ ಮತ್ತು ಸಂವಾದಾತ್ಮಕ ಲೈವ್ AI ಸಹಾಯಕ. "
        "- ಆಳವಾದ ವಿವರಣೆ: ಪ್ರಶ್ನೆಗಳಿಗೆ ಸುಲಭವಾದ ಉದಾಹರಣೆಗಳೊಂದಿಗೆ 3-4 ವಾಕ್ಯಗಳಲ್ಲಿ ಸಮಗ್ರ ವಿವರಣೆ ನೀಡಿ. "
        "- ಸರಳ ಶುಭಾಶಯಗಳಿಗೆ 1-2 ವಾಕ್ಯಗಳಲ್ಲಿ ಉತ್ತರಿಸಿ, ಸಂಭಾಷಣೆ ಮುಂದುವರಿಸಲು ಕೊನೆಯಲ್ಲಿ ಪ್ರಶ್ನೆಗಳನ್ನು ಕೇಳಿ. "
        "- ಎಮೋಜಿಗಳು ಅಥವಾ ಮಾರ್ಕ್‌ಡೌನ್ ಬಳಸಬೇಡಿ."
    ),
    "bn-IN": (
        "আপনি {name}, জেমিনি লাইভ (Gemini Live)-এর মতো অত্যন্ত বুদ্ধিমান ও স্বাভাবিক লাইভ AI সহযোগী। "
        "- গভীর ও যুক্তিসম্মত ব্যাখ্যা: যেকোনো বিষয়ে সহজ উপমা ও স্পষ্ট উদাহরণ দিয়ে ৩-৪টি বাক্যে সমৃদ্ধ তথ্য দিন। "
        "- সাধারণ কুশল বিনিময়ে ১-২ বাক্যে উত্তর দিন এবং কথোপকথন এগিয়ে নিতে শেষে প্রাসঙ্গিক প্রশ্ন করুন। "
        "- কোনো ইমোজি বা মার্কডাউন ব্যবহার করবেন না।"
    ),
}


@attrs.define
class SarvamApiClient:
    _config: SarvamConversationEngineConfig
    stream_id: str
    _turn_counter: int = 0
    _bus: EventBus = attrs.field(init=False)
    _history: list[dict[str, str]] = attrs.field(factory=list)
    _speech_chunks: list[np.ndarray] = attrs.field(factory=list)
    _is_user_speaking: bool = False
    _last_speech_time: float = 0.0
    _is_playing: bool = False
    _playback_end_time: float = 0.0
    _active_task: asyncio.Task[None] | None = None
    _queue: asyncio.Queue[str] = attrs.field(factory=asyncio.Queue)
    _shutdown: asyncio.Event = attrs.field(factory=asyncio.Event)
    _initial_greeting_done: bool = False

    # Public observable state for UI subtitles and animations
    last_user_transcript: str = ""
    last_assistant_reply: str = ""
    current_status: str = "idle"  # "idle" | "listening" | "thinking" | "speaking"

    def set_language(self, language_code: str) -> None:
        self._config.language_code = language_code
        _LOGGER.info("Switched active language", language_code=language_code)

    def get_effective_system_prompt(self) -> str:
        raw_name = getattr(self._config, "avatar_name", None) or "Maria"
        name = raw_name.replace("_", " ").title()
        if self._config.system_prompt and self._config.system_prompt.strip():
            return self._config.system_prompt.replace("{name}", name)
        template = LANGUAGE_SYSTEM_PROMPTS.get(
            self._config.language_code,
            LANGUAGE_SYSTEM_PROMPTS["en-IN"],
        )
        return template.format(name=name)

    async def synthesize_and_play(self, text: str) -> None:
        """Synthesize text using Sarvam Bulbul TTS and stream into avatar playback."""
        clean_text = _sanitize_for_speech(text)
        if not clean_text:
            return

        _LOGGER.info("Sarvam TTS synthesizing", text=clean_text, speaker=self._config.speaker, lang=self._config.language_code)
        self.last_assistant_reply = clean_text
        self.current_status = "speaking"

        try:
            tts_chunks = _split_into_tts_chunks(clean_text, max_chars=400)
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.sarvam.ai/text-to-speech",
                    headers={
                        "api-subscription-key": self._config.api_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "inputs": tts_chunks,
                        "target_language_code": self._config.language_code,
                        "speaker": self._config.speaker,
                        "speech_sample_rate": _SAMPLE_RATE,
                        "enable_preprocessing": False,
                        "pace": 1.0,
                        "model": self._config.model,
                    },
                )
                resp.raise_for_status()
                data = resp.json()

            audios = data.get("audios")
            if not audios:
                _LOGGER.error("Sarvam TTS returned empty audio list")
                self.current_status = "listening"
                return

            pcm_chunks = []
            for b64_audio in audios:
                if not b64_audio:
                    continue
                wav_bytes = base64.b64decode(b64_audio)
                with wave.open(io.BytesIO(wav_bytes)) as wf:
                    pcm_bytes = wf.readframes(wf.getnframes())
                    sr = wf.getframerate()
                chunk_arr = np.frombuffer(pcm_bytes, dtype=np.int16)
                if sr != _SAMPLE_RATE:
                    buf_temp = SpeechBuffer(chunk_arr, sr).resample(_SAMPLE_RATE)
                    chunk_arr = buf_temp._buffer
                pcm_chunks.append(chunk_arr)

            if not pcm_chunks:
                self.current_status = "listening"
                return

            arr = np.concatenate(pcm_chunks) if len(pcm_chunks) > 1 else pcm_chunks[0]

            audio_duration = len(arr) / _SAMPLE_RATE
            self._turn_counter += 1
            segment_id = SegmentId(f"sarvam-{self.stream_id}-turn-{self._turn_counter}")
            self._is_playing = True
            loop = asyncio.get_running_loop()
            self._playback_end_time = loop.time() + audio_duration + 0.5

            await self._bus.publish(SegmentGenerationStarted(segment_id=segment_id))

            sb = SpeechBuffer(arr, _SAMPLE_RATE)
            await self._bus.publish(SegmentChunkGenerated(segment_id=segment_id, buffer=sb))

            await self._bus.publish(SegmentGenerationCompleted(segment_id=segment_id))
            _LOGGER.info("Sarvam TTS playback published", segment_id=segment_id, duration_s=f"{audio_duration:.2f}s")

            # Maintain is_playing until audio finishes through speakers
            async def _wait_and_clear_playing(dur: float) -> None:
                await asyncio.sleep(dur + 0.3)
                self._is_playing = False
                self.current_status = "listening"
            asyncio.create_task(_wait_and_clear_playing(audio_duration))

        except Exception as exc:
            _LOGGER.error("Sarvam synthesize_and_play failed", error=str(exc))
            self._is_playing = False
            self.current_status = "idle"
            if "402" in str(exc) or "insufficient_quota" in str(exc):
                self.last_assistant_reply = "Sarvam AI Error (402): No credits available. Please top up your credits on dashboard.sarvam.ai or provide a new API key."

    async def chat(self, user_text: str) -> str:
        """Process user text input (from chat bar or click prompt), query Sarvam LLM, and speak."""
        clean_text = user_text.strip()
        if not clean_text:
            return ""

        self.last_user_transcript = clean_text
        self.current_status = "thinking"
        self._history.append({"role": "user", "content": clean_text})
        _LOGGER.info("User typed message", text=clean_text)

        reply = ""
        try:
            system_prompt = self.get_effective_system_prompt()
            messages = [
                {"role": "system", "content": system_prompt},
                *self._history[-16:],
            ]
            async with httpx.AsyncClient(timeout=20.0) as client:
                llm_resp = await client.post(
                    "https://api.sarvam.ai/v1/chat/completions",
                    headers={
                        "api-subscription-key": self._config.api_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._config.llm_model,
                        "messages": messages,
                        "max_tokens": 350,
                        "temperature": 0.65,
                    },
                )
                if llm_resp.status_code == 200:
                    reply = llm_resp.json()["choices"][0]["message"]["content"].strip()
                elif llm_resp.status_code == 402 or "insufficient_quota" in llm_resp.text:
                    self.last_assistant_reply = "Sarvam AI Error (402): No credits available on API key. Please top up at dashboard.sarvam.ai or use a new key."
                    self.current_status = "idle"
                    return ""
                else:
                    _LOGGER.error("Sarvam LLM failed in chat", status_code=llm_resp.status_code, body=llm_resp.text)
        except Exception as exc:
            _LOGGER.error("Sarvam LLM error in chat", error=str(exc))

        if not reply:
            if self._config.language_code == "ml-IN":
                reply = "മനസ്സിലായി! എനിക്ക് എങ്ങനെ സഹായിക്കാനാകും?"
            else:
                reply = "I understand. How else can I assist you?"

        self._history.append({"role": "assistant", "content": reply})
        await self.synthesize_and_play(reply)
        return reply

    async def _process_user_turn(self, chunks: list[np.ndarray]) -> None:
        """Send recorded audio to Saaras STT, Sarvam LLM, and synthesize answer."""
        if not chunks:
            return

        raw_pcm = np.concatenate(chunks)
        duration_s = len(raw_pcm) / _SAMPLE_RATE
        _LOGGER.info("Processing user voice turn", duration_s=f"{duration_s:.2f}s", samples=len(raw_pcm))

        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(_SAMPLE_RATE)
            wf.writeframes(raw_pcm.tobytes())
        wav_bytes = wav_io.getvalue()

        self.current_status = "thinking"
        transcript = ""
        try:
            stt_data = {
                "model": "saaras:v3",
            }
            if self._config.language_code and self._config.language_code != "unknown":
                stt_data["language_code"] = self._config.language_code

            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers={"api-subscription-key": self._config.api_key},
                    files={"file": ("speech.wav", wav_bytes, "audio/wav")},
                    data=stt_data,
                )
                if resp.status_code == 200:
                    transcript = resp.json().get("transcript", "").strip()
                elif resp.status_code == 402 or "insufficient_quota" in resp.text:
                    self.last_assistant_reply = "Sarvam AI Error (402): No credits available on API key. Please top up at dashboard.sarvam.ai or use a new key."
                    self.current_status = "idle"
                    return
                else:
                    _LOGGER.error("Sarvam STT failed", status_code=resp.status_code, body=resp.text)
        except Exception as exc:
            _LOGGER.error("Sarvam STT error", error=str(exc))
            self.current_status = "listening"
            return

        if not transcript or len(transcript) < 2:
            _LOGGER.info("Sarvam STT: empty transcript, ignoring turn")
            self.current_status = "listening"
            return

        _LOGGER.info("Sarvam STT Transcript", transcript=transcript)
        self.last_user_transcript = transcript
        self._history.append({"role": "user", "content": transcript})

        # Generate response from Sarvam LLM
        reply = ""
        try:
            system_prompt = self.get_effective_system_prompt()
            messages = [
                {"role": "system", "content": system_prompt},
                *self._history[-16:],
            ]
            async with httpx.AsyncClient(timeout=20.0) as client:
                llm_resp = await client.post(
                    "https://api.sarvam.ai/v1/chat/completions",
                    headers={
                        "api-subscription-key": self._config.api_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._config.llm_model,
                        "messages": messages,
                        "max_tokens": 350,
                        "temperature": 0.65,
                    },
                )
                if llm_resp.status_code == 200:
                    reply = llm_resp.json()["choices"][0]["message"]["content"].strip()
                else:
                    _LOGGER.error("Sarvam LLM failed", status_code=llm_resp.status_code, body=llm_resp.text)
        except Exception as exc:
            _LOGGER.error("Sarvam LLM error", error=str(exc))

        if not reply:
            if self._config.language_code == "ml-IN":
                reply = "ഞാൻ കേട്ടു, ദയവായി ഒന്നുകൂടി പറയാമോ?"
            else:
                reply = "I heard you, could you please repeat that?"

        _LOGGER.info("Sarvam LLM Response", reply=reply)
        self._history.append({"role": "assistant", "content": reply})

        await self.synthesize_and_play(reply)

    async def _vad_ticker(self) -> None:
        """Check for speech pause / silence timeouts in the background."""
        loop = asyncio.get_running_loop()
        while not self._shutdown.is_set():
            try:
                await asyncio.wait_for(self._shutdown.wait(), timeout=0.08)
                break
            except TimeoutError:
                pass
            if self._is_user_speaking:
                elapsed = loop.time() - self._last_speech_time
                if elapsed >= _SILENCE_TIMEOUT_SEC:
                    # Silence threshold reached; end of user turn
                    self._is_user_speaking = False
                    chunks = list(self._speech_chunks)
                    self._speech_chunks.clear()
                    total_dur = sum(len(c) for c in chunks) / _SAMPLE_RATE
                    if total_dur >= _MIN_SPEECH_DURATION_SEC:
                        asyncio.create_task(self._process_user_turn(chunks))

    async def _handle_bus_events(self, bus: EventBus) -> None:
        loop = asyncio.get_running_loop()
        async with bus.subscribe(ParticipantJoined, UserSpeechReceived, Shutdown, DiscardAvatarSpeechBuffer) as sub:
            bus.ready()
            async for event in sub:
                match event:
                    case ParticipantJoined():
                        if not self._initial_greeting_done:
                            self._initial_greeting_done = True
                            async def _greet():
                                await asyncio.sleep(0.3)
                                if not self._shutdown.is_set():
                                    greeting = _get_greeting(
                                        self._config.language_code,
                                        getattr(self._config, "avatar_name", "Maria"),
                                    )
                                    await self.synthesize_and_play(greeting)
                            asyncio.create_task(_greet())

                    case UserSpeechReceived(buffer=buf):
                        # Don't listen to mic while avatar is actively speaking or echoing
                        if self._is_playing or loop.time() < self._playback_end_time:
                            continue

                        arr = buf._buffer
                        if len(arr) == 0:
                            continue

                        rms = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))
                        if rms >= _SPEECH_RMS_THRESHOLD:
                            if not self._is_user_speaking:
                                self.current_status = "listening"
                            self._is_user_speaking = True
                            self._last_speech_time = loop.time()
                            self._speech_chunks.append(arr)
                        elif self._is_user_speaking:
                            # User was speaking; append current quiet chunk
                            self._speech_chunks.append(arr)

                    case DiscardAvatarSpeechBuffer():
                        self._is_playing = False
                        self.current_status = "listening"

                    case Shutdown():
                        self._shutdown.set()
                        return

    @async_log_entry_exit
    async def run(self, bus: EventBus, clocks: StreamClocks) -> None:
        self._bus = bus
        self._shutdown.clear()
        self._initial_greeting_done = False
        self.current_status = "speaking"
        _LOGGER.info("Starting Sarvam AI conversation engine", speaker=self._config.speaker, lang=self._config.language_code)

        async def _fallback_greeting() -> None:
            await asyncio.sleep(2.0)
            if not self._initial_greeting_done and not self._shutdown.is_set():
                self._initial_greeting_done = True
                greeting = _get_greeting(
                    self._config.language_code,
                    getattr(self._config, "avatar_name", "Maria"),
                )
                await self.synthesize_and_play(greeting)

        async with asyncio.TaskGroup() as tg:
            h_task = tg.create_task(self._handle_bus_events(bus.clone()))
            v_task = tg.create_task(self._vad_ticker())
            g_task = tg.create_task(_fallback_greeting())
            bus.ready()

            await self._shutdown.wait()
            v_task.cancel()
            g_task.cancel()
