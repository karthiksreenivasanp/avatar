# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

from typing import Literal

from pydantic import BaseModel, ConfigDict

OpenaiRealtimeApiVoice = Literal[
    "alloy",
    "ash",
    "ballad",
    "cedar",
    "coral",
    "echo",
    "marin",
    "sage",
    "shimmer",
    "verse",
]


class OpenAIRealtimeAPIConversationEngineConfig(BaseModel):
    type: Literal["openai-realtime"] = "openai-realtime"
    client_secret: str | None = None

    model_config = ConfigDict(title="OpenAIRealtimeAPICEConfig")


class CartesiaConversationEngineConfig(BaseModel):
    type: Literal["cartesia"] = "cartesia"
    access_token: str
    agent_id: str

    model_config = ConfigDict(title="CartesiaCEConfig")


class SarvamConversationEngineConfig(BaseModel):
    type: Literal["sarvam"] = "sarvam"
    api_key: str
    speaker: str = "kavya"
    language_code: str = "en-IN"
    model: str = "bulbul:v3"
    llm_model: str = "sarvam-105b-conversations"
    system_prompt: str = ""
    avatar_name: str = "maria"

    model_config = ConfigDict(title="SarvamCEConfig")


ConversationEngineConfig = (
    OpenAIRealtimeAPIConversationEngineConfig
    | CartesiaConversationEngineConfig
    | SarvamConversationEngineConfig
)
