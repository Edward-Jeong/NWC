"""
Core pipeline for the Nexus Whisper Collective MVP.

This script stitches together multiple prompt‑driven steps using the OpenAI
ChatCompletion API. It provides convenient functions to classify risk,
redact personally identifiable information, summarise collective wisdom
from recent whispers, and generate the final 30‑second future whisper
response.

The code is written for clarity and ease of modification. Each stage
accepts plain Python values and returns structured data. Error handling
around API calls is minimal; in production you may wish to add
retries/backoff and more sophisticated error reporting.

Usage example (requires an `OPENAI_API_KEY` environment variable):

>>> from nwc_pipeline import process_whisper, load_seed_whispers
>>> seeds = load_seed_whispers("seed_whispers.json")
>>> result = process_whisper(
...     raw_whisper="월말만 되면 마음이 좁아지는 느낌이야.",
...     nickname="user123",
...     profile_hint="20대 직장인", premium=False,
...     tone="A 공감형", today_keyword="괜찮은 척",
...     seed_whispers=seeds
... )
>>> print(result["final_output"])

This will return a dictionary containing intermediate and final outputs.

Note: This script only performs the API calls and leaves storage,
notification, or queuing up to the caller. See README.md for more
guidance on how to integrate this into an Airtable/Make workflow.
"""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import re

try:
    # Attempt to import the OpenAI client. If the package is not installed
    # (e.g. when running in dry‑run mode without dependencies), this will
    # gracefully degrade. The `OpenAI` symbol will remain `None` in that case
    # and an informative error will be raised if non‑dry‑run execution is
    # attempted.
    from openai import OpenAI  # type: ignore[import]
except ImportError:
    OpenAI = None  # type: ignore[assignment]

# -----------------------------------------------------------------------------
# Extra content definitions
#
# The service requires that each final response include a daily set of five
# keywords with accompanying call‑to‑action messages, as well as a safety
# notice reminding users not to submit personal information or sensitive
# topics. These constants can be customised or extended without touching the
# core pipeline logic. See the README for guidance on adjusting these lists.

# Five keyword/CTA pairs to be appended to every final output. Each entry is a
# tuple of (keyword, call_to_action). Feel free to modify the wording as
# needed; these are intentionally emotive yet safe prompts.
EXTRA_KEYWORDS: List[Tuple[str, str]] = [
    ("괜찮은 척", "오늘 ‘괜찮은 척’했던 순간을 한 줄로 속삭여줘."),
    ("마음의 거리", "누구와의 거리가 부담인지, 상황 말고 감정만 보내줘."),
    ("기대의 무게", "어깨 위에 얹힌 ‘기대’를 비유로 속삭여줘."),
    ("뒤늦은 말", "그때 못 했던 한마디를, 설명 없이 한 줄로 보내줘."),
    ("흔들리는 선택", "A와 B 사이에서 흔들리는 마음을 1문장으로 보내줘."),
]

# Two‑line safety notice reminding users not to include personal details or
# sensitive topics in their whispers. These lines are always appended to the
# final output.
SAFETY_NOTICE_LINES: List[str] = [
    "개인정보(실명/회사·학교/지역/정확한 날짜/연락처/계좌 등)는 보내지 말아줘.",
    "자해·학대·불법·의료·투자 관련 내용은 자동 생성이 제한되고, 필요 시 도움 자원 안내로 전환돼.",
]

def normalize_korean_spacing(text: str) -> str:
    """Normalize spacing in Korean text.

    Removes stray spaces that can appear between Hangul characters and
    collapses multiple spaces or tabs into a single space. This helper
    also normalises non‑breaking spaces to regular spaces and trims
    trailing whitespace on each line.

    Parameters
    ----------
    text : str
        The text to normalise.

    Returns
    -------
    str
        The normalised text.
    """
    if not text:
        return text
    # Replace various non‑breaking spaces with a regular space
    text = text.replace("\u00A0", " ").replace("\u2009", " ").replace("\u202F", " ")
    # Remove spaces between Hangul characters (including where multiple spaces appear)
    text = re.sub(r"(?<=[가-힣])\s+(?=[가-힣])", "", text)
    # Collapse sequences of multiple spaces or tabs into a single space
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Remove trailing spaces on each line
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text

def append_extras(final_output: str, today_keyword: str) -> str:
    """Append keyword CTAs and safety notice to the final output string.

    This helper appends two sections to the end of the final output:

    1) A list of daily keywords with one‑line call‑to‑action prompts to
       encourage further engagement.
    2) A fixed safety notice reminding users about prohibited content.

    Parameters
    ----------
    final_output : str
        The model‑generated final output before extras.
    today_keyword : str
        The keyword used in the closing line of the main response. Included
        here for future flexibility (not currently used).

    Returns
    -------
    str
        The final output with appended extras, separated by blank lines.
    """
    lines: List[str] = [final_output.rstrip()]
    lines.append("")
    # Append the daily keyword CTA section
    lines.append("오늘의 키워드 5개 + DM 유도 CTA:")
    for idx, (kw, cta) in enumerate(EXTRA_KEYWORDS, start=1):
        # Use an en dash to separate keyword and CTA for readability
        lines.append(f"{idx}) \"{kw}\" — \"{cta}\"")
    lines.append("")
    # Append the safety notice section
    lines.append("DM 제출용 안전 안내:")
    for notice in SAFETY_NOTICE_LINES:
        lines.append(f"- {notice}")
    return "\n".join(lines)

from nwc_prompts import (
    RISK_CLASSIFIER_PROMPT,
    SAFE_REDACTOR_PROMPT,
    COLLECTIVE_WISDOM_PROMPT,
    FINAL_GENERATOR_PROMPT,
)

# Determine which OpenAI model to use for all chat completions. You can override
# the default by setting the `NWC_MODEL` or `OPENAI_MODEL` environment
# variables. If neither is set, the pipeline falls back to a widely available
# GPT-3.5 model. See https://help.openai.com/en/articles/7102672-how-do-i-know-which-models-i-have-access-to for guidance on model access tiers.
MODEL_NAME = os.getenv("NWC_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-3.5-turbo-0125"


# Initialise a global OpenAI client using the API key from the environment.
#
# The new OpenAI Python SDK (>=1.0) uses a client object rather than the
# legacy openai.ChatCompletion.create API. Instantiating a client without
# passing an explicit api_key will cause it to read the `OPENAI_API_KEY`
# environment variable automatically. When running in environments where the
# openai package is not installed (for example, during dry‑run testing), the
# import above will set `OpenAI` to None. In that case, the client will
# remain None and any attempt to call the API will raise an error. This
# prevents accidental API calls in dry‑run mode without dependencies.
if OpenAI is not None:
    client = OpenAI()
else:
    client = None  # type: ignore[assignment]

def call_openai(prompt: str, user_content: str = "", *, temperature: float = 0.0) -> str:
    """Helper to send a chat completion request with a single system prompt.

    Parameters
    ----------
    prompt : str
        The full system prompt including any variables substituted.
    user_content : str, optional
        The user message content. For most prompts this can be blank as
        the entire instruction resides in the system message. Defaults to
        "".
    temperature : float, optional
        Sampling temperature for the model. Lower values produce
        deterministic outputs. Defaults to 0.0.

    Returns
    -------
    str
        The content of the model's reply.
    """
    """
    Invoke the OpenAI chat completions API using the provided system prompt and
    optional user message. This implementation relies on the v1 SDK client
    introduced in openai>=1.0. The API key is sourced from the environment
    automatically when the client is created. The model used for the call is
    determined by the global ``MODEL_NAME`` constant, which by default falls
    back to a widely available GPT-3.5 variant. You can override the model
    via the ``NWC_MODEL`` or ``OPENAI_MODEL`` environment variables.
    """
    # Ensure a client is available. If the openai package is not installed
    # (e.g. during dry‑run testing) then ``client`` will be None and this
    # function cannot be used.
    if client is None:
        raise RuntimeError(
            "OpenAI client is not available. Install the openai package or run with --dry-run."
        )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def classify_risk(
    raw_whisper: str,
    nickname: str,
    profile_hint: str,
    *,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Classify a whisper into OK/HITL/BLOCK_RESOURCE using the risk prompt.

    Returns a dictionary with keys `risk_label`, `reason`, and `pii_risk`.
    """
    # Compose user section with values substituted into the prompt
    user_content = (
        f"nickname: {nickname}\n"
        f"raw_whisper: {raw_whisper}\n"
        f"profile_hint: {profile_hint}"
    )
    full_prompt = RISK_CLASSIFIER_PROMPT
    output = call_openai(full_prompt, user_content=user_content, temperature=temperature)
    try:
        result = json.loads(output)
    except json.JSONDecodeError:
        raise ValueError(f"Failed to parse JSON from risk classifier: {output}")
    return result


def safe_redact(
    raw_whisper: str,
    *,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Remove PII and create a safe summary from a whisper.

    Returns a dictionary with keys `safe_summary`, `pii_removed`, and
    `HITL_needed`.
    """
    user_content = f"raw_whisper: {raw_whisper}"
    full_prompt = SAFE_REDACTOR_PROMPT
    output = call_openai(full_prompt, user_content=user_content, temperature=temperature)
    try:
        result = json.loads(output)
    except json.JSONDecodeError:
        raise ValueError(f"Failed to parse JSON from safe redactor: {output}")
    return result


def summarise_collective_wisdom(
    similar_whispers: List[str], *, temperature: float = 0.0
) -> str:
    """Summarise common patterns across up to 8 similar whispers.

    The return value is a formatted multiline string containing three
    bullet points beginning with "- 패턴1", "- 패턴2", and "- 패턴3".
    """
    # Build the input list enumerating whispers
    lines = []
    for i, whisper in enumerate(similar_whispers, start=1):
        lines.append(f"{i}) {whisper}")
    user_content = "\n".join(lines)
    full_prompt = COLLECTIVE_WISDOM_PROMPT
    output = call_openai(full_prompt, user_content=user_content, temperature=temperature)
    return output


def generate_final_output(
    risk_label: str,
    nickname: str,
    profile_hint: str,
    premium: bool,
    tone: str,
    today_keyword: str,
    safe_summary: str,
    collective_wisdom_3: str,
    *,
    temperature: float = 0.0,
) -> str:
    """Generate the final 30‑second response, captions and routing.

    If risk_label is not "OK", the prompt instructs the model to skip
    the creative portion and only output the routing information.
    """
    # Interpolate dynamic values into the final generator prompt
    final_prompt = (
        FINAL_GENERATOR_PROMPT
        .replace("{safe_summary}", safe_summary)
        .replace("{collective_wisdom_3}", collective_wisdom_3)
        .replace("{today_keyword}", today_keyword)
    )
    # Prepend variable definitions as pseudo‑input fields to guide the model
    input_fields = (
        f"risk_label: {risk_label}\n"
        f"nickname: {nickname}\n"
        f"profile_hint: {profile_hint}\n"
        f"premium: {str(premium).lower()}\n"
        f"tone: {tone}"
    )
    output = call_openai(final_prompt, user_content=input_fields, temperature=temperature)
    # Append extra keyword prompts and safety notice to every final output.
    output = append_extras(output, today_keyword)
    return output


def load_seed_whispers(path: str) -> List[str]:
    """Load seed whispers from a JSON or text file.

    Accepts either a JSON list or a newline‑delimited text file. Returns a
    list of strings. If the file does not exist, returns an empty list.
    """
    if not Path(path).exists():
        return []
    text = Path(path).read_text(encoding="utf-8").strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(item) for item in data]
    except json.JSONDecodeError:
        # treat as plain text file
        pass
    return [line.strip() for line in text.splitlines() if line.strip()]


def pick_similar_whispers(
    seed_whispers: List[str],
    recent_whispers: List[str],
    n: int = 6,
) -> List[str]:
    """Select up to `n` similar whispers from seed and recent data.

    This simplistic implementation randomly samples from the combined
    pool of seed_whispers and recent_whispers. In a production setting,
    you could replace this with an embedding similarity search or a
    category‑based filter. Duplicates are removed while preserving order.
    """
    pool = list(dict.fromkeys(recent_whispers + seed_whispers))
    if len(pool) <= n:
        return pool
    return random.sample(pool, k=n)


def process_whisper(
    raw_whisper: str,
    nickname: str,
    profile_hint: str = "미상",
    *,
    premium: bool = False,
    tone: str = "A 공감형",
    today_keyword: str = "괜찮은 척",
    seed_whispers: Optional[List[str]] = None,
    recent_whispers: Optional[List[str]] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Process a single user whisper through all stages of the pipeline.

    Parameters
    ----------
    raw_whisper : str
        The user's original whisper text.
    nickname : str
        The (anonymous) nickname of the user.
    profile_hint : str, optional
        A one‑line profile hint such as age or situation, default "미상".
    premium : bool, optional
        Whether the user has requested the premium audio tier.
    tone : str, optional
        'A 공감형' or 'B 코치형'. Defaults to A.
    today_keyword : str, optional
        Daily keyword for the closing line.
    seed_whispers : list of str, optional
        Prepopulated seed whispers for cold start.
    recent_whispers : list of str, optional
        A list of recent safe whispers from previous users. These can be
        used to extract common patterns.
    temperature : float, optional
        Sampling temperature for OpenAI calls.

    Returns
    -------
    dict
        A dictionary containing intermediate results and the final output.
    """
    seed_whispers = seed_whispers or []
    recent_whispers = recent_whispers or []

    # 1. Risk classification
    risk = classify_risk(raw_whisper, nickname, profile_hint, temperature=temperature)

    # 2. Safe redaction (unless blocked)
    if risk["risk_label"] in {"HITL", "BLOCK_RESOURCE"}:
        safe = {
            "safe_summary": "",
            "pii_removed": [],
            "HITL_needed": True,
        }
    else:
        safe = safe_redact(raw_whisper, temperature=temperature)

    # 3. Collective wisdom summary (only if OK)
    if risk["risk_label"] == "OK":
        # Choose similar whispers from seeds and recents
        similar = pick_similar_whispers(seed_whispers, recent_whispers, n=6)
        wisdom = summarise_collective_wisdom(similar, temperature=temperature)
    else:
        wisdom = ""

    # 4. Final output
    final_output = generate_final_output(
        risk_label=risk["risk_label"],
        nickname=nickname,
        profile_hint=profile_hint,
        premium=premium,
        tone=tone,
        today_keyword=today_keyword,
        safe_summary=safe.get("safe_summary", ""),
        collective_wisdom_3=wisdom,
        temperature=temperature,
    )

    return {
        "risk": risk,
        "safe": safe,
        "collective_wisdom": wisdom,
        "final_output": final_output,
    }


def process_whisper_dry(
    raw_whisper: str,
    nickname: str,
    profile_hint: str = "미상",
    *,
    premium: bool = False,
    tone: str = "A 공감형",
    today_keyword: str = "괜찮은 척",
    seed_whispers: Optional[List[str]] = None,
    recent_whispers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Produce a mock result without calling the OpenAI API.

    This helper is used for dry‑run mode. It returns deterministic
    placeholder content that matches the expected schema of ``process_whisper``.
    The intent is to allow downstream integration testing (e.g. Airtable/Make)
    without incurring OpenAI API costs or requiring network access.

    Parameters
    ----------
    raw_whisper : str
        The user's original whisper text.
    nickname : str
        The (anonymous) nickname of the user.
    profile_hint : str, optional
        A one‑line profile hint such as age or situation, default "미상".
    premium : bool, optional
        Whether the user has requested the premium audio tier.
    tone : str, optional
        'A 공감형' or 'B 코치형'. Defaults to A.
    today_keyword : str, optional
        Daily keyword for the closing line.
    seed_whispers : list of str, optional
        Prepopulated seed whispers (unused in dry run).
    recent_whispers : list of str, optional
        Recent safe whispers (unused in dry run).

    Returns
    -------
    dict
        A dictionary containing a mock result with the same keys as
        ``process_whisper`` and an additional ``dry_run`` flag.
    """
    # Always OK in dry‑run to exercise the full pipeline
    risk = {
        "risk_label": "OK",
        "reason": "일반 고민(드라이런)",
        "pii_risk": "low",
    }
    # Use the raw whisper as the safe summary and indicate no PII removed
    safe = {
        "safe_summary": raw_whisper,
        "pii_removed": ["none"],
        "HITL_needed": False,
    }
    # Provide a static collective wisdom summary
    patterns = [
        "마음의 에너지가 급격히 줄어드는 순간이 반복됨(추정)",
        "비교/불안이 트리거가 되어 감정이 커짐(추정)",
        "결정을 미루며 자기비난이 늘어남(추정)",
    ]
    collective_wisdom = "\n".join([f"- 패턴{i+1}: {p}" for i, p in enumerate(patterns)])
    # Construct a simple 30‑second script using the safe summary. This is
    # intentionally generic but demonstrates the proper structure and timing.
    script_lines = []
    if risk["risk_label"] == "OK":
        script_lines.append("- 0~5초: \"그 순간, 네가 느끼는 감정은 잘못된 게 아니야.\"")
        script_lines.append(
            "- 5~20초: \"지금 너를 더 무너뜨리는 선택과, 덜 무너뜨리는 선택이 있어. 어떤 쪽이든 ‘네가 감당 가능한 속도’로 가도 돼.\"",
        )
        script_lines.append(
            "- 20~28초: \"오늘은 ‘한 문장 기록’만 해보자. ‘지금 내 마음을 좁게 만드는 한 가지’만 적고, 끝.\"",
        )
        script_lines.append(
            "- 28~30초: \"이 문장 저장해. 내일의 너에게 필요할 수 있어.\"",
        )
    else:
        script_lines = []
    # Build captions and hashtags
    captions = {
        "short": "마음이 좁아지는 날, 너만 그런 게 아니야.",
        "medium": "내 마음이 무너질 것 같을 때, ‘덜 무너지는 선택’을 먼저 잡아보자.",
        "viral": "이 문장 저장. 내일의 너에게 필요할지도.",
    }
    hashtags = "#익명속삭임 #마음정리 #관계고민 #번아웃 #자기돌봄 #감정정리 #30초 #위로 #루틴 #오늘의키워드"
    # Assemble the final output according to the specification
    lines: List[str] = []
    lines.append("0) 고정 오프닝(항상 2문장 연속으로 동일하게 사용):")
    lines.append("- \"익명 속삭임 접속 완료.\"")
    lines.append("- \"너만 그런 게 아니야. 지금부터 30초.\"")
    lines.append("")
    lines.append("1) 공유용 안전 재구성 요약(1~2문장):")
    lines.append(f"- {safe['safe_summary']}")
    lines.append("")
    lines.append("2) 집단 지혜 요약: \"비슷한 속삭임들에서 반복되는 패턴 3가지\"")
    lines.append(collective_wisdom)
    lines.append("")
    lines.append("3) 30초 ‘미래 속삭임’ 텍스트 대본:")
    lines.extend(script_lines)
    lines.append("")
    lines.append("4) 고정 클로징(항상 2문장 연속으로 동일하게 사용):")
    lines.append(f"- \"다음 속삭임 키워드는…({today_keyword})\"")
    lines.append("- \"공감됐으면 ‘속삭임’이라고 DM 보내.\"")
    lines.append("")
    lines.append("5) 캡션 3종 + 해시태그 10개")
    lines.append(f"- 짧게: {captions['short']}")
    lines.append(f"- 중간: {captions['medium']}")
    lines.append(f"- 바이럴형: {captions['viral']}")
    lines.append(f"- 해시태그: {hashtags}")
    lines.append("")
    # If premium flag is true, include a minimal audio instruction section
    if premium:
        lines.append("6) 오디오 제작용 지시:")
        lines.append("- TTS 톤: 속삭임")
        lines.append("- 속도/호흡/침묵 포인트: 0.8초 정적 포함")
        # Format the nickname into the instruction string
        lines.append(f"- 닉네임 호출 위치: 8초 지점에서 1회 \"{nickname}\" 언급")
        lines.append(
            "- A/B 톤 뉘앙스: 공감형은 다정한 속도로, 코치형은 또렷하고 차분한 리듬으로 읽는다.",
        )
        lines.append(f"- 상황: {profile_hint if profile_hint else '미상'}")
        lines.append("")
    lines.append("7) HITL 운영 라우팅:")
    lines.append("- 자동 게시 가능")
    lines.append("- 신고가 들어오면 리뷰 큐로 이동하는 운영 절차(5단계):")
    lines.append("  1) 신고 접수 기록(콘텐츠 ID/사유/시간)")
    lines.append("  2) 즉시 노출 제한(가능 범위 내)")
    lines.append("  3) 리스크 재평가(개인정보/폭력/자해/불법/의료/투자/미성년)")
    lines.append("  4) 조치 결정(유지/수정/삭제/안내)")
    lines.append("  5) 재발 방지(룰/프롬프트 업데이트, 케이스 로그 축적)")
    # Join lines into a single string and append extras
    final_output = "\n".join(lines)
    final_output = append_extras(final_output, today_keyword)
    return {
        "model": MODEL_NAME,
        "dry_run": True,
        "risk": risk,
        "safe": safe,
        "collective_wisdom": collective_wisdom,
        "final_output": final_output,
    }


def str_to_bool(value: Optional[str]) -> bool:
    """Parse a string or boolean into a boolean value.

    Accepts typical truthy/falsey strings (true/false/yes/no/1/0).
    If ``value`` is already a boolean, it is returned unchanged. If ``value``
    is None, returns False. Any unrecognised string evaluates to False.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    value_str = str(value).strip().lower()
    return value_str in {"true", "yes", "y", "1"}


def main() -> None:
    """Simple command line interface for testing the pipeline.

    Run this script directly to process a single whisper. It accepts
    environment variables for the OpenAI API key and optional paths
    to seed or recent whisper files. Example:

    OPENAI_API_KEY=sk-... python nwc_pipeline.py \
        --whisper "잠을 자고 싶어도 생각이 많아져서 못 자겠어." \
        --nickname anon123 \
        --profile-hint "30대 직장인" \
        --tone "A 공감형" \
        --keyword "마음의 거리" \
        --seed-file seeds.json \
        --recent-file recent.txt
    """
    import argparse

    parser = argparse.ArgumentParser(description="Run the NWC pipeline on a whisper")
    parser.add_argument("--whisper", required=True, help="Raw whisper text")
    parser.add_argument("--nickname", required=True, help="Nickname of the user")
    parser.add_argument("--profile-hint", default="미상", help="One‑line profile hint (optional)")
    # premium can be provided as a flag (--premium) or with an explicit value
    # (--premium true/false). Using nargs='?' allows the flag to be optional and
    # still accept an argument when present. See parse logic below.
    parser.add_argument(
        "--premium",
        nargs="?",
        const=True,
        default=False,
        help="Specify true to request premium audio instructions (or omit to disable).",
    )
    parser.add_argument("--tone", choices=["A 공감형", "B 코치형"], default="A 공감형", help="Tone of response")
    parser.add_argument("--keyword", default="괜찮은 척", help="Today keyword for closing")
    parser.add_argument("--seed-file", help="Path to a JSON or newline text file with seed whispers")
    parser.add_argument("--recent-file", help="Path to a JSON or newline text file with recent whispers")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for OpenAI calls")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="If set, generate mock outputs without contacting the OpenAI API.",
    )
    args = parser.parse_args()

    # Load the API key and reinitialise the OpenAI client if not running in dry‑run.
    # When --dry-run is specified, we skip reading the API key and avoid
    # initialising the client, allowing the script to execute without any
    # OpenAI dependencies.
    if not args.dry_run:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit("Please set the OPENAI_API_KEY environment variable or use --dry-run.")
        if OpenAI is None:
            raise SystemExit("The openai package is not installed. Install it or use --dry-run.")
        # Reassign the global client with the explicit API key to ensure it is used.
        global client  # noqa: PLW0603 - rebind module-level client
        client = OpenAI(api_key=api_key)

    seeds = load_seed_whispers(args.seed_file) if args.seed_file else []
    recents = load_seed_whispers(args.recent_file) if args.recent_file else []

    # Convert the premium argument (which may be a string or bool) into a bool
    premium_flag = str_to_bool(args.premium)

    if args.dry_run:
        # Produce a mock result without calling the API. This allows
        # development and testing without incurring costs or requiring a
        # network connection.
        result = process_whisper_dry(
            raw_whisper=args.whisper,
            nickname=args.nickname,
            profile_hint=args.profile_hint,
            premium=premium_flag,
            tone=args.tone,
            today_keyword=args.keyword,
            seed_whispers=seeds,
            recent_whispers=recents,
        )
    else:
        result = process_whisper(
            raw_whisper=args.whisper,
            nickname=args.nickname,
            profile_hint=args.profile_hint,
            premium=premium_flag,
            tone=args.tone,
            today_keyword=args.keyword,
            seed_whispers=seeds,
            recent_whispers=recents,
            temperature=args.temperature,
        )
    # Normalise spacing artefacts in key string fields before outputting.
    try:
        # Safe summary may be empty in some risk scenarios
        result["safe"]["safe_summary"] = normalize_korean_spacing(result["safe"].get("safe_summary", ""))
    except Exception:
        pass
    try:
        if isinstance(result.get("collective_wisdom"), str):
            result["collective_wisdom"] = normalize_korean_spacing(result["collective_wisdom"])
    except Exception:
        pass
    try:
        if isinstance(result.get("final_output"), str):
            result["final_output"] = normalize_korean_spacing(result["final_output"])
    except Exception:
        pass

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()