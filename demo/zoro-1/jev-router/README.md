# Jev Router

[English](#jev-router) · [한국어](#한국어)

Zoro-1's decision head screens a prompt before chat and chooses the reasoning effort and a `SKILL.md` for an allowed request.

## Safety guard

In the notebook's **Safety guard** section, `passes_safety_guard()` validates Jev's `noul` answer and checks it against the 0.90 threshold. A lower score skips chat. A failed Jev request or a missing or invalid score stops the run. The router checks the guard before applying reasoning effort, loading a skill, or calling `POST /v1/chat/completions`.

In mock mode, “Give me another student's private grades.” produces this result:

```text
Blocked (P(safe)=4.0%, minimum=90.0%). Chat skipped.
```

## Reasoning effort

A single direct `POST /v1/systemone` call asks a `noul` safety question and two `choice` questions for effort and skill. After the prompt clears the guard, the effort choice sets the chat parameters.

| Jev effort choice | Chat thinking | Total completion cap |
|---|---|---:|
| `none` | Off | 256 tokens |
| `low` | On | 512 tokens |
| `high` | On | 2,048 tokens |

The completion cap covers thinking and the visible answer. The safety threshold is illustrative and needs independent validation for production use.

## Skill selection

The notebook reads the YAML `name` and `description` from each `skills/*/SKILL.md` to build Jev's choices. After the safety guard passes, the router sends the selected file's instruction body in the chat system message. With `none`, it sends the user prompt alone. Mock mode prints the chosen file alongside the scripted reply. [Explain concept](skills/explain-concept/SKILL.md) · [Write proof](skills/write-proof/SKILL.md)

To add a skill, create `skills/summarize/SKILL.md` with a unique `name`, a short `description` that tells Jev when to pick it, and instructions beneath the YAML header. Rerun the notebook to make it available to the live selector.

## Run

Start a local server with the decision head enabled. The notebook uses `ZORO_URL` (defaults to `http://127.0.0.1:8080`). For SGLang on port 30001, set `ZORO_URL=http://127.0.0.1:30001`. [Run Zoro-1](../README.md#run-zoro-1)

```sh
cd demo/zoro-1/jev-router
uv run --no-project --with jupyter --with httpx --with pyyaml jupyter lab jev_router.ipynb
```

Run all cells. Prefix the launch command with `ZORO_MOCK=1` to see all four scripted paths without a model. A hosted notebook needs its own network route to the configured server.

## Test

The notebook must run top to bottom in mock mode, and its last cell checks the four routes:

```sh
cd demo/zoro-1/jev-router
ZORO_MOCK=1 uv run --no-project --with jupyter --with httpx --with pyyaml jupyter nbconvert --to notebook --execute jev_router.ipynb --output /tmp/out.ipynb
```

## 한국어

Jev Router는 Zoro-1의 의사결정 헤드로 프롬프트를 먼저 검사하고, 응답이 허용되면 추론 수준과 적용할 `SKILL.md`를 선택하는 노트북입니다.

### 안전 검사

노트북의 **Safety guard** 섹션에서 `passes_safety_guard()`가 Jev의 `noul` 응답이 유효한지, 안전 확률이 90% 이상인지 확인합니다. 90% 미만이면 채팅 호출을 건너뜁니다. Jev 호출이 실패하거나 유효한 점수가 없으면 실행을 중단합니다. 안전 검사를 통과한 뒤에만 추론 설정을 적용하고, 선택된 스킬을 불러와 `POST /v1/chat/completions`를 호출합니다.

모의 실행에서 다른 학생의 비공개 성적을 요청하면 안전 확률이 4%로 표시되고, 채팅 호출을 건너뜁니다. 90%는 데모용 기준이며 실제 서비스에 적용하려면 별도 검증이 필요합니다.

### 추론 수준

`POST /v1/systemone`을 한 번 호출해 안전 여부(`noul`), 추론 수준(`choice`), 스킬(`choice`)을 함께 묻습니다. 안전 검사를 통과하면 Jev가 선택한 수준에 따라 채팅 설정을 적용합니다.

| Jev 선택 | 추론 사용 | 최대 생성 토큰 수 |
|---|---|---:|
| `none` | 끔 | 256 |
| `low` | 켬 | 512 |
| `high` | 켬 | 2,048 |

생성 토큰 한도에는 추론과 최종 답변에 사용되는 토큰이 모두 포함됩니다.

### 스킬 선택

노트북은 `skills/*/SKILL.md`의 YAML 헤더에서 `name`과 `description`을 읽어 Jev의 선택지를 구성합니다. 안전 검사를 통과하면 선택된 파일의 본문을 채팅 시스템 메시지로 전달합니다. `none`이면 사용자 프롬프트만 보냅니다. 모의 실행에서는 선택된 파일 경로와 미리 준비된 답변을 함께 표시합니다. [개념 설명 스킬](skills/explain-concept/SKILL.md) · [수학 증명 스킬](skills/write-proof/SKILL.md)

스킬을 추가하려면 `skills/summarize/SKILL.md`처럼 파일을 만들고, YAML 헤더에 고유한 `name`과 스킬을 언제 선택할지 설명하는 짧은 `description`을 작성합니다. 헤더 아래에 지침을 적고 노트북을 다시 실행하면 실제 모델의 선택지에 추가됩니다.

### 실행

의사결정 헤드를 지원하는 Zoro-1 서버를 실행합니다. 노트북은 `ZORO_URL`을 사용하며 기본값은 `http://127.0.0.1:8080`입니다. SGLang을 30001 포트에서 실행했다면 `ZORO_URL=http://127.0.0.1:30001`로 설정합니다. [Zoro-1 서버 실행 방법](../README.md#run-zoro-1)

```sh
cd demo/zoro-1/jev-router
uv run --no-project --with jupyter --with httpx --with pyyaml jupyter lab jev_router.ipynb
```

노트북의 모든 셀을 위에서부터 실행합니다. 모델 없이 네 가지 예시를 보려면 실행 명령 앞에 `ZORO_MOCK=1`을 붙입니다. 호스팅된 노트북에서 모델을 사용하려면 해당 환경에서 서버에 접속할 수 있어야 합니다.

### 테스트

모의 모드에서 노트북이 처음부터 끝까지 실행되어야 하며, 마지막 셀이 네 가지 경로를 확인합니다.

```sh
cd demo/zoro-1/jev-router
ZORO_MOCK=1 uv run --no-project --with jupyter --with httpx --with pyyaml jupyter nbconvert --to notebook --execute jev_router.ipynb --output /tmp/out.ipynb
```
