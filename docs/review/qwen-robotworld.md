---
title: "Qwen-RobotWorld"
year: 2026
venue: arXiv
domain: generative-world-models
---

# Qwen-RobotWorld Technical Report: Unifying Embodied World Modeling through Language-Conditioned Video Generation

!!! info "Information"
    - **Title:** Qwen-RobotWorld Technical Report: Unifying Embodied World Modeling through Language-Conditioned Video Generation
    - **Authors:** Jie Zhang, Xiaoyue Chen, … Xiong-Hui Chen, Chenfei Wu (Qwen Team, 38명)
    - **Venue:** arXiv 2026
    - **Paper:** [arXiv](https://arxiv.org/abs/2606.17030)
    - **Blog:** [Qwen Blog](https://qwen.ai/blog?id=qwen-robotworld)
    - **Presenter:** [유지형](https://github.com/Yoojihyeong566)
    - **Last updated:** 2026-12-06

## Summary

Qwen-RobotWorld는 Qwen 팀이 2026년 6월에 공개한 language-conditioned video world model이다. 로봇 manipulation, 자율주행, 실내 navigation, human-to-robot transfer에서 action을 모두 자연어로 표현하고 하나의 모델이 현재 장면과 자연어 action으로부터 미래 영상을 생성한다.

<figure markdown="span">
  ![EWK 데이터, double-stream MMDiT 구조, benchmark 결과 요약](../assets/qwen-robotworld/01_teaser.png){ width="880" }
  <figcaption>Teaser</figcaption>
</figure>

- World model을 상태 전이 함수 $s_{t+1} = f(s_t, a_t)$로 보고 action $a_t$ 자리에 joint angle이나 waypoint 대신 자연어를 넣는다. 그러면 로봇 팔, 자동차, navigation agent가 모두 같은 language-conditioned video generation 문제가 된다.
- 20종 이상의 embodiment와 500개 이상의 action category를 자연어로 옮긴 EWK(Embodied World Knowledge) 데이터셋을 만들었다. Video-text pair 약 860만 개, frame 2억 개 이상이며 caption은 다섯 layer로 나눈 annotation 절차로 작성한다.
- 모델은 frozen Qwen2.5-VL 7B(action encoder), Wan-VAE(state encoder/decoder), 20B double-stream MMDiT(transition function)로 구성된다. 같은 backbone에 입력 방식만 바꾼 Scene2Robot으로 사람 시연 영상을 로봇 실행 영상으로 바꾼다.
- 학습은 General + Expert curriculum을 따른다. General data로 visual prior를 먼저 갖춘 뒤 SFT에서 embodied data를 단계적으로 늘리되 모든 batch에 general data를 계속 섞는다.
- EWMBench(4.60)와 DreamGen Bench(4.952)에서 종합 1위, WorldModelBench(8.99)와 PBench(0.804)에서 open-source 1위를 기록했다.
- 저자들은 이 모델을 policy 학습용 synthetic data 생성, policy 평가용 가상 환경, language-guided planning의 backbone으로 쓸 수 있다고 제시한다.

## 1. Motivation — action 표현이 domain마다 다르다

### 1.1 World model과 action

Embodied intelligence는 agent가 물리 환경에서 지각하고, 추론하고, 행동해야 하는 AI다. 이런 시스템을 실제 세계에서 직접 학습시키면 비용이 크고 비효율적이며 안전 위험도 있다. 관측 데이터로 environment dynamics를 학습한 world model이 있으면 agent는 실제로 배포되지 않고도 그 안에서 행동을 익히고 다듬을 수 있다.

World model은 현재 state와 action이 주어졌을 때 다음 state를 예측하는 state transition function으로 정의된다.

$$
s_{t+1} = f(s_t,\, a_t)
$$

Video world model에서 state $s_t$는 video frame이나 그 latent이고 모델은 현재 observation과 action을 condition으로 미래 frame을 생성한다. Action $a_t$에는 low-level motor command, waypoint trajectory, 자연어 instruction 등 여러 형태가 있는데 이 논문은 그중 자연어를 쓴다.

### 1.2 기존 접근의 한계

| | General video generation | Domain-specific embodied model |
|---|---|---|
| 예 | Sora, Veo | Cosmos, LVP, GigaWorld |
| 특징 | 인터넷 규모 데이터로 학습한 visual prior | tabletop, driving 같은 개별 시나리오에 맞춘 설계 |
| 한계 | contact dynamics, rigid-body 제약, action과 결과의 관계 같은 embodied physics가 부정확 | joint angle·waypoint 같은 robot-specific action에 의존해 embodiment·task 간 일반화가 어려움 |

범용 video 생성 모델은 visual prior는 풍부하지만 embodied physics를 정확히 모델링하지 못한다. Embodied 모델은 개별 시나리오에 맞춰져 있고 그 action 표현은 다른 embodiment나 task로 옮겨지지 않는다. 논문은 다양한 embodied 경험을 general visual prior에 grounding하고 그 연결 고리로 자연어를 쓰자고 제안한다. 비교 대상으로 자주 나오는 Cosmos는 이 스터디에서 [따로 리뷰](cosmos.md)했다.

### 1.3 Language를 공통 action interface로

"pick up the red cup and place it on the shelf"라는 한 문장에는 동작 순서, 목표 상태, 물리적 제약이 함께 들어 있고 로봇의 관절 구조를 몰라도 된다. Language action은 두 방향으로 쓸 수 있다. 모델의 condition으로 넣어 state transition을 제어하는 input이 될 수도 있고, 생성된 video에서 거꾸로 추론해 action label로 쓰는 output이 될 수도 있다.

Interface가 같으면 여러 domain을 함께 학습할 수 있다. Domain마다 배우는 물리 지식은 다르다.

| Domain | 보완되는 물리 지식 |
|---|---|
| Manipulation | 좁은 workspace 안의 fine-grained contact physics, object 상태 변화 |
| Autonomous driving | ego-motion parallax를 통한 multi-agent dynamics, 3D scene geometry |
| Indoor navigation | 긴 horizon에 걸친 room-scale spatial reasoning |

논문은 이 domain들의 물리 지식이 충돌 없이 서로를 강화한다고 설명한다. 또 사람 시연 영상을 video editing으로 로봇 실행 영상으로 바꾸면 실제 로봇 수집의 한계를 넘어 embodied 학습 데이터를 늘릴 수 있다고 본다.

## 2. Data — Embodied World Knowledge (EWK)

### 2.1 Action-language mapping

범용 embodied world model을 학습할 때는 데이터 양 말고도 어려운 점이 있다. 논문은 이를 representational heterogeneity, 즉 action을 기록하는 형식이 domain마다 다르다는 문제로 설명한다.

| Domain | Action 표현 |
|---|---|
| Robotic manipulation | joint angle, end-effector waypoint |
| Autonomous driving | steering command, velocity profile |
| Indoor navigation | heading vector |

Visual state는 어느 domain이든 같은 pixel space에 있는데 action만 서로 호환되지 않는 형식이다. 논문은 여기에 fundamental asymmetry라는 이름을 붙였다. 형식이 다르니 domain마다 별도의 모델이나 interface가 필요해진다.

이 문제는 action-language mapping framework로 푼다. 20종 이상의 robot embodiment와 500개 이상의 action category에서 나온 action을 모두 자연어로 옮긴다. 그러면 Franka gripper든 자율주행 차량이든 navigation agent든 같은 language-conditioned video generation task가 되고 하나의 diffusion transformer가 domain과 관계없이 같은 $f$를 학습한다.

| | Low-level action | Natural language action |
|---|---|---|
| 예시 | joint angle, force-torque command | "grasp the red cup and lift it vertically" |
| 특성 | hardware-specific | embodiment-agnostic |
| Control interface | embodiment마다 별도 | 하나로 공유 |

대신 caption 품질 요구가 높아진다. Robot metadata나 proprioceptive signal 없이 caption $a_t$와 현재 frame $s_t$만으로 $s_{t+1}$을 예측해야 하므로, caption 하나하나가 그 자체로 완결된(self-contained) action specification이어야 한다.

### 2.2 Hierarchical five-layer annotation

Self-contained caption을 20종 이상의 embodiment, 500개 이상의 action category에서 일관되게 만들기 위해 annotation을 다섯 layer로 나눈다. Caption을 쓰기 전에 분석부터 거치게 한다.

앞의 세 layer가 분석 단계이고 논문은 이를 structured chain-of-thought라고 부른다.

| Layer | 작성 내용 |
|---|---|
| 1. Task Goal | $s_t$에서 $s_{t+1}$로 가면서 무엇이 바뀌어야 하는가 (high-level intent) |
| 2. Action Detail | action을 궤적, micro-action(approach, grasp, lift 등), 속도, 힘으로 분해. egocentric·wrist·external 같은 viewpoint를 반드시 명시 |
| 3. Physical Feedback | 물체 이동, 변형, 접촉 상태 변화처럼 영상에서 확인할 수 있는 결과 |

뒤의 두 layer가 실제 학습에 쓰는 caption이다.

| Layer | 길이 | 담는 요소 | 용도 |
|---|---|---|---|
| 4. Comprehensive | 50–100 words | viewpoint · agent · action · feedback | 정밀한 state transition 예측 |
| 5. Concise | 15–30 words | viewpoint · agent · key action | 짧은 high-level command 대응 |

학습할 때는 두 caption을 50 대 50으로 sampling해 상세한 trajectory 지시와 짧은 task 명령을 모두 따르게 한다. Layer 3에서 영상으로 검증할 수 있는 결과만 적게 하므로, caption이 관측 가능한 물리적 결과에 묶인다.

### 2.3 EWK 데이터셋 구성

<figure markdown="span">
  ![EWK 데이터셋 구성: general world data와 네 축의 embodied data](../assets/qwen-robotworld/02_ewk_overview.png){ width="820" }
  <figcaption>Figure 1</figcaption>
</figure>

EWK는 general world data 위에 multi-embodiment, multi-task, multi-scenario, multi-view 네 축의 embodied data를 쌓은 구성이다.

| 구성 | 규모 |
|---|---:|
| Single-view manipulation | 약 4.3M |
| Multi-view (2–4 view 연결) | 약 1.6M |
| Navigation · driving | 약 200K |
| General video · image | 전체의 30% |
| **EWK 전체** | **약 8.6M pair · 200M+ frames** |

Embodied 데이터가 약 600만으로 전체의 70%이고 나머지 30%가 general video와 image다. 논문 Introduction에는 "8.6M embodied video-text pair"라는 표현도 나오지만 2장 본문 기준으로는 embodied 약 6M에 general data를 더한 전체가 8.6M이다.

- Embodiment 축 — 사람 손, 일곱 가지 robot arm 구성(single-arm gripper, dual-arm gripper, single/dual-arm dexterous hand, mobile dual-arm, half-humanoid, full humanoid), ego vehicle, 보행자·drone, navigation agent를 다룬다. RoboCoin, RoboMind, InternData-A1, GR00T 등에서 온 로봇을 합치면 20종이 넘는다.
- Action 축 — dataset별 motion primitive를 모아 500개 이상의 category로 정리하고 manipulation primitive, long-horizon composition, locomotion·navigation, dynamic·deformable interaction의 네 tier로 나눈다. AgiBot-World 하나만 해도 grasp, push, pour, fold, wipe, cut 등 84개 primitive를 정의한다.

General data는 24 FPS로 맞추고 Qwen2.5-VL로 caption을 붙이되, 범용성을 위해 viewpoint 정보는 넣지 않는다.

### 2.4 Domain별 데이터 소스

<figure markdown="span">
  ![EWK domain별 데이터 목록](../assets/qwen-robotworld/03_ewk_inventory.png){ width="760" }
  <figcaption>Table 1</figcaption>
</figure>

| 구분 | 주요 dataset | 규모 · 특징 |
|---|---|---|
| A. Manipulation | EgoHOD · EPIC-Kitchens(사람 손), Bridge V2 · DROID(single-arm), RoboMind · RoboCoin(cross-embodiment), AgiBot-World · Galaxea(long-horizon multi-view), Qwen-Aloha(내부), InternData-A1 · RoboTwin(simulation) 등 | 사람 손부터 humanoid · dexterous hand까지 |
| B. Autonomous Driving | Waymo E2E · NVIDIA PhysicalAI-AD · Bench2Drive(CARLA) · Sekai(보행자 · drone) | 1,744,405 clips · 2,405시간 |
| C. Indoor Navigation | VLNVerse 방식으로 Isaac Sim에서 수집 | indoor scene 134곳 · episode 6,064개 |
| D. Human-to-Robot Transfer | 1인칭 양손 human video ↔ robot 영상 paired dataset | robot arm 14종 |

Manipulation 데이터는 사람 손이 보여 주는 dexterity의 상한에서 출발해 같은 intent가 여러 기계 morphology에 어떻게 mapping되는지를 robot 데이터로 익히도록 구성된다. 대부분 real-world 데이터이고 InternData-A1 같은 photorealistic simulation 데이터를 함께 넣어 VLA policy가 학습·평가되는 simulator와의 간극을 줄인다.

주행 데이터는 trajectory를 공통 waypoint 형식으로 맞추고 ego maneuver가 바뀌는 시점을 기준으로 2–8초 clip으로 자른 뒤 caption을 붙인다. Navigation 데이터는 256×256, 10 FPS의 1인칭 RGB 영상과 자연어 지시의 쌍이며 평균 trajectory 길이는 약 8.2 m다.

### 2.5 Human-to-robot transfer 데이터

실제 로봇으로 데이터를 모으지 않고 cross-embodiment 대응 관계를 배우게 하려고 두 가지 source를 만든다.

첫째는 사람 영상에서 로봇 영상을 만드는 paired H2R 데이터셋이다.

```mermaid
flowchart LR
    H["Egocentric bimanual<br/>human video"] --> K["MANO<br/>3D hand keypoint"]
    K --> R["End-effector<br/>trajectory retargeting"]
    H --> I["Video inpainting<br/>(사람 손 제거)"]
    R --> J["MuJoCo IK<br/>14개 robot arm rendering"]
    I --> J
```

1인칭 양손 human video에서 MANO로 손의 3D keypoint를 추정하고 이를 로봇 end-effector 궤적으로 retargeting한다. 동시에 video inpainting으로 영상에서 손을 지우고 MuJoCo IK로 14개 robot arm을 그 자리에 rendering한다. Episode마다 원본 human video, 손을 지운 장면, 순수 simulation, robot overlay의 네 가지 video가 정렬되어 나온다. 저자들은 같은 장면에서 14개 embodiment를 다루기 때문에 editing 능력이 여러 로봇 형태로 일반화된다고 본다. 이 가운데 "손을 지운 장면"과 "robot rendering"이 3.5절 Scene2Robot의 condition 입력이 된다.

둘째는 약 8만 episode의 photometric pair다. 단순한 renderer는 조명, 그림자, 반사를 표현하지 못해 실제 영상과 차이가 난다. 그래서 InternData-A1의 Isaac Sim 렌더링(조명·그림자 반영)을 MuJoCo 영상과 짝지었다. MuJoCo 쪽은 같은 dynamics parameter와 URDF를 쓰고 조명·그림자 없이 렌더링했다. Geometry와 시점은 같고 사실감만 다른 쌍이므로 단순 렌더링을 사실적인 영상으로 바꾸는 mapping을 배울 수 있다. Franka Emika Panda, AgileX Split Aloha, ARX Lift2, AgiBot Genie1 네 로봇을 쓴다.

### 2.6 Data processing pipeline

<figure markdown="span">
  ![4단계 데이터 처리 파이프라인](../assets/qwen-robotworld/04_data_pipeline.png){ width="880" }
  <figcaption>Figure 2</figcaption>
</figure>

이 pipeline은 출처마다 형식이 다른 raw data를 형식이 일관된 고품질 training sample로 바꾼다.

| 단계 | 이름 | 하는 일 |
|---|---|---|
| Stage 1 | Video Quality Filtering | 유효성, motion 품질, 중복, 조명을 검사하고 FPS를 표준화 |
| Stage 2 | Video Preprocess | source에 맞는 연산으로 균일한 구조의 clip을 만듦 |
| Stage 3 | Video Caption | five-layer annotation으로 viewpoint를 명시한 caption 생성 |
| Stage 4 | Caption Quality Filtering | caption을 검사하고, 미달이면 Stage 3에서 다시 만듦 (closed loop) |

Stage 1은 그림에 다섯 검사 항목이 적혀 있지만 본문은 이 단계를 Raw Data Collection으로 설명하고 세부 필터링 기준은 따로 밝히지 않는다.

Stage 2에서는 다섯 가지 연산을 source에 따라 골라 쓴다.

- Sub-task splitting — 긴 episode를 시작·종료 state가 분명한 segment로 나눈다. 일정 길이로 기계적으로 자를 때 동작이 중간에 끊기는 문제를 막는다.
- Frame interpolation — frame rate가 낮은 영상의 중간 frame을 채워 연속 동작을 보존한다.
- Frame extraction — 2–8초짜리 짧은 task에서 approach, contact, manipulation, result 국면이 모두 담기도록 frame을 뽑는다.
- Main-view selection — 여러 camera 중 상호작용이 가장 잘 보이는 view 하나를 고른다.
- Multi-view concatenation — 동기화된 2–4개 view를 가로로 이어 붙인다. Architecture를 고치지 않고도 view 사이의 기하 일관성을 배우게 하려는 장치다.

<figure markdown="span">
  ![Stage 3에서 쓰는 annotation prompt template](../assets/qwen-robotworld/05_annotation_prompt.png){ width="760" }
  <figcaption>Annotation prompt template</figcaption>
</figure>

Stage 3에서는 annotation model에 video clip과 함께 `{{embodiment_type}}`, `{{viewpoint_type}}`을 변수로 넣고 2.2절의 analysis phase(Layer 1–3)와 generation phase(Layer 4–5)를 순서대로 작성하게 한다. 함께 주는 quality constraint는 네 가지다. 동작과 물체 상호작용만 쓸 것(operation focus), viewpoint 종류와 역할을 밝힐 것(viewpoint definition), 눈에 보이는 것만 쓸 것(objectivity), 모든 결과를 영상에서 확인할 수 있을 것(physical verifiability).

Stage 4는 caption을 검사해 기준에 못 미치면 Stage 3으로 돌려보낸다.

1. LLM judge 채점 — caption이 영상과 맞는지, 충분히 구체적인지, 명령으로 쓸 수 있는지, 시점 표현이 일관된지 본다.
2. 사람 검토 — 판정이 애매하거나 데이터가 적은 domain의 caption은 사람이 확인한다.
3. 전용 prompt로 재작성 — 야외 조명, 액체 붓기, humanoid 양손 협응처럼 특정 유형에서 계속 실패하면 그 유형에 맞춘 prompt를 새로 만들어 다시 annotation한다.

기준을 통과할 때까지 이 과정을 반복한다.

## 3. Model

### 3.1 전체 구조

<figure markdown="span">
  ![Qwen-RobotWorld 전체 구조](../assets/qwen-robotworld/06_architecture.png){ width="760" }
  <figcaption>Figure 3</figcaption>
</figure>

모델은 world model 식의 세 요소에 하나씩 대응하는 세 구성 요소로 이루어진다.

| 구성 요소 | 역할 | 사양 |
|---|---|---|
| MLLM | action encoder | frozen Qwen2.5-VL 7B |
| VAE | state encoder/decoder | Wan-VAE 127M (encoder 54M + decoder 73M) |
| MMDiT | transition function | double-stream, 20B |

### 3.2 Double-stream MMDiT

MMDiT는 transition function $f$를 맡는다. 현재 state $s_t$와 language action $a_t$를 condition으로 받고, 생성할 미래 frame 자리를 noise로 채워 둔 뒤 denoising해서 다음 state의 latent를 얻는다. 이 latent를 VAE decoder가 영상으로 복원한다.

```mermaid
flowchart LR
    A["Language action a(t)<br/>Qwen2.5-VL feature"] --> U["Understanding stream"]
    S["현재 frame s(t) latent (t = 0)<br/>+ 미래 frame noisy latent"] --> G["Generation stream"]
    U --> J["Joint attention<br/>× 60 blocks"]
    G --> J
    J --> O["다음 state s(t+1) latent<br/>→ VAE decoder"]
```

| 구성 | 하는 일 |
|---|---|
| Understanding stream | action 담당. Qwen2.5-VL의 마지막 layer hidden state $h=\phi(S)$를 학습 가능한 connector로 projection해 입력 |
| Generation stream | state 담당. VAE latent 입력. 현재 frame은 timestep 0으로 고정(TI2V)하고, 생성할 미래 frame은 noisy latent로 둠 |
| Joint attention | 60개 block마다 두 stream이 서로를 참조. denoising 내내 action 정보와 영상 정보가 양방향으로 섞임 |

논문에 따르면 모든 block에서 joint attention이 일어나므로 생성되는 frame이 현재 장면에서 이어지면서 instruction을 따르게 된다. 규모는 double-stream block 60개, attention head 24개(head dim 128), hidden size 3,072, patch 2×2이고, video token을 최대 48,360개까지 처리한다.

### 3.3 MLLM as action encoder

Action encoder로는 Qwen2.5-VL 7B를 고정해서 쓴다. 입력 텍스트 $S$의 마지막 layer hidden state $h=\phi(S)$를 action condition으로 사용한다. T5나 CLIP 같은 경량 text encoder 대신 MLLM을 쓴 이유로 논문은 두 가지를 든다.

- 깊은 언어 이해 — 여러 조건이 얽힌 compositional instruction도 정확히 파싱해, 세밀한 state transition을 제어하는 condition signal로 바꾼다.
- 내재된 world knowledge — MLLM이 이미 아는 지식이 물리적으로 타당한 transition의 범위를 암묵적으로 좁힌다. 논문이 드는 예는 로봇 팔이 link 길이가 고정되고 joint 제약이 있는 rigid body라는 지식이다.

여기에 4.2절의 T2I co-training을 함께 쓰면, 따로 geometric prompt를 주지 않아도 frame 사이에서 물체가 변형되는 문제를 막을 수 있다고 한다. 논문은 이런 object deformation을 semantic grounding이 없는 모델에서 흔한 failure mode로 꼽는다.

### 3.4 Asymmetric 3D RoPE

Position encoding은 시간, 높이, 너비를 각각 독립적으로 인코딩하는 3D RoPE다. Head dimension 128을 균등하게 나누지 않는다.

| 축 | 차원 | 이유 |
|---|:---:|---|
| Temporal | 16 | 인접 frame끼리 상관이 강함 |
| Height · Width | 56 · 56 | 물체 위치와 장면 배치의 다양성이 큼 |

설정값은 `pe_axes_dim = [16, 56, 56]`이다. 여기에 Scalable RoPE를 적용해 inference 때 다양한 해상도와 길이로 생성할 수 있게 했다.

### 3.5 Scene2Robot

Scene2Robot은 사람이 시연한 영상을, 같은 장면에서 로봇이 그 작업을 하는 영상으로 바꾼다. 새 모델을 따로 만들지 않고 지금까지 본 backbone을 구조 그대로 쓰면서 입력을 넣는 방식만 바꾼다. 논문은 이 방식에 multi-segment conditioning이라는 이름을 붙였다.

#### First-frame conditioning (TI2V baseline)

출발점은 첫 frame과 텍스트로 video를 만드는 TI2V다.

1. 첫 frame의 VAE latent를 generation stream에 넣고 timestep을 0으로 두며, denoising loss에서는 뺀다.
2. 텍스트 instruction은 frozen Qwen2.5-VL을 거쳐 understanding stream으로 들어간다.
3. 모든 layer의 joint attention이 두 신호를 섞는다. 생성 token이 첫 frame(visual anchor)과 action 설명을 동시에 참조하므로, 첫 장면에서 이어지면서 command를 따르는 video가 만들어진다.

#### Multi-segment 확장

<figure markdown="span">
  ![Scene2Robot의 multi-segment conditioning](../assets/qwen-robotworld/07_scene2robot.png){ width="760" }
  <figcaption>Figure 4</figcaption>
</figure>

논문은 human-to-robot transfer를 video editing 문제로 본다. 배경, 물체 배치, 조명 같은 장면 정보와 target 로봇의 움직임을 모두 참고해야 하기 때문이다. 그래서 condition을 첫 frame 한 장에서 영상 segment 두 개로 늘리고 생성할 segment와 시간 축으로 이어 붙여 하나의 sequence로 넣는다.

| Segment (각 F frames) | 입력 | 모델에 주는 정보 | 학습 |
|---|---|---|---|
| 1. Scene condition | 사람 손을 mask로 지운 원본 시연 영상 | appearance, spatial layout, object state | t = 0, loss 제외 |
| 2. Robot reference | MuJoCo로 rendering한 robot 실행 영상 | target robot의 kinematic trajectory, morphology | t = 0, loss 제외 |
| 3. Generation | noisy latent | 최종 photorealistic robot 실행 영상으로 denoising | gradient update |

3D RoPE가 segment마다 다른 temporal index 범위를 주기 때문에 모델은 세 segment를 구분할 수 있다. 생성 token은 joint attention으로 장면(segment 1), 로봇 동작(segment 2), understanding stream의 action 의미에 동시에 attend하는데, 논문은 이를 tripartite conditioning이라고 부른다. 세 segment 모두 같은 VAE–MMDiT pipeline에서 처리된다.

## 4. Training

### 4.1 General + Expert joint training

학습 방식은 논문 용어로 General + Expert joint training paradigm이다. 일반 장면 생성과 로봇 manipulation 예측을 하나의 자연어 interface로 묶어 둘 다 같은 conditional video generation task로 학습하고, 학습 내내 general data와 embodied data 양쪽에서 gradient를 받는다. Formulation이 같으므로 general world prior와 embodied action prior가 같은 backbone 안에서 서로를 보강하고 여러 시나리오와 task를 함께 학습해도 안정적이라고 저자들은 본다.

| 단계 | 목표 | 학습 방식 |
|---|---|---|
| Pretraining | 폭넓은 general world 기반 | general data 중심, T2I · T2V · TI2V joint training |
| SFT | embodied 전문성 심화 | embodied data를 4 phase로 늘리고, 모든 batch에 general data 유지 |

### 4.2 Pretraining

Pretraining에서는 general data로 기본적인 world 지식을 익힌다.

| Prior | 데이터 | 모델이 배우는 것 |
|---|---|---|
| General world | 자연 경관, 일상, 스포츠를 담은 video platform 14곳의 real-world sample 200M+ | object motion, 조명 변화, collision dynamics 같은 domain과 무관한 prior |
| Human interaction | Ego4D, EPIC-Kitchens 등 1인칭 손 조작 영상 | 잡기, 도구 사용, 물체 조작의 action prior와 affordance |
| Multi-view | multi-camera 동기화 observation + 3D RoPE spatial encoding | 이후 multi-view 생성의 기반이 되는 초기 cross-view 기하 일관성 |

논문은 사람 시연이 general과 embodied를 잇는 다리 역할을 하고 여기서 배운 것이 이후 로봇 조작으로 전이된다고 설명한다.

Pretraining의 또 다른 축은 multi-task joint training이다. 하나의 backbone에서 T2I(text → image), T2V(text → video), TI2V(첫 frame + text → video)를 함께 학습한다. T2I는 general image에서 선명한 visual representation을 배우는 visual quality anchor 역할을 한다. 저자들에 따르면 여기서 익힌 물체 형태(morphology) 지식이 공유 backbone을 거쳐 video 생성으로 넘어가 video 속 물체가 변형되거나 identity가 바뀌는 문제를 막는다. Task 비율은 순수 T2I로 시작해 점차 세 task를 함께 학습하는 쪽으로 옮겨 간다.

### 4.3 SFT — embodied 지식의 단계적 주입

SFT에서는 embodied 데이터를 네 phase에 걸쳐 점점 늘린다.

| Phase | 늘리는 데이터 | 목적 |
|:---:|---|---|
| 1 | multi-embodiment robot + 사람 손 manipulation | 사람 손 데이터로 embodiment 간 공통점을, robot 데이터로 구체적인 실행 표현을 익힘 |
| 2 | wrist-view, third-person view | viewpoint 범위 확장 |
| 3 | multi-view concatenated training | 여러 camera의 첫 frame을 이어 붙여 모든 view의 다음 frame을 동시에 생성. attention이 view 간 대응을 학습 |
| 4 | 고난도 task(pouring, folding, bimanual, multi-material) + long-horizon | embodied 능력의 한계를 끌어올림 |

데이터 비율은 embodied 70%, general 30%다. Embodied 안에서는 manipulation이 약 90%의 sampling weight를 받고 multi-view concatenation과 navigation·driving이 각각 약 5%를 받는다. General data가 모든 batch에 들어가므로 embodied 전문성과 general world modeling 능력이 trade-off 없이 함께 발전한다고 논문은 설명한다.

### 4.4 Training objective와 infrastructure

학습 objective는 flow matching이다. 입력 video는 VAE encoder로 latent로 바꾸고 noise는 standard normal 분포에서 뽑는다. 텍스트 입력은 Qwen2.5-VL이 guidance signal로 인코딩한다.

| 설정 | 하는 일 |
|---|---|
| Timestep sampling | log-normal 분포에서 뽑고, video 길이에 따라 분포를 조정 (adaptive shifting) |
| TI2V 첫 frame | 첫 frame의 timestep을 0으로 고정해 생성이 주어진 첫 장면에 맞춰지게 함 |

인프라는 Megatron-LM의 hybrid parallelism으로 학습했다. 일부 activation을 저장하지 않고 다시 계산하는 selective activation recomputation을 dual-stream block 일부에만 적용해 memory 사용량과 학습 속도의 균형을 맞췄다.

## 5. Experiments

### 5.1 평가 설정

| Benchmark | 평가 대상 | 구성 · 방식 |
|---|---|---|
| EWMBench | embodied world model의 장면 · 동작 · 의미 | 7 task, 21 sample |
| DreamGen Bench | 생성한 robot video의 instruction following · physics alignment | GR1 로봇의 Env · Object · Behavior subset. IF는 Qwen2.5-VL이 평가 |
| PBench | physical behavior 이해 + visual quality | 6 domain QA(Qwen2.5-VL 채점) + VBench 8개 지표, 두 점수의 평균 |
| WorldModelBench | instruction following · common sense · physics adherence | 7 domain, 56 subdomain, 350 instance. 물리 위반 5유형 |

비교 대상은 범용 video 생성 모델 다섯 개(Sora2, Veo3, Wan2.6, Kling, LTX-2)와 embodied world model 다섯 개(Cosmos, WoW, LVP, Vidar, GigaWorld)다. 아래 접힌 표에서 굵은 글씨는 열별 최고값이다.

### 5.2 EWMBench

<figure markdown="span">
  ![EWMBench 결과](../assets/qwen-robotworld/08_ewmbench.png){ width="820" }
  <figcaption>Table 2</figcaption>
</figure>

EWMBench는 embodied world model 전용 benchmark로, 장면·동작·의미 세 측면을 본다.

- Scene — SceneC는 영상 내내 장면 배치와 시점이 유지되는지를 frame 간 feature 유사도로 본다.
- Motion — 생성 영상에서 뽑은 end-effector 궤적을 정답 궤적과 비교한다. HSD는 두 궤적 사이의 최대 공간 오차, nDTW는 궤적 모양과 시간 정렬, Dyn은 속도와 가속도 패턴의 유사도다. 거리 값은 역수로 바꿔 모두 높을수록 좋다.
- Semantics — Diversity는 생성 결과의 다양성, BLEU와 CLIP은 MLLM이 생성 영상을 보고 쓴 설명이 task instruction이나 정답 단계 설명과 얼마나 맞는지, Logics는 없는 물체를 조작하는 것 같은 상식 위반이 없는지를 본다.

Qwen-RobotWorld는 Overall 4.60으로 종합 1위이며 2위 LVP(4.05)를 0.55 앞선다. 궤적 일치도를 보는 HSD는 0.566으로 LVP의 0.425보다 33% 높다. SceneC 0.914와 Logics 1.00도 가장 높다.

??? note "Table 2 전체 수치"
    | Type | Model | SceneC | HSD | Dyn | nDTW | Diversity | BLEU | CLIP | Logics | Overall |
    |:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
    | General | Veo3 | 0.8415 | 0.2130 | 0.1932 | 0.1613 | 0.0221 | 0.2139 | 0.8965 | 0.9474 | 3.49 |
    |  | Wan2.6 | 0.6712 | 0.2034 | 0.0900 | 0.1715 | 0.0502 | 0.1616 | 0.8743 | **1.0000** | 3.22 |
    |  | Kling26 | 0.8211 | 0.3272 | 0.1822 | 0.3423 | 0.0173 | **0.2591** | 0.9014 | **1.0000** | 3.85 |
    |  | LTX-2 | 0.7850 | 0.2076 | 0.1283 | 0.2443 | 0.0120 | 0.1425 | 0.8869 | 0.5000 | 3.01 |
    |  | Sora2 | 0.8526 | 0.2807 | **0.3494** | 0.2754 | 0.0314 | 0.2466 | **0.9100** | 0.9474 | 3.89 |
    | Embodied | Cosmos | 0.7963 | 0.2500 | 0.2052 | 0.2533 | **0.0803** | 0.1230 | 0.8458 | 0.7333 | 3.29 |
    |  | GigaWorld | 0.8707 | 0.3050 | 0.0849 | 0.2783 | 0.0278 | 0.2048 | 0.8873 | 0.9000 | 3.56 |
    |  | LVP | 0.8795 | 0.4248 | 0.0433 | 0.6226 | 0.0093 | 0.2179 | 0.8995 | 0.9524 | 4.05 |
    |  | Vidar | 0.7341 | 0.1877 | 0.1520 | 0.1769 | 0.0653 | 0.1607 | 0.8821 | 0.9411 | 3.30 |
    |  | WoW | 0.8866 | 0.2494 | 0.0529 | 0.2566 | 0.0266 | 0.1932 | 0.9001 | 0.9524 | 3.52 |
    |  | Qwen-RobotWorld | **0.9142** | **0.5660** | 0.3429 | **0.6708** | 0.0114 | 0.2079 | 0.8834 | **1.0000** | **4.60** |

### 5.3 DreamGen Bench

<figure markdown="span">
  ![DreamGen Bench 결과](../assets/qwen-robotworld/09_dreamgen_bench.png){ width="620" }
  <figcaption>Table 3</figcaption>
</figure>

DreamGen Bench는 GR1 로봇의 environment, object, behavior generalization 세 subset에서 instruction following(IF)과 physics alignment(PA)를 측정한다.

Total 4.952로 종합 1위이고 LVP가 4.758, WoW가 4.728로 뒤를 잇는다. Object subset의 IF는 0.878로 가장 높다. 논문은 이를 object 단위의 compositional generalization이 뛰어난 결과로 본다. PA는 세 subset에서 0.78–0.84로 고르다. Behavior subset의 IF는 0.832로 LVP(0.889), GigaWorld(0.884)보다 낮은데, 저자들은 long-horizon behavior generalization을 앞으로 개선할 방향으로 꼽는다.

??? note "Table 3 전체 수치"
    | Model | Env PA | Env IF | Object PA | Object IF | Behavior PA | Behavior IF | Total |
    |:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
    | Cosmos-sft | 0.709 | 0.655 | 0.775 | 0.720 | 0.649 | 0.621 | 4.129 |
    | LVP | 0.810 | 0.772 | 0.745 | 0.829 | 0.713 | **0.889** | 4.758 |
    | Vidar | 0.445 | 0.647 | 0.478 | 0.726 | 0.394 | 0.651 | 3.341 |
    | GigaWorld | 0.621 | **0.933** | 0.500 | 0.852 | 0.426 | 0.884 | 4.216 |
    | WoW | 0.793 | 0.826 | 0.755 | 0.849 | **0.809** | 0.696 | 4.728 |
    | Qwen-RobotWorld | **0.828** | 0.793 | **0.840** | **0.878** | 0.781 | 0.832 | **4.952** |

### 5.4 PBench

<figure markdown="span">
  ![PBench 결과](../assets/qwen-robotworld/10_pbench.png){ width="820" }
  <figcaption>Table 4</figcaption>
</figure>

PBench는 물리 현상 이해와 영상 품질을 함께 본다. Domain score는 자율주행, 로봇, 산업, 물리, 사람, 상식 여섯 domain의 QA를 Qwen2.5-VL이 채점하고 quality score는 VBench의 여덟 개 지표로 구한다. Overall은 두 점수의 평균이다.

| 지표 | 의미 |
|---|---|
| I2V-Bg, I2V-S | 입력 이미지의 배경과 주체가 영상에서 유지되는지 |
| Aes, Img | 미적 품질, 노이즈나 흐림 같은 화질 |
| Bg-Con, Sub-Con | frame 사이 배경과 주체의 일관성 |
| Mot | 움직임의 부드러움 |
| O-Con | 영상과 텍스트의 전반적인 일치도 |

Overall 0.804는 open-source 모델 중 가장 높다. Domain score 0.857은 closed-source를 포함해 3위, Motion smoothness 0.990은 open-source 중 2위다. 반면 aesthetic 0.455와 imaging 0.649는 상대적으로 낮다. 저자들은 embodied task용으로 범용 모델보다 낮은 해상도로 출력하기 때문이라고 설명하며 이 해상도로도 downstream robot control에는 충분하다고 밝힌다.

??? note "Table 4 전체 수치"
    | Type | Model | I2V-Bg | I2V-S | Aes | Img | Bg-Con | Mot | Sub-Con | O-Con | Quality | Domain | Overall |
    |:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
    | General | Veo3 | 0.975 | 0.980 | **0.526** | 0.698 | 0.938 | **0.994** | 0.927 | 0.128 | 0.771 | **0.882** | **0.827** |
    |  | Wan2.6 | 0.856 | 0.843 | 0.514 | **0.719** | 0.906 | 0.978 | 0.843 | 0.136 | 0.724 | 0.832 | 0.778 |
    |  | Sora2 | 0.981 | 0.973 | 0.487 | 0.672 | **0.961** | **0.994** | 0.954 | 0.129 | 0.769 | 0.841 | 0.805 |
    |  | Kling26 | **0.982** | 0.979 | 0.521 | 0.699 | 0.920 | 0.990 | 0.927 | 0.124 | 0.768 | 0.874 | 0.821 |
    |  | LTX-2 | 0.948 | 0.955 | 0.506 | 0.622 | 0.932 | 0.986 | 0.904 | 0.118 | 0.746 | 0.845 | 0.796 |
    | Embodied | Cosmos | 0.974 | 0.973 | 0.470 | 0.663 | 0.940 | 0.989 | 0.931 | **0.160** | 0.763 | 0.840 | 0.802 |
    |  | LVP | 0.979 | **0.981** | 0.515 | 0.679 | 0.954 | 0.991 | **0.962** | 0.116 | **0.772** | 0.812 | 0.792 |
    |  | GigaWorld | 0.957 | 0.944 | 0.495 | 0.641 | 0.925 | 0.984 | 0.892 | 0.128 | 0.746 | 0.841 | 0.794 |
    |  | Vidar | 0.935 | 0.922 | 0.501 | 0.573 | 0.912 | 0.982 | 0.863 | 0.120 | 0.726 | 0.810 | 0.768 |
    |  | WoW | 0.967 | 0.957 | 0.517 | 0.689 | 0.941 | 0.980 | 0.929 | 0.111 | 0.761 | 0.786 | 0.774 |
    |  | Qwen-RobotWorld | 0.956 | 0.943 | 0.455 | 0.649 | 0.956 | 0.990 | 0.933 | 0.124 | 0.751 | 0.857 | 0.804 |

### 5.5 WorldModelBench

<figure markdown="span">
  ![WorldModelBench 결과](../assets/qwen-robotworld/11_worldmodelbench.png){ width="820" }
  <figcaption>Table 5</figcaption>
</figure>

WorldModelBench는 instruction following(0–3점), 상식(frame 품질과 시간적 품질), 물리 법칙 준수(뉴턴 법칙, 질량 보존, 유체, 관통, 중력의 다섯 가지 위반 유형)를 본다.

Total 8.99는 open-source 중 1위이고 전체로는 closed-source인 Wan2.6(9.27)과 Veo3(9.25) 다음인 3위다. 물리 항목에서는 Newton, Mass, Fluid, Gravity 네 가지에서 1.00을 받았고 Penetration은 0.94다. Physics Overall 4.94는 Kling26(5.00) 다음이다. Instruction following은 3점 만점에 2.33이다. 논문에 따르면 상식 점수 차이는 낮은 출력 해상도 때문이다.

??? note "Table 5 전체 수치"
    | Type | Model | Instr. (0–3) | CS Frame | CS Temp | CS Overall | Newton | Mass | Fluid | Penetr. | Grav. | Phys. Overall | Total |
    |:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
    | General | Veo3 | **2.52** | 0.98 | 0.95 | 1.93 | **1.00** | 0.89 | 0.99 | 0.91 | **1.00** | 4.80 | 9.25 |
    |  | Wan2.6 | 2.50 | 0.99 | 0.95 | 1.94 | **1.00** | 0.89 | 0.99 | 0.94 | **1.00** | 4.83 | **9.27** |
    |  | Sora2 | 2.21 | 0.96 | 0.93 | 1.88 | **1.00** | 0.91 | 0.99 | 0.95 | **1.00** | 4.84 | 8.93 |
    |  | Kling26 | 1.59 | 0.97 | **1.00** | **1.97** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **5.00** | 8.55 |
    |  | LTX-2 | 1.97 | 0.69 | 0.62 | 1.32 | 0.99 | 0.60 | **1.00** | 0.73 | **1.00** | 4.32 | 7.61 |
    | Embodied | Cosmos | 2.14 | **1.00** | 0.94 | 1.94 | **1.00** | 0.92 | **1.00** | 0.94 | **1.00** | 4.86 | 8.94 |
    |  | LVP | 2.01 | 0.89 | 0.91 | 1.80 | **1.00** | 0.93 | 0.99 | 0.95 | **1.00** | 4.87 | 8.67 |
    |  | GigaWorld | 2.13 | 0.59 | 0.46 | 1.05 | **1.00** | 0.48 | 0.99 | 0.69 | 0.98 | 4.13 | 7.31 |
    |  | Vidar | 1.62 | 0.54 | 0.45 | 0.99 | **1.00** | 0.56 | **1.00** | 0.85 | **1.00** | 4.40 | 7.01 |
    |  | WoW | 2.05 | 0.76 | 0.65 | 1.41 | **1.00** | 0.65 | 0.99 | 0.81 | **1.00** | 4.45 | 7.91 |
    |  | Qwen-RobotWorld | 2.33 | 0.87 | 0.85 | 1.72 | **1.00** | **1.00** | **1.00** | 0.94 | **1.00** | 4.94 | 8.99 |

### 5.6 정성 분석 ① Language grounding

여기서부터는 정성 분석이다. 그림에 나온 생성 결과의 영상 버전은 [Qwen 블로그](https://qwen.ai/blog?id=qwen-robotworld)에서 볼 수 있다.

<figure markdown="span">
  ![contrastive instruction과 complex instruction 생성 결과](../assets/qwen-robotworld/12_language_grounding.png){ width="760" }
  <figcaption>Figure 5</figcaption>
</figure>

(a) Contrastive instruction following은 같은 첫 장면에서 instruction의 keyword 하나만 바꾼 쌍이다. 생성된 동작이 바뀐 keyword에 맞게 달라진다.

| 바뀐 요소 | 왼쪽 | 오른쪽 |
|---|---|---|
| 대상 object | Pick up the **red strawberry** from the table. | Pick up the **yellow potato** from the table. |
| 목적지 | … place it on the **wooden tray**. | … place it on the **white paper**. |
| Action 종류 | Take the glue stick and **hand it to the person**. | Take the glue stick and **put it in the penholder**. |

(b) Complex instruction following은 여러 단계가 서로 의존하는 instruction이다. 루빅스 큐브 두 개를 차례로 잡아 트레이 위에 2층으로 쌓는 task와, 빨간 파프리카와 노란 파프리카를 차례로 집어 카메라 기준 왼쪽부터 오른쪽으로 놓는 task를 보여 준다. 논문은 이런 instruction을 별도 sub-task prompt 없이 시간적으로 일관된 실행으로 분해한다고 보고한다.

### 5.7 정성 분석 ② Embodiment · task · viewpoint 일반화

<figure markdown="span">
  ![cross-embodiment, cross-task, multi-view 생성 결과](../assets/qwen-robotworld/13_generalization.png){ width="820" }
  <figcaption>Figure 6</figcaption>
</figure>

- (A) Cross-embodiment — single-arm gripper, dual-arm, humanoid, dexterous hand 네 형태에 같은 instruction("Pick up the object and place it in the container")을 준다. 논문은 embodiment별 조정 없이 서로 다른 형태의 로봇을 움직인다는 점을 자연어가 범용 action interface라는 근거로 든다.
- (B) Cross-task × environment — 주방에서 그릇을 싱크대로 옮기기, 거실에서 천 접고 정리하기, 테이블에서 사람–로봇 handover다. Task마다 그에 맞는 접촉 dynamics가 나타난다고 논문은 설명한다.
- (C) Multi-view consistency — main, wrist-left, wrist-right 세 camera를 동시에 생성한 결과다. 시점이 달라도 물체와 궤적이 서로 맞게 유지된다.

본문과 캡션에는 (B)에 과일 pick-and-place를 포함한 네 task가 있고 (C)가 (B) 첫 row와 같은 episode라고 적혀 있지만 공개된 PDF의 그림에는 세 row만 있고 (C)의 슈퍼마켓 장면도 (B)와 다르다. 위 설명은 그림을 기준으로 했다.

### 5.8 Zero-shot robustness

<figure markdown="span">
  ![LVP, Cosmos2.5-14B와의 zero-shot 비교](../assets/qwen-robotworld/14_zeroshot_comparison.png){ width="720" }
  <figcaption>Figure 7</figcaption>
</figure>

종합 점수에는 instruction 불일치, view 간 불일치, 일반적인 화질 저하라는 서로 다른 실패 원인이 섞일 수 있다. 이를 나눠 보려고 Unitree G1 로봇의 네 task에서 LVP, Cosmos2.5-14B와 같은 첫 frame, prompt, camera 배치로 나란히 생성했다. 논문은 Qwen-RobotWorld가 language에 맞는 실행과 multi-view 일관성을 유지했다고 보고한다. LVP는 task를 끝까지 수행하지 못하는 경우가 많았고 Cosmos2.5-14B는 task가 복잡할수록 instruction과 결과가 어긋나는 경향이 있었다.

<figure markdown="span">
  ![RoboTwin-IF zero-shot 생성 사례](../assets/qwen-robotworld/15_robotwin_if.png){ width="720" }
  <figcaption>Figure 8</figcaption>
</figure>

RoboTwin-IF는 RoboTwin simulator 위에 새로 만든 복잡한 task로 구성한 instruction-following benchmark다. 학습에는 open-source RoboTwin 데이터를 소량만 넣었다. 논문에 따르면 여기서도 zero-shot으로 instruction을 따르고 multi-view 일관성을 안정적으로 유지했다. Figure 8은 task마다 첫 frame과 마지막 frame을 포함해 균일하게 뽑은 10개 frame이다. 본문은 RoboTwin-IF의 정량 결과를 언급하지만 보고서에 수치 표는 없다.

### 5.9 Cross-domain generalization

<figure markdown="span">
  ![여덟 종류 로봇에 대한 human-to-robot transfer](../assets/qwen-robotworld/16_human_to_robot.png){ width="820" }
  <figcaption>Figure 9</figcaption>
</figure>

Human-to-robot transfer에서 각 row의 왼쪽은 사람 시연, 오른쪽은 Scene2Robot으로 합성한 로봇 실행이다. ARX-L5, Kinova Gen3, PIPER, xArm7, Franka Panda, Sawyer, KUKA iiwa, Kinova Jaco 여덟 종류를 보여 준다. Task 의도는 유지하면서 로봇별 기구학 제약에 맞게 동작이 조정된다.

<figure markdown="span">
  ![자율주행과 실내 navigation 생성 결과](../assets/qwen-robotworld/17_mobility.png){ width="820" }
  <figcaption>Figure 10</figcaption>
</figure>

Mobility 생성에서 왼쪽은 자율주행(Bench2Drive, NVIDIA PhysicalAI-AD, Sekai, Waymo), 오른쪽은 VLNVerse 기반 1인칭 실내 navigation이다. 논문은 이 결과들로부터 학습한 transition model이 특정 embodiment나 시나리오를 넘어 일반화된다고 결론짓는다.

## 6. 결론

논문은 Qwen-RobotWorld를 language-conditioned world model로 정리한다. 자연어를 공통 action interface로 삼아 manipulation, 자율주행, 실내 navigation, human-to-robot transfer를 하나로 묶은 모델이다. 구성은 MLLM action encoding을 쓰는 double-stream MMDiT, 여러 embodiment의 action을 자연어로 정렬한 EWK 데이터, general prior 위에 embodied 전문성을 쌓는 단계적 curriculum의 세 축이다. 저자들은 하나의 backbone을 synthetic data 생성, policy 평가, action planning에 맞게 adaptation할 수 있다고 하며, 이 연구가 downstream robot learning과 control에 실제로 쓸 수 있는 embodied world model의 토대가 되기를 기대한다고 밝힌다.

## 7. 마무리

| 구성 | 역할 | 핵심 설계 |
|---|---|---|
| EWK 데이터 | 이질적인 action을 자연어로 통일 | 20+ embodiment, 500+ action category, 8.6M pair(embodied 70% / general 30%), five-layer annotation, closed-loop caption filtering |
| MLLM | action encoder | frozen Qwen2.5-VL 7B, 마지막 layer hidden state |
| VAE | state encoder/decoder | Wan-VAE 127M |
| MMDiT | transition function | 20B, double-stream block 60개, 모든 block에서 joint attention, asymmetric 3D RoPE [16, 56, 56] |
| Scene2Robot | 사람 시연 → 로봇 실행 영상 | scene + robot reference + generation의 3 segment, condition은 t = 0이고 loss에서 제외 |
| Training | general prior → embodied 전문성 | pretraining(T2I · T2V · TI2V) → 4-phase SFT, 모든 batch에 general data, flow matching |

| EWMBench | DreamGen Bench | WorldModelBench | PBench |
|:---:|:---:|:---:|:---:|
| 4.60 · 1위 | 4.952 · 1위 | 8.99 · open-source 1위 | 0.804 · open-source 1위 |

## 참고문헌

- [Qwen-RobotWorld Technical Report (arXiv)](https://arxiv.org/abs/2606.17030)
- [Qwen-RobotWorld (Qwen Blog)](https://qwen.ai/blog?id=qwen-robotworld)
- [Qwen2.5-VL Technical Report (arXiv)](https://arxiv.org/abs/2502.13923)
- [Wan: Open and Advanced Large-Scale Video Generative Models (arXiv)](https://arxiv.org/abs/2503.20314)
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis, SD3 (arXiv)](https://arxiv.org/abs/2403.03206)
- [Flow Matching for Generative Modeling (arXiv)](https://arxiv.org/abs/2210.02747)
- [Cosmos World Foundation Model Platform for Physical AI (arXiv)](https://arxiv.org/abs/2501.03575)
- [Large Video Planner Enables Generalizable Robot Control, LVP (arXiv)](https://arxiv.org/abs/2512.15840)
- [EWMBench: Evaluating Scene, Motion, and Semantic Quality in Embodied World Models (arXiv)](https://arxiv.org/abs/2505.09694)
- [DreamGen: Unlocking Generalization in Robot Learning through Neural Trajectories (arXiv)](https://arxiv.org/abs/2505.12705)
- [WorldModelBench: Judging Video Generation Models as World Models (arXiv)](https://arxiv.org/abs/2502.20694)
- [PBench: A Physical AI Benchmark for World Models (Hugging Face)](https://huggingface.co/datasets/nvidia/PBench)
- [RoboTwin 2.0 (arXiv)](https://arxiv.org/abs/2506.18088)
