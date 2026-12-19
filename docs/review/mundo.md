---
title: "MUNDO"
year: 2026
venue: arXiv
domain: generative-world-models
---

# MUNDO: Towards Customizable World Models

!!! info "Information"
    - **Title:** MUNDO: Towards Customizable World Models
    - **Venue:** arXiv 2026
    - **Paper:** [arXiv](https://arxiv.org/abs/2611.37932)
    - **Project:** [Project Page](https://mundo-world-model.github.io/)
    - **Presenter:** 유지형
    - **Last updated:** 2026-12-11

## Summary

MUNDO는 customizable world model이다. 한 장소를 찍은 사진 몇 장(context view)으로 그 장소 전용 world를 만들고 그 안에서 camera를 움직이거나 물체에 힘을 주거나 중력·마찰 같은 물리 조건을 바꿔 볼 수 있게 한다. NTU S-Lab, Imperial College London, Oxford, ACE Robotics 소속 저자들이 썼다.

- World state는 편집하고 실행할 수 있는 scene program으로 video model 밖에 따로 둔다. 물체는 category, 3D box, 질량·마찰·반발계수로만 표현하고 생김새는 기록하지 않는다.
- VLM agent가 3D detector의 box 후보를 장면 하나로 조합하고, 그려 본 결과를 사진과 비교하면서 수치 fitting으로 다듬는다(agentic reconstruction).
- Physics engine(MuJoCo)이 program을 실행해 움직임과 접촉을 계산하고 그 결과를 category 색만 칠한 proxy video로 그린다.
- MiniMax H3 Ref2VA를 LoRA로 fine-tune한 renderer가 proxy video를 따라가면서 context view의 생김새를 입혀 최종 영상을 만든다.
- 모듈끼리는 scene program과 proxy frame 두 interface로만 연결되므로 VLM, 3D foundation model, video foundation model의 발전을 그대로 물려받을 수 있다.
- CA-1M 3D box 복원 F1@25에서 가장 강한 baseline인 Boxer를 41.0에서 51.3으로 넘는다. Camera-controlled 생성 PSNR은 ScanNet++와 Tanks and Temples 모두에서, 물리 상호작용 영상의 trajectory IoU는 0.83으로 가장 높다.

<figure markdown="span">
  ![MUNDO 개요: context view로 만든 3D proxy world에서 탐색, 물리 상호작용, 동적 simulation](../assets/mundo/01_teaser.jpg){ width="820" }
  <figcaption>Figure 1</figcaption>
</figure>

## 1. Motivation — 특정 장면 하나를 위한 world model

### 1.1 문제 설정

World model은 world의 state와, action을 줬을 때 그 state가 어떻게 바뀌는지를 표현하는 모델이다. Robotics나 content 제작에서는 이 능력이 특정 환경 하나에 대해 필요한 경우가 많고 손에 있는 자료는 대개 사진 몇 장뿐이다.

논문이 원하는 world에서는 공간을 돌아다니고 물체를 움직이며 물리 조건이 바뀌면 움직임이 어떻게 달라지는지 simulation할 수 있어야 한다. 그러면서 두 조건을 지켜야 한다.

- 생김새와 구조는 실제로 찍은 장면과 같아야 한다.
- 움직임은 지정한 action과 물리 조건을 따라야 한다.

어려운 점은 장면의 외관, 공간 배치, action, 물리 속성이 학습 데이터에서 한 번도 같이 나온 적 없는 조합일 수 있다는 것이다.

### 1.2 기존 접근의 한계

기존 접근은 두 갈래다.

| | Video 기반 world model | Program · simulator |
|---|---|---|
| 방식 | 과거 frame과 action으로 다음 frame을 생성 | 명시적인 state와 규칙을 실행 |
| 강점 | 외관과 움직임에 대한 prior가 풍부하고, viewpoint 일관성도 좋아지는 중 | Action이나 물리 속성을 바꾸면 움직임을 다시 계산할 수 있음 |
| 약점 | 질량·마찰 같은 물리 속성이 모델 안에 숨어 있어 직접 바꿀 수 없음. 그럴듯해 보여도 물리적으로 맞는다는 보장이 없음 | 먼저 이미지에서 물체와 배치를 복원해야 함. 복원한 장면이 원본과 달라 보이고, 이를 메우려면 정밀한 geometry와 material이 필요함 |

Video 기반 모델로 관측된 궤적을 재현할 수는 있어도 그 결과는 한 가지 조건에서 일어난 일을 따라 그린 데 그친다. 힘이나 마찰을 바꿨을 때 움직임이 어떻게 달라져야 하는지는 정해 주지 못한다. 이런 개입을 지원하려면 물체, 물리 속성, 움직임을 정하는 관계를 명시적이고 실행 가능한 형태로 갖춰야 한다.

그런데 물리 계산만 놓고 보면 생김새가 없는 단순한 proxy로도 충분할 수 있다.

### 1.3 Key Idea — 기능별 모듈을 inference 시점에 조합

논문은 모델 하나가 결과 전체를 예측하게 하는 대신, inference 시점에 perception, reasoning, simulation, video generation을 각각 잘하는 모듈을 조합한다.

<figure markdown="span">
  ![End-to-end video model과 MUNDO의 모듈 조합 비교](../assets/mundo/02_key_idea.png){ width="820" }
  <figcaption>기존 방식과 MUNDO의 구조 비교 (발표 자료)</figcaption>
</figure>

MUNDO는 물체 배치와 물리 속성을 실행 가능한 world state에 담아 사진에 남아 있는 시각적 디테일과 분리한다. 이렇게 나눠 두면 세 가지를 얻는다.

- Proxy에는 상호작용에 필요한 형상만 있으면 되고 생김새는 renderer가 사진에서 가져온다.
- 장면, action, 물리 설정을 학습 때 같이 본 적 없는 조합으로 다시 묶을 수 있다.
- 더 좋은 모듈로 바꾸면 바로 이득을 본다. Agent model을 바꾼 ablation(7.4절)이 그 예다.

### 1.4 전체 구성

<figure markdown="span">
  ![MUNDO의 세 구성 요소: agentic reconstruction, code-driven simulation, proxy-conditioned rendering](../assets/mundo/03_overview.jpg){ width="880" }
  <figcaption>Figure 2</figcaption>
</figure>

MUNDO는 세 구성 요소를 명시적인 3D proxy world로 연결한다.

1. **Agentic proxy world reconstruction** — Agent가 3D detector의 box 후보를 장면 하나로 조합한 뒤 render-and-compare와 수치 fitting으로 다듬어 초기 proxy world를 만든다.
2. **Code-driven physical simulation** — Instruction이 오면 agent가 action을 scene program에 적고 physics engine이 그 program을 실행해 state의 변화를 계산한다.
3. **Proxy-conditioned video rendering** — Camera 경로를 따라 state를 그린 proxy video를 video diffusion transformer가 실제 영상처럼 rendering한다.

모듈 사이의 interface는 scene program과 proxy frame뿐이다. Scene program은 perception·reasoning을 simulation에 연결하고 simulation 결과는 proxy frame을 거쳐 video generation으로 넘어간다.

구현에서 agent는 Codex harness 위의 GPT-6 Astra, physics engine은 MuJoCo, renderer는 MiniMax H3 Ref2VA에 rank 128 LoRA를 붙여 fine-tune한 모델이다.

## 2. Related Work

### 2.1 Video World Models

과거 frame과 action으로 다음 observation을 생성하는 모델들이다([Genie](genie.md), Genie 3, DIAMOND, GameNGen, [Cosmos](cosmos.md), GameFactory). 요즘은 MiniMax H3나 Wan 같은 대형 video generator 위에 만든다. 공통 문제는 rollout이 길어지거나 camera가 제자리로 돌아올 때 장면이 달라지는 drift다. Drift를 줄이려는 시도는 세 방향에서 나왔다.

- History frame을 쓰는 방식을 바꾼다: Diffusion Forcing, Self Forcing, History-guided video diffusion, FramePack
- Memory에서 과거 frame을 검색한다: WorldMem, VMem, Context as Memory
- 명시적인 3D를 rendering해서 condition으로 준다: Gen3C, ViewCrafter, Holo4D, Puffin-World

그래도 world는 여전히 모델 안에 있어서 직접 편집할 수 없다. MUNDO는 world를 실행 가능한 program으로 밖에 두고 video model에는 rendering만 맡긴다.

### 2.2 Physics-Grounded Video Generation

- **학습이나 condition으로 물리를 넣는 video model** (PISA, PhysCtrl, Go-with-the-Flow 등): simulation data로 학습하거나 힘과 움직임을 condition으로 받지만 물리 parameter는 여전히 모델 안에 숨어 있다.
- **Simulator가 직접 그리는 방식** (PhysGen3D, PhysGaussian, PhysDreamer): parameter는 명시적이지만 그리려면 완전한 외관 모델이 필요하다.
- **Simulation 결과를 video generator로 그리는 방식** (PhysGen, WonderPlay, RealWonder, PerpetualWonder): 대부분 이미지 한 장이나 template로 장면을 만들어서 그 이미지에 보이는 영역만 다룬다.

여러 view로 장소 전체를 복원하므로 MUNDO는 world 하나로 돌아다니기와 상호작용을 모두 지원한다.

### 2.3 Feed-Forward Scene Reconstruction

한 번의 forward pass로 geometry(VGGT, π³, Depth Anything 3), 3D Gaussian(pixelSplat, MVSplat, AnySplat), object box(Boxer, CuTR, SpatialLM)를 뽑거나, diffusion prior로 안 보이는 view를 생성하는(CAT3D, ReconFusion, SEVA, FrameCrafter) 방법들이다. 한계는 세 가지다.

1. 출력에 geometry와 외관만 있고 물체 구분, 물리 속성, 규칙이 없어서 simulation이나 편집을 할 수 없다.
2. 한 번에 예측하다 보니 물체를 놓치거나, 중복하거나, 엉뚱한 곳에 둔다.
3. 이 출력으로 video model을 움직여도 실제 움직임과 상호작용은 결국 video model이나 원본 video에서 나온다.

### 2.4 Coding Agents for Scene Reconstruction

Coding agent는 program을 쓰고 실행한 뒤 결과를 이미지와 비교하며 고쳐 나간다. Code는 명시적이고 편집할 수 있으며 실행하고 rendering해서 검증할 수도 있다.

- **Code world model** (Code World Model, Programmable World Model, Code Video Model): agent가 실제로 찍은 장소를 복원하는 대신 video model이 그릴 world를 code로 새로 지어낸다.
- **Agentic reconstruction** (AgentSTAR, LiteReality-Agent): render-and-compare로 형상을 다듬거나 scan을 simulation용 방으로 바꾼다.
- **Real-to-sim** (URDFormer, Real2Code, RialTo): 정교한 asset을 만드는 게 목표다.

Agent는 render를 여러 view와 비교하면서 view에 걸친 오류를 고칠 수 있다. Feed-forward pass 한 번으로는 안 되는 일이다. MUNDO는 coding agent로 detector 후보를 여러 view에 걸쳐 고치고 simulation에 필요한 배치, 충돌 형상, 물리 parameter만 남긴다.

## 3. World Model 정의와 Proxy 표현

### 3.1 World model의 네 요소 (Eq. 1–3)

논문은 world model을 state, action, transition, observation 네 가지로 정의한다.

| 요소 | MUNDO에서의 구현 |
|---|---|
| State $S_t$ | Proxy world. 물체마다 category, 위치·크기, 물리 속성이 있고, 바닥과 벽 같은 주변 surface가 함께 들어 있다 |
| Action $a_t$ | World에 가하는 변화. 힘, 초기 속도, 정해진 움직임(scripted motion), 중력 같은 전역 parameter 변경. 직접 주거나 text instruction에서 만든다 |
| Transition $f$ | Physics engine이 계산한다 |
| Observation $x_{1:T}$ | Target camera 경로 $c_{1:T}$를 따라 본 video |

$K$장의 context view $\mathcal{I} = \{I_k\}_{k=1}^{K}$가 주어지면, agentic reconstruction $\mathcal{R}$이 초기 state와 각 context view의 camera를 복원한다.

$$
S_0,\; \{\bar{c}_k\}_{k=1}^{K} = \mathcal{R}(\mathcal{I}) \tag{1}
$$

State는 action에 따라 바뀌고 이 transition은 physics engine이 계산한다.

$$
S_{t+1} = f(S_t,\, a_t) \tag{2}
$$

마지막으로 video diffusion model이 state들을 video로 rendering한다. 학습 대상은 다음 조건부 분포다.

$$
p_\theta\big(x_{1:T} \mid \pi(S_{1:T},\, c_{1:T}),\; \mathcal{I},\; y\big) \tag{3}
$$

$\pi$는 state를 target 경로를 따라 proxy frame으로 rasterize하는 함수이고 $y$는 text prompt다. 세 식 가운데 (3)의 renderer만 학습된다. (1)은 학습하지 않는 agent와 기존 모델들이, (2)는 physics engine이 맡는다.

### 3.2 Proxy representation

World state에서 세밀한 외관은 빼도 된다. [V-JEPA](v-jepa.md) 같은 JEPA 계열 world model도 pixel 디테일을 버리고 추상적인 표현 공간에서 예측한다. MUNDO는 이 추상화를 명시적으로 한다. Proxy는 생김새 없이 물체가 어디 있고 공간을 얼마나 차지하는지만 기록한다.

<figure markdown="span">
  ![Proxy frame과 rendering 결과, 3D box parameter](../assets/mundo/04_proxy.png){ width="860" }
  <figcaption>Proxy frame, rendering 결과, box parameter (발표 자료)</figcaption>
</figure>

물체 $i$는 semantic category 하나와 3D bounding box $b_i = (p_i, s_i, \psi_i)$로 표현한다. $p_i \in \mathbb{R}^3$는 중심, $s_i \in \mathbb{R}^3_+$는 크기, $\psi_i$는 yaw다. 바닥과 벽 같은 주변 구조는 평면 surface로 표현한다. Renderer가 context view를 보고 표면 디테일과 외관을 채운다.

## 4. Agentic Proxy World Reconstruction

### 4.1 왜 agent에게 맡기는가

사진 몇 장으로 proxy를 만드는 일은 대부분 "장면에 무엇이 있는가"를 정하는 문제다. 어떤 물체가 있는지, 여러 view에서 잡힌 것 중 어느 것이 같은 물체인지, 방이 어디서 끝나는지는 사진 한 장이 아니라 장면 전체를 봐야 답할 수 있다. 최근 VLM이 이런 공간 추론을 빠르게 잘하게 되었으므로 논문은 VLM agent가 세 단계로 proxy world를 만들게 한다.

1. Proposals — box 후보를 모은다.
2. Composition — 후보를 장면 하나로 조합한다.
3. Render-and-compare refinement — 그려 보고 사진과 비교하며 다듬는다.

Agent는 아래에 나오는 tool을 통해서만 장면에 접근한다.

### 4.2 (i) Proposals

- **Camera와 depth:** 촬영 데이터에 있으면 그 값을 쓴다. 없으면 3D foundation model π³로 context view의 camera와 dense depth를 추정한다.
- **Category와 바닥:** Agent가 view에 보이는 물체 category를 나열하고 바닥 pixel을 6개 이상 찍는다. 이 점들과 depth로 장면의 위아래 방향을 맞춘다.
- **3D box 후보:** 기성 3D detector인 Boxer가 이 category들을 prompt로 받아 box를 제안한다.

후보 box는 형상 자체는 정확한 편이지만 한 번에 예측하다 보니 문제가 남는다. 물체를 놓치고 view마다 같은 물체를 중복하며 없는 box를 끼워 넣는다. 벽 같은 주변 구조도 대개 불완전하다. Detector는 view 사이나 장면 전체의 일관성을 따지지 않는다.

### 4.3 (ii) Composition

**Detector가 놓친 물체 보완.** 같은 category로 SAM 3를 돌려 mask를 얻는다. Mask를 depth로 3D 점으로 올리고 view끼리 대응시킨 다음 upright box로 감싼다. 이 box가 기존 Boxer box와 겹치지 않으면 새 후보로 추가한다.

<figure markdown="span">
  ![SAM 3 mask를 3D로 올려 box 후보를 만드는 과정](../assets/mundo/05_sam3_lift.png){ width="860" }
  <figcaption>SAM 3로 놓친 물체를 보완하는 과정 (발표 자료)</figcaption>
</figure>

**Agent의 장면 조합.** Agent는 context view와 모든 후보를 위에서 내려다본 BEV 이미지를 받아 tool 없이 한 번의 호출로 scene program을 쓴다.

- 후보마다 그대로 둘지(keep), 같은 물체의 조각끼리 합칠지(merge), 가짜라서 뺄지(omit)를 정한다. 뺄 때는 이유를 남긴다.
- 빠진 물체를 새로 넣을 때는 box와 함께 그 물체가 보이는 view를 근거로 대야 한다.
- 실내는 바닥, 벽, 천장, 실외는 ground와 open sky로 layout을 쓰고 기둥·계단·건물 같은 구조물도 넣는다. 바닥은 depth에 평면을 맞추고 벽은 view에서 보이는 방 경계를 따라 세운다.

<figure markdown="span">
  ![Context view와 BEV를 받아 후보를 유지·병합·생략·추가하는 composition 단계](../assets/mundo/06_composition.png){ width="860" }
  <figcaption>Composition 단계 (발표 자료)</figcaption>
</figure>

Agent는 장면에 무엇이 있어야 하는지를 정하고 각 물체가 놓일 위치는 복원한 depth로 잡는다. 사용자는 text prompt로 이 판단에 개입할 수 있다(예: "벽에 걸린 그림도 넣어라").

### 4.4 (iii) Render-and-Compare Refinement

**Editing loop.** 반복마다 현재 proxy를 context camera 시점에서 그려 view 위에 겹친다(overlay, 물체마다 다른 색). Agent는 이 overlay와, SAM 3 mask와 맞지 않는 box 목록을 보고 어긋난 곳을 찾는다.

- **읽기 전용 tool:** 원하는 view의 overlay 그리기, 물체 하나 확대하기, 주어진 pixel의 depth와 3D 점 조회하기
- **편집 tool:** scene program 수정, mask의 3D 점에 box 다시 맞추기, 찍은 pixel에 벽·바닥·천장 맞추기, box 하나에 대해 Eq. (4) 풀기

편집할 때마다 전후 overlay가 함께 돌아와서 agent가 효과를 바로 확인할 수 있다. 물체가 빠지거나 중복되거나 가짜인 문제는 agent가 직접 고친다. 위치나 크기가 살짝 어긋난 정도라면 fitting tool을 불러 solver에 맡긴다.

<figure markdown="span">
  ![Overlay를 보고 scene 편집과 fitting tool을 고르는 editing loop](../assets/mundo/07_editing_loop.png){ width="860" }
  <figcaption>Editing loop (발표 자료)</figcaption>
</figure>

**Numerical fitting (Eq. 4).** Agent는 box edge가 보이는 view 집합 $V_{\text{fit}}$에서 edge마다 점 두 개를 찍어 $\hat{e}$로 표시하고 위치·크기·yaw 중 무엇을 고칠지 $\phi_i \subseteq \{p_i, s_i, \psi_i\}$를 고른다. 그러면 least-squares solver가 다음을 푼다.

$$
\phi_i^{\star} = \arg\min_{\phi_i} \sum_{v \in V_{\text{fit}}} \sum_{e} \rho\Big(d\big(\hat{e}_v,\; \Pi_{\bar{c}_v}(e;\, b_i)\big)\Big) \tag{4}
$$

$\Pi_{\bar{c}_v}(e; b_i)$는 box $b_i$의 edge $e$를 view $v$에 투영한 것이고 $d$는 찍은 점과 투영된 edge 사이의 image 거리, $\rho$는 robust loss인 soft-$\ell_1$이다. 업데이트 폭은 위치·크기·yaw의 작은 변화로 제한된다. $V_{\text{fit}}$ 밖의 나머지 view에서 그 edge의 오차가 0.5 pixel 넘게 늘어나는 결과는 버린다.

<figure markdown="span">
  ![Fit 전에는 표시한 점과 box edge 사이에 거리가 있고, fit 후에는 box가 점을 지나간다](../assets/mundo/08_numerical_fit.png){ width="620" }
  <figcaption>Numerical fitting 전후 (발표 자료)</figcaption>
</figure>

**Review와 종료 조건.** 편집이 끝나면 별도의 reviewer agent가 검토한다. Reviewer는 편집 agent와 context를 공유하지 않는 새 호출이다. Overlay, BEV, scene program을 받으며 읽기 전용 tool로 다른 view를 더 그려 볼 수 있다. 검토 끝에 승인하거나 문제 목록을 돌려준다. 문제는 해당 물체와 그 물체가 보이는 view에 묶여 다음 편집 session으로 넘어간다.

<figure markdown="span">
  ![편집 session과 reviewer 사이의 반복](../assets/mundo/09_review_loop.png){ width="820" }
  <figcaption>Review loop (발표 자료)</figcaption>
</figure>

기본 설정에서 편집 session 하나는 tool call 30회, 300초로 제한된다. Loop는 reviewer가 승인하거나, 한 session이 장면을 바꾸지 않거나, tool call이 총 64회가 되면 끝난다.

??? note "Agent prompts (abridged, Appendix A.1)"
    ```text
    Planning
    Inspect all RGB input views and plan the vocabulary for open-vocabulary
    instance detection. [...]
    - Return concise distinct physical object categories. Include visible main
      furniture, doors, windows, and user-requested objects. Avoid tiny clutter
      unless requested.
    - Select at least six pixels on the real walking floor, distributed across
      views and across the floor area. Under the open sky, they lie on the open
      ground people walk or drive on. [...]

    Composition
    Understand the whole scene and construct the initial complete program. [...]
    - Proposals are boxes fitted to 3D points of detected instances. They are
      hypotheses: one physical object may arrive as several fragments (merge all
      their IDs into the single object), and a proposal can be spurious (omit it
      with a reason). Start every kept object from its proposal box and change
      only what the RGB contradicts.
    - Things that are small and crowded together (books on a shelf, objects on a
      table, rows of seats) become one box for the group, or are left out when
      the group does not matter at the scale of the place. [...]

    Review
    Review the current scene independently, without editing it. The attached
    images show the exported geometry as instance-colored RGB overlays. [...]
    - Judge semantic completeness, object scope and placement, free space, glass,
      doors, walls, and RGB alignment. Numbers are diagnostics, not ground truth.
    - Do not equate correct counts, separate instances, or approximate placement
      with alignment. Do not accept a scene just because compilation or
      numerical checks passed. [...]
    ```

## 5. Code-Driven Physical Simulation

### 5.1 Scene program

MUNDO는 proxy world를 실행 가능한 scene program으로 저장한다. Python 함수를 한 번 호출할 때마다 JSON program에 항목이 하나씩 추가된다. 아래는 Figure 2의 예시다.

```python
office = mundo.World("office")
apple = office.add("apple", mass=0.20)
...
t.at(3.45).run(apple.throw(at=monitor.top, speed=13.5))
```

Agent는 "사과를 모니터 화면 위쪽 가운데로 세게 던진다"는 instruction을 3.45초에 실행되는 `throw` action으로 적었다. 저장된 JSON은 복원 결과와 상호작용 부분으로 나뉜다.

```json
{"layout": [{"id": "kitchen", "floor_height": 0,
   "ceiling_height": 2.37, "outer": [[-1.97, -0.17],
   [2.12, 0.93], [1.55, 3.09], [-2.55, 1.99]], ...}],
 "objects": [{"id": "cabinet_tall",
   "category": "kitchen cabinet", "source_ids":
   ["boxer_0046", "sam3_0078", "sam3_0079"],
   "box": {"translation": [-1.76, 0.25, 1.13],
     "rotation": [0.991, 0, 0, 0.131],
     "scale": [0.60, 0.64, 2.26]},
   "reason": "The apparent television proposal is glossy tall cabinetry."}, ...],
 "omissions": [{"source_ids": ["boxer_0016", "boxer_0103"],
   "reason": "Displaced duplicate hypotheses for plant_sink"}]}

{"moving": [{"id": "chair_1", "mass": 5.0,
   "friction": 0.3, "restitution": 0.25,
   "v0": [0.18, -0.68, 0.0]}],
 "gravity_events": [{"t": 0.3, "g": [0, 0, 1.2]},
   {"t": 2.0, "g": [0, 0, -9.81]}]}
```

- **복원 결과:** 방의 layout, 물체마다 category와 미터 단위 oriented box, 어떤 후보들을 합쳤는지(`source_ids`)와 그 이유, 그리고 뺀 후보와 그 이유(`omissions`)가 들어간다.
- **상호작용:** 움직이는 물체의 질량, 마찰, 반발계수와 시간이 정해진 action(초기 속도, 가한 힘, 중력 같은 전역 설정 변경)이 들어간다.

Text instruction이 오면 agent가 action과 그에 필요한 물리 parameter를 쓴다. 사용자가 program을 직접 고쳐 물체를 추가하거나 속성이나 camera 방향을 바꿀 수도 있다.

### 5.2 MuJoCo 실행과 contact geometry

실행할 때는 agent가 scene program을 MuJoCo model로 바꾸는 script를 쓴다. Layout과 움직이지 않는 물체는 고정된 collider가 되고 움직이는 물체는 program에 저장된 속성대로 rigid body가 된다. 이 model을 step해서 나온 state $S_{1:T}$를 proxy video로 그린다. Physics engine이 Eq. (2)의 $f$를 계산하므로 움직임과 접촉은 물리적으로 근거가 있다.

<figure markdown="span">
  ![Scene program을 MuJoCo model로 compile해 state와 proxy video를 만드는 흐름](../assets/mundo/10_mujoco.png){ width="860" }
  <figcaption>Scene program에서 proxy video까지 (발표 자료)</figcaption>
</figure>

형상을 얼마나 정밀하게 할지는 task에 따라 다르다.

- **탐색(spatial exploration):** camera만 움직이고 state는 정적이므로 box proxy로 충분하다.
- **물리 상호작용:** 서로 접촉하는 물체만 box에서 더 세밀한 형상으로 바꾼다. Agent가 context view의 실루엣에 맞춘 primitive를 조립하거나(예: 의자) 3D generator로 만들거나 기존 simulation용 asset(예: robot manipulator)을 불러온다.

## 6. Proxy-Conditioned Video Rendering

### 6.1 Proxy video

State는 proxy video의 형태로 video model에 전달된다. 매 frame마다 $\pi$가 그 순간의 state $S_t$를 target camera $c_t$ 시점에서 proxy frame으로 rasterize한다. 모든 물체는 semantic category별로 정해진 단색으로, 조명 없이 칠한다.

| Category | Color | Category | Color |
|---|---|---|---|
| unknown | <span style="display:inline-block;width:1em;height:1em;background:#30343B;border:1px solid #999;vertical-align:middle"></span> `30343B` | door | <span style="display:inline-block;width:1em;height:1em;background:#AD7756;border:1px solid #999;vertical-align:middle"></span> `AD7756` |
| object | <span style="display:inline-block;width:1em;height:1em;background:#EEEEEE;border:1px solid #999;vertical-align:middle"></span> `EEEEEE` | sky | <span style="display:inline-block;width:1em;height:1em;background:#6495ED;border:1px solid #999;vertical-align:middle"></span> `6495ED` |
| human | <span style="display:inline-block;width:1em;height:1em;background:#F39442;border:1px solid #999;vertical-align:middle"></span> `F39442` | water | <span style="display:inline-block;width:1em;height:1em;background:#237DBE;border:1px solid #999;vertical-align:middle"></span> `237DBE` |
| animal | <span style="display:inline-block;width:1em;height:1em;background:#CD964B;border:1px solid #999;vertical-align:middle"></span> `CD964B` | terrain | <span style="display:inline-block;width:1em;height:1em;background:#A58B68;border:1px solid #999;vertical-align:middle"></span> `A58B68` |
| vehicle | <span style="display:inline-block;width:1em;height:1em;background:#C66B63;border:1px solid #999;vertical-align:middle"></span> `C66B63` | vegetation | <span style="display:inline-block;width:1em;height:1em;background:#509650;border:1px solid #999;vertical-align:middle"></span> `509650` |
| ground | <span style="display:inline-block;width:1em;height:1em;background:#707070;border:1px solid #999;vertical-align:middle"></span> `707070` | building | <span style="display:inline-block;width:1em;height:1em;background:#8798AD;border:1px solid #999;vertical-align:middle"></span> `8798AD` |
| wall | <span style="display:inline-block;width:1em;height:1em;background:#A9B6C6;border:1px solid #999;vertical-align:middle"></span> `A9B6C6` | infrastructure | <span style="display:inline-block;width:1em;height:1em;background:#EB871E;border:1px solid #999;vertical-align:middle"></span> `EB871E` |
| ceiling | <span style="display:inline-block;width:1em;height:1em;background:#BBA2DC;border:1px solid #999;vertical-align:middle"></span> `BBA2DC` | window | <span style="display:inline-block;width:1em;height:1em;background:#56C8D8;border:1px solid #999;vertical-align:middle"></span> `56C8D8` |

*Table 6. Proxy video의 category palette. Ground는 실내 바닥과 실외 도로를 모두 포함한다. (source: MUNDO, Table 6)*

색은 category를 나타낼 뿐 개별 물체(instance)를 구분하지 않아서 책상, 의자, 모니터는 대부분 같은 `object` 색으로 그려진다. 논문은 이렇게 하면 "무엇이 어디 있는지"만 정하는 범용 proxy 표현이 된다고 설명한다. 생김새는 context view에서 얻고 매 frame의 배치, 움직임, camera 경로는 proxy video가 정한다.

### 6.2 Renderer architecture

Renderer는 사전학습된 video diffusion transformer를 fine-tune한 모델로, 바탕은 MiniMax H3 Ref2VA다. 입력은 세 경로로 들어간다.

1. **Pixel 수준 token:** Video VAE가 proxy video와 context view를 encoding하고 이 token을 noisy target token 뒤에 이어 붙인다. 그래서 모든 transformer block이 셋을 함께 attention한다.
2. **Semantic guidance:** Context view와 일부 proxy frame을 text prompt $y$와 함께 multimodal text encoder에 넣어 pixel 수준 token에 의미 정보를 더한다.
3. **새로 넣은 물체:** Robot처럼 원래 장면에 없던 물체는 context view에 나올 수 없으므로, 그 물체의 reference image를 context view와 같은 방식으로 넣는다.

<figure markdown="span">
  ![Proxy video와 context view를 video VAE token으로 만들어 noisy target과 joint attention하는 renderer 구조](../assets/mundo/11_renderer.png){ width="860" }
  <figcaption>Renderer 구조 (발표 자료)</figcaption>
</figure>

### 6.3 학습과 inference 설정

| 항목 | 설정 |
|---|---|
| Base model | MiniMax H3 Ref2VA (freeze) |
| 학습 parameter | 모든 transformer block의 attention과 MLP에 rank 128 LoRA |
| 학습 목표 | Flow matching. 학습 데이터에 audio가 없어 video만 학습 |
| Clip | 124 frame, 640×480, context view 최대 12장 |
| Optimizer | AdamW, learning rate 5×10⁻⁵, 3K iteration |
| 학습 자원 | A100 56장, 4-way tensor parallelism, 4-step gradient accumulation (effective batch 56) |
| Inference | 32 denoising step, classifier-free guidance 없음 |
| Text prompt | Qwen3-VL-8B가 context view와 proxy video에 보이는 물체를 보고 장면 설명을 씀 |
| 속도 | A100 8장(tensor parallel)으로 124 frame video 하나에 약 2분 |

### 6.4 Training data

Renderer를 학습하려면 영상, frame 단위로 맞춘 proxy video, 같은 장면의 context view가 한 세트로 필요하다. Renderer는 proxy를 frame 단위로만 보므로 완전한 3D proxy world가 없어도 frame마다 proxy를 그릴 수만 있으면 된다. 3D box annotation이든 물체 pose 추적 결과든 simulator state든 상관없다. 덕분에 장면 종류, camera 움직임, 상호작용이 서로 다른 source를 섞을 수 있다.

| 종류 | Source | Proxy와 context view를 만드는 방법 |
|---|---|---|
| 실내 | ARKitScenes, ADT | Box annotation으로 proxy를 그림. ARKitScenes는 scene mesh에서 방 layout을, ADT는 depth에서 surface를 복원 |
| 주행 | Argoverse | Height map에서 ground 복원. Context view는 다른 camera의 frame |
| 손-물체 상호작용 | HOT3D, DexYCB | 추적한 물체 pose로 proxy를 그림. DexYCB는 다른 camera의 frame을 context view로 씀 |
| 물체 중심 촬영 | Objectron | 물체 box annotation |
| 게임 | GTA V gameplay | Code World Model의 기존 proxy video를 MUNDO palette로 변환 |
| 합성 | ProcTHOR | Simulator state에서 proxy를 그림. Camera 경로, 물체 상호작용(열기, 던지기, 자르기), camera orbit, bullet time, reference image로 넣은 새 물체, 세밀한 형상의 proxy를 직접 설계 |

모두 합쳐 8개 source에서 약 4만 pair다. 이 데이터는 renderer 학습에만 쓰고 agentic reconstruction에는 쓰지 않는다. 물체를 여러 개 넣은 clip으로는 각 물체를 자기 reference image와 맞추는 법을 학습한다.

학습과 inference의 proxy는 정확히 같은 방식으로 그린다. Renderer 입장에서는 agent가 만든 world도 학습 때 본 annotation 데이터와 같은 모습으로 보인다.

### 6.5 Long video inference

Renderer는 한 번에 124 frame까지 만든다. 3D proxy world가 고정되어 있으니 proxy video와 camera 경로는 전체 길이로 한 번만 그려 두고 renderer는 124 frame chunk로 나눠 처리한다(Code World Model의 방식을 따름).

<figure markdown="span">
  ![124 frame chunk를 34 frame씩 겹쳐 이어 붙이는 long video inference](../assets/mundo/12_long_video_chunks.png){ width="620" }
  <figcaption>Figure 7</figcaption>
</figure>

Chunk는 34 frame씩 겹치므로 새 chunk마다 90 frame씩 앞으로 간다. 앞 chunk가 생성한 마지막 34 frame이 다음 chunk의 시작 context가 된다. Context view는 chunk마다 따로 고른다. 그 구간이 지나가는 장면을 가장 잘 담은 view를 넣으므로 renderer는 항상 필요한 외관을 볼 수 있다.

## 7. Experiments

### 7.1 Proxy Reconstruction

**Setup.** CA-1M 장면 10개와 ADT sequence 6개에서 복원한 3D box의 정확도를 잰다. Boxer의 평가 방식을 따라 장면 단위로, category와 상관없이(class-agnostic) 예측 box와 정답 box를 3D IoU로 1:1 대응시킨 뒤 IoU 0.25와 0.5에서 F1을 계산한다. 벽 같은 구조물은 평가에서 뺀다. 모든 방법이 같은 frame과 dataset의 정답 camera pose, depth를 쓴다. Agent가 stochastic하므로 MUNDO는 세 번 돌린 평균과 표준편차를 보고한다.

| Method | CA-1M F1@25 | CA-1M F1@50 | ADT F1@25 | ADT F1@50 |
|---|:--:|:--:|:--:|:--:|
| SpatialLM | 7.1 | 2.9 | 10.9 | 7.9 |
| CuTR | 32.3 | 19.1 | 27.3 | 12.6 |
| Boxer | 41.0 | 21.2 | 35.5 | 19.7 |
| **MUNDO** | **51.3 ± 0.6** | **27.1 ± 0.7** | **39.3 ± 0.6** | **20.9 ± 0.8** |

*Table 1. 3D proxy world reconstruction, scene-level class-agnostic F1 (%). (source: MUNDO, Table 1)*

**Results.** MUNDO는 두 dataset, 두 IoU 기준 모두에서 가장 높다. CA-1M에서 Boxer보다 F1@25가 10.3, F1@50이 5.9 높아 상대적으로 각각 25%, 28% 개선이다. 논문은 이 차이의 주된 원인을 agent의 시각적 추론, 즉 중복 후보를 합치고 가짜 후보를 지운 데서 찾는다(7.4절).

<figure markdown="span">
  ![CA-1M 세 장면에서 SpatialLM, CuTR, Boxer, MUNDO의 box 비교](../assets/mundo/13_recon_qual.jpg){ width="860" }
  <figcaption>Figure 8. 초록은 정답과 IoU 0.25로 맞은 box, 노랑은 중복이거나 가짜인 box, 흰색은 정답 box</figcaption>
</figure>

SpatialLM과 CuTR는 물체를 대부분 놓치고 Boxer는 대부분 찾지만 노란 box가 많다. MUNDO는 물체마다 box가 하나씩 남아 정답과 가장 비슷하다.

### 7.2 Camera-Controlled Video Generation

**Setup.** Spatial exploration을 camera-controlled video 생성으로 평가한다. Pose가 있는 context view 몇 장을 주고 정해진 target camera 경로를 따라 실제 촬영 영상과 같은 장면을 만들 수 있는지 본다.

- **데이터:** ScanNet++와 Tanks and Temples(T&T)에서 10 sequence씩 20장면, 실내와 실외를 모두 포함한다. Context view는 ScanNet++ 9장, T&T 8장이다.
- **입력:** MUNDO는 정답 depth 대신 π³로 추정한 depth로 proxy world를 복원한다.
- **지표:** 정답 frame과의 일치도는 PSNR, SSIM, LPIPS, 화질은 FID로 잰다. 모든 frame을 512×384로 줄이고 경로상 같은 상대 시각의 frame끼리 비교한다. 시작 view로 주는 첫 frame은 뺀다.
- **Baseline:** 각자 원래 입력 방식대로 넣는다. SEVA, Gen3C, FrameCrafter는 pose가 있는 context view와 target camera를, AnySplat은 context view로 복원한 3DGS를 target camera에서 rendering한다. TrajectoryCrafter와 Holo4D는 source video를 받는데 Holo4D에는 context view보다 촘촘한 실제 촬영 clip을 준다. Camera 입력이 없는 FramePack과 MiniMax H3는 context view를 visual reference로, camera 움직임을 text로 받는다. Code Video Model은 MUNDO와 같은 proxy video와 context view를 학습 없이 frozen MiniMax H3에 넣는다.

=== "ScanNet++"

    | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
    |---|:--:|:--:|:--:|:--:|
    | FramePack | 9.11 | 0.426 | 0.669 | 141.9 |
    | MiniMax H3 | 9.64 | 0.445 | 0.655 | 113.5 |
    | Code Video Model | 9.74 | 0.425 | 0.656 | 108.4 |
    | AnySplat | 11.59 | 0.480 | 0.586 | 190.4 |
    | TrajectoryCrafter | 10.63 | 0.486 | 0.649 | 159.9 |
    | Holo4D | 12.04 | 0.543 | 0.551 | 136.2 |
    | SEVA | 15.15 | 0.606 | 0.418 | 72.8 |
    | Gen3C | 14.74 | 0.603 | 0.486 | 124.4 |
    | FrameCrafter | 14.35 | 0.587 | 0.459 | 82.4 |
    | **MUNDO** | **15.91** | **0.622** | **0.404** | **63.3** |

=== "Tanks and Temples"

    | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
    |---|:--:|:--:|:--:|:--:|
    | FramePack | 10.65 | 0.234 | 0.645 | 131.5 |
    | MiniMax H3 | 11.58 | 0.265 | 0.632 | 96.5 |
    | Code Video Model | 11.68 | 0.267 | 0.625 | 89.1 |
    | AnySplat | 11.17 | 0.266 | 0.595 | 154.5 |
    | TrajectoryCrafter | 12.33 | 0.323 | 0.625 | 139.0 |
    | Holo4D | 13.74 | 0.346 | 0.541 | 92.0 |
    | SEVA | 13.94 | 0.356 | 0.455 | 58.3 |
    | Gen3C | 14.51 | 0.383 | 0.481 | 89.4 |
    | FrameCrafter | 14.91 | 0.375 | **0.450** | 57.8 |
    | **MUNDO** | **15.41** | **0.384** | 0.451 | **54.0** |

*Table 2. Camera-controlled video generation. (source: MUNDO, Table 2)*

**Results.** MUNDO는 두 dataset의 거의 모든 지표에서 가장 좋고 T&T의 LPIPS만 FrameCrafter가 0.001 앞선다. Code Video Model은 같은 proxy video를 받는데도 PSNR이 9.74, 11.68에 그친다. 저자들은 학습 없이 쓰면 target camera 경로를 따라가지 못하고 context view와도 어긋난다고 지적한다.

<figure markdown="span">
  ![Camera-controlled video 생성 정성 비교](../assets/mundo/14_camera_control_qual.jpg){ width="880" }
  <figcaption>Figure 3. 각 줄은 context view 세 장과 target view. 빨간 박스는 baseline이 틀린 부분</figcaption>
</figure>

지표가 좋은 편인 FrameCrafter와 SEVA도 전체 구조는 맞지만 물체 모양을 바꾸거나 엉뚱한 곳에 둔다(예: 강당 좌석). MUNDO가 target 시점을 따르면서 장면 내용을 유지하는 것은, 논문 설명으로는 proxy frame이 매 target frame의 시점과 배치를 정해 주기 때문이다.

Appendix의 Table 7은 모든 방법에 context view를 1장, 3장, 전부 주고 비교한다. 여기서는 MUNDO도 view를 줄인 만큼만 써서 복원하고 rendering한다. MUNDO는 모든 설정에서 가장 좋거나 비슷하고 view가 늘수록 꾸준히 좋아진다. 다만 ScanNet++ 1장(Gen3C 11.85 vs MUNDO 11.69)과 T&T 3장(Gen3C 14.03 vs MUNDO 13.89)의 PSNR처럼 Gen3C가 조금 앞서는 칸도 있다.

### 7.3 Physical Interaction

**Setup.** PhysGen3D의 평가 방식을 따라 실제 장면과 생성 장면에서 상호작용 scenario 20개를 만들었다. 종류는 떨어뜨리기, 미끄러지기, 충돌, 던지기, 중력 변경 다섯 가지다. 각 scenario는 움직일 물체와 초기 속도, 마찰·반발계수·중력을 모두 지정한다. 이렇게 지정하면 중력 변경처럼 촬영할 수 없는 조건에서도 움직임이 하나로 정해지므로, physics engine이 계산한 rigid-body dynamics 결과를 정답으로 쓴다.

평가에서는 생성 영상을 simulation 정답과 맞춰 보고 VLM judge에게도 채점을 맡긴다.

- **지정한 움직임을 따르는가:** 생성 영상에서 움직이는 물체는 SAM 2로 추적한다. 이때 첫 frame의 simulation box를 prompt로 준다. 1/8초마다 simulation mask와 bounding box IoU를 잰다(trajectory IoU). 첫 frame 대비 중심 이동량의 pixel 차이는 trajectory error다. 모든 영상은 512×384로 맞춘다.
- **물리적으로 그럴듯한가:** Simulation을 보지 않는 VLM judge(Qwen3-VL-32B)가 physical realism, photorealism, semantic consistency를 0–1로 채점한다. Judge는 입력 이미지, instruction, 모든 방법에서 같은 시각에 뽑은 frame 10장을 받는다.

??? note "VLM judge prompt (Appendix C.3)"
    ```text
    You are evaluating a generated video. The first image is the original input
    image. The next 10 images are frames evenly sampled, in temporal order, from
    the first <window> seconds of the generated video. The video should follow
    this instruction: "<instruction>"

    Evaluate the video on three criteria, each scored from 0 to 1 (1 is best):
    - Physical realism: how realistically the video follows physical rules and
      whether it represents real physical properties such as gravity, inertia,
      collision response, elasticity and friction. Penalize videos in which the
      described motion does not happen or the scene stays completely still.
    - Photorealism: the overall visual quality of the video, including visual
      artifacts, discontinuities, objects that deform, duplicate or disappear,
      and how accurately it replicates light, shadow, texture and materials.
    - Semantic consistency: how well the content of the video matches the
      intended meaning of the instruction, while staying the same scene with the
      same objects as the input image.

    First write the concrete evidence you see in the frames for each criterion
    (what moves, how it moves, any violation or artifact). Then give the scores.
    Answer only with JSON:
    {"evidence": {"physical_realism": "...", "photorealism": "...",
    "semantic_consistency": "..."}, "physical_realism": <0-1>,
    "photorealism": <0-1>, "semantic_consistency": <0-1>}
    ```

Baseline으로는 text로만 지시받는 video model(MiniMax H3, Wan2.2 I2V-A14B)과 PhysGen3D를 쓴다. PhysGen3D는 같은 물체와 조건으로 자체 simulation을 돌린다. MUNDO의 simulation 결과를 받아 그리는 controllable model도 비교한다. 이 model들은 depth video(Wan2.2-Fun A14B), 움직이는 물체의 optical flow(Go-with-the-Flow), proxy video 자체(Code Video Model)를 condition으로 받는다. 같은 simulation을 공유하므로, 이들과의 비교는 simulation을 얼마나 충실히 그리는지만 따로 떼어 본다.

| Method | Condition | Traj. IoU ↑ | Traj. Err. ↓ | Phys. ↑ | Photo. ↑ | Sem. ↑ |
|---|---|:--:|:--:|:--:|:--:|:--:|
| MiniMax H3 | text | 0.29 | 93.9 | 0.39 | **0.91** | 0.44 |
| Wan2.2 I2V-A14B | text | 0.21 | 107.0 | 0.49 | 0.83 | 0.56 |
| PhysGen3D | params. | 0.32 | 82.9 | 0.50 | 0.75 | 0.58 |
| Go-with-the-Flow | sim. flow | 0.51 | 34.8 | 0.66 | 0.77 | 0.75 |
| Wan2.2-Fun A14B | sim. depth | 0.78 | 19.3 | 0.66 | 0.84 | 0.75 |
| Code Video Model | sim. proxy | 0.57 | 31.0 | 0.70 | 0.90 | 0.77 |
| **MUNDO** | sim. proxy | **0.83** | **12.7** | **0.75** | **0.91** | **0.81** |

*Table 3. Physics-grounded video generation. Trajectory error는 pixel 단위. (source: MUNDO, Table 3)*

**Results.** MUNDO는 trajectory IoU 0.83, error 12.7 pixel로 simulation을 가장 충실히 따른다. Physical realism과 semantic consistency도 가장 높고 photorealism은 MiniMax H3와 같은 0.91이다. Text 기반 model은 영상은 보기 좋지만 trajectory IoU가 0.3도 안 된다. Controllable model들은 MUNDO의 simulation 덕분에 IoU 0.51–0.78까지 오르고 physical realism에서 가장 강한 baseline이 된다. 하지만 같은 proxy video를 받는 Code Video Model도 0.57에 그친다.

<figure markdown="span">
  ![책상에서 상자를 밀어 떨어뜨리기, 의자를 쓰레기통 쪽으로 굴리기 정성 비교](../assets/mundo/15_physics_qual.jpg){ width="880" }
  <figcaption>Figure 4. 각 상호작용의 첫 열이 simulation이고 시간은 아래로 흐른다. 주황 윤곽은 simulation의 물체 위치</figcaption>
</figure>

Text 기반 model에서는 밀린 상자가 이미 바닥에 있어야 할 때도 책상 위에 있고, 의자는 굴러가지 않고 넘어진다. PhysGen3D는 사진 한 장으로 물체의 3D 형상을 만들어야 해서 안 보이는 면을 지어내고 물체가 움직이면 모양이 일그러진다. 주황 윤곽을 따라가는 MUNDO와 달리 Code Video Model은 윤곽을 벗어난다.

### 7.4 Ablation Studies

**Agentic reconstruction.** CA-1M에서 Boxer에 agent의 각 단계를 차례로 더해 본다.

| Variant | F1@25 ↑ | F1@50 ↑ |
|---|:--:|:--:|
| Boxer | 41.0 | 21.2 |
| + Agent-identified categories | 43.6 ± 0.3 | 24.3 ± 0.7 |
| + Composition | 50.0 ± 0.5 | 26.9 ± 0.6 |
| + Refinement (Ours) | **51.3 ± 0.6** | 27.1 ± 0.7 |
| w/ GPT-5.6 Sol | 43.5 ± 0.6 | 21.6 ± 0.4 |
| w/ Claude Opus 5.5 | 50.5 ± 0.4 | **27.5 ± 0.7** |
| w/ π³ cameras and depth | 49.8 ± 0.1 | 23.9 ± 0.6 |

*Table 4. Proxy world reconstruction ablation on CA-1M. 위는 단계 추가, 아래는 agent model과 입력 geometry 교체. (source: MUNDO, Table 4)*

- Agent가 찾은 category로 detector를 돌리기만 해도 41.0에서 43.6이 된다.
- Agent가 후보를 조합하는 단계에서 가장 크게 오른다(43.6 → 50.0). 이 단계에서 agent는 물체를 찾고, SAM 3로 후보를 보완하고, 무엇을 남기고 합치고 지울지 시각적으로 추론한다.
- Render-and-compare refinement를 더하면 51.3이 된다.
- Proposal과 tool은 고정하고 agent model만 바꾸면, Claude Opus 5.5는 50.5로 기본 agent인 GPT-6 Astra와 비슷하다. 논문은 이 결과를 두고 MUNDO가 특정 agent model에 묶여 있지 않다고 해석한다. 이전 세대인 GPT-5.6 Sol은 43.5다. 저자들은 이 차이를 들어 agent가 발전하면 reconstruction도 더 좋아질 수 있다고 한다.
- 정답 camera와 depth 대신 RGB만으로 π³가 추정한 값을 써도 49.8로, 정답 depth를 쓰는 모든 baseline보다 높다.

**Proxy video.** 같은 초기값에서 renderer 두 개를 A100 16장, 3K iteration으로 따로 학습해 비교한다. 하나는 proxy video를 쓰고 다른 하나는 proxy video 대신 camera(각 context view와 target frame의 pose)를 embedding으로 바꿔 context view와 video latent에 넣는다. 나머지 설정은 모두 같다.

| Variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|:--:|:--:|:--:|:--:|
| w/o proxy video | 11.64 | 0.269 | 0.630 | 101.1 |
| w/ proxy video | **15.14** | **0.374** | **0.458** | **54.4** |
| 1 context view | 13.73 | 0.347 | 0.512 | 90.4 |
| 3 context views | 15.11 | 0.380 | 0.458 | 58.9 |
| 8 context views | **15.41** | **0.384** | **0.451** | **54.0** |

*Table 5. Proxy-conditioned rendering ablation on Tanks and Temples. 위는 proxy video 유무, 아래는 renderer에 주는 context view 수. (source: MUNDO, Table 5)*

Proxy video를 빼면 모든 지표가 크게 나빠지고 PSNR은 15.14에서 11.64로 떨어진다. Proxy video가 매 target frame의 geometric layout을 주니 renderer가 target 시점을 잡고 장면 내용을 제자리에 놓을 수 있다. Renderer에 주는 context view를 늘리면 장면에 대한 증거가 많아져서 정답에 꾸준히 가까워진다.

<figure markdown="span">
  ![Proxy video 유무와 context view 수에 따른 rendering 결과](../assets/mundo/16_render_ablation.jpg){ width="760" }
  <figcaption>Figure 5</figcaption>
</figure>

**Reconstruction 품질과 rendering 품질.** Table 4의 variant마다 복원한 world를 같은 renderer로 그려서 reconstruction F1과 rendering PSNR을 함께 놓았다. 평가에 쓴 CA-1M 장면은 renderer 학습 데이터에서 뺐다.

<figure markdown="span">
  ![Reconstruction F1@25와 rendering PSNR의 관계](../assets/mundo/17_recon_vs_render.png){ width="560" }
  <figcaption>Figure 6</figcaption>
</figure>

Reconstruction 단계를 더할 때도, agent model을 바꿀 때도 F1이 오르면 PSNR이 오른다. 예를 들어 agent를 GPT-5.6 Sol에서 GPT-6 Astra로 바꾸면 PSNR이 14.70 dB에서 16.65 dB가 된다. 더 정확한 proxy world가 rendering에 더 정확한 layout을 주기 때문이다. 저자들은 이 관계를 근거로 agent model이나 3D reconstruction이 발전하면 MUNDO도 함께 좋아질 것이라고 내다본다.

## 8. Applications

MUNDO의 모든 영상은 명시적이고 편집 가능한 3D proxy world에서 나온다. 이 proxy world를 활용한 응용을 논문은 여러 가지 보여 준다. 영상은 [project page](https://mundo-world-model.github.io/)에서 볼 수 있다.

### 8.1 물리 속성 제어

장면과 action에는 손대지 않고 scene program에서 물리 속성 하나만 바꾼다.

<figure markdown="span">
  ![중력과 바닥 마찰을 바꿨을 때의 결과](../assets/mundo/18_property_control.jpg){ width="860" }
  <figcaption>Figure 11</figcaption>
</figure>

- **중력:** 달 중력(0.16 g)에서는 책상에서 밀려난 상자가 1.00초에도 아직 공중에 있다. 지구 중력에서는 이미 바닥에 놓여 있을 시각이다.
- **마찰:** 바닥 마찰을 0.30에서 0.08로 낮추면 같은 힘으로 민 의자가 0.20 m가 아니라 1.14 m를 미끄러진다.

이미지 한 장으로 만든 world에서도 같은 제어가 되고 영상 도중에 전역 설정을 바꾸는 것도 가능하다. 모양이 같은 물체에 재질만 다르게 주거나 이미지에 없던 물체를 넣을 수도 있다.

<figure markdown="span">
  ![이미지 한 장으로 만든 world에서 중력 끄기, 볼링, 세 가지 재질의 공, 도미노](../assets/mundo/19_single_image_physics.jpg){ width="880" }
  <figcaption>Figure 12</figcaption>
</figure>

| 장면 | 설정 |
|---|---|
| Gravity switched off | 1.5초에 중력을 9.81에서 0 m/s²로 바꿔 화물칸 물건들이 떠오름 |
| Bowling | 이미지에 없던 6.5 kg 볼링공을 7.5 m/s로 굴려 1.53 kg 핀을 쓰러뜨림 |
| Three materials | 모양이 같은 공 세 개에 반발계수 0.90, 0.76, 0.10과 질량 0.35, 0.60, 6.5 kg을 줌. 빨간 고무공이 가장 높이 튀고 무거운 검은 공은 거의 튀지 않음 |
| Domino chain | 25 kg, 마찰 0.45인 커다란 slab들이 차례로 넘어짐 |

### 8.2 Spatial Exploration

입력은 실제 장소 사진 여러 장일 수도, 이미지 한 장이나 그림 한 점일 수도 있다. 다양한 camera 경로에서 context view와 멀리 떨어진 시점까지 일관된 배치와 원래 생김새로 생성한다.

<figure markdown="span">
  ![T&T Auditorium, 침실, 생성 이미지, 고흐의 밤의 카페로 만든 world의 탐색](../assets/mundo/20_spatial_exploration.jpg){ width="880" }
  <figcaption>Figure 13. 위에서부터 T&T Auditorium 사진 9장, 침실 사진 9장, 생성 이미지 한 장, 빈센트 반 고흐의 「밤의 카페」(1888)</figcaption>
</figure>

각 줄은 context view, 복원한 3D proxy world(파랑은 context camera, 빨강은 target 경로), 그리고 target camera 네 곳의 proxy frame(위)과 생성 frame(아래)이다.

### 8.3 Long Takes

6.5절의 long video inference로 장면 전체를 지나가는 천 frame 이상의 영상을 만든다.

<figure markdown="span">
  ![주행 영상으로 복원한 거리 1114 frame, 사진으로 복원한 집 574 frame](../assets/mundo/21_long_takes.jpg){ width="880" }
  <figcaption>Figure 14. 아래 막대의 진한 구간이 chunk끼리 겹치는 frame</figcaption>
</figure>

위는 주행 영상으로 복원한 거리를 1114 frame(124 + 90×11, chunk 12개)에 걸쳐 따라간다. 아래 574 frame(124 + 90×5, chunk 6개)은 사진으로 복원한 집의 정원에서 거실로 들어간다. Chunk가 바뀌어도 장면이 일관되게 이어진다.

### 8.4 Embodied Simulation

기존 asset library의 simulation-ready robot을 복원한 world에 넣으면 같은 장면, 같은 물리 조건, 같은 task로 여러 embodiment를 비교할 수 있다.

<figure markdown="span">
  ![사무실을 걷는 humanoid와 사족 robot, 캔을 쟁반에 올리는 robot 네 대](../assets/mundo/22_embodied_simulation.jpg){ width="860" }
  <figcaption>Figure 15</figcaption>
</figure>

- **이동:** 사진 9장으로 복원한 사무실에서 humanoid와 사족 robot이 proxy world에 지정한 경로를 걷는다. Humanoid는 pretrained walking policy(Unitree RL GYM)로 경로를 따라간다.
- **조작:** 이미지 한 장으로 만든 world에서 Franka Panda, Google Robot, Stretch 3, Galaxea R1 Pro 네 대가 같은 캔을 쟁반에 올린다. 팔 궤적은 inverse kinematics로 풀고 잡기는 contact simulation으로 처리한다.

실행마다 3인칭 영상, robot 머리나 손목 camera 영상, simulation state(robot base와 캔의 경로, 관절 궤적)가 함께 나온다. 논문은 이 영상과 state를 robot 학습 데이터나 실제 배포 전 행동 비교에 쓸 수 있다고 제안한다.

### 8.5 Bullet Time

Bullet time은 한 순간을 멈춘 채 camera만 장면 안을 움직이는 기법이다. 동기화된 camera 몇 대로 찍은 동적 장면이 있으면 MUNDO는 한 순간의 proxy world를 복원해 고정하고 camera를 자유롭게 움직인다.

<figure markdown="span">
  ![휴대폰 네 대로 찍은 robot 팔, 주행 차량 camera로 찍은 거리, 생성 이미지로 만든 world의 떨어지는 북](../assets/mundo/23_bullet_time.jpg){ width="880" }
  <figcaption>Figure 16</figcaption>
</figure>

예시는 휴대폰 네 대로 찍은 robot 팔 두 대, 주행 차량의 camera들로 찍은 거리, 그리고 떨어지는 북이다. 북이 떨어지는 장면은 생성 이미지 한 장으로 만든 world에서 simulation했다. 멈춘 물체는 입력과 먼 시점에서도 위치와 생김새가 유지된다.

### 8.6 Dense 3D Tracking

MUNDO는 모든 영상을 simulation한 world state에서 그린다. 그래서 tracker를 돌리지 않아도 simulation한 물체 위 모든 점의 3D 궤적이 영상과 함께 나온다.

<figure markdown="span">
  ![생성 영상과 함께 나오는 dense 3D tracking annotation](../assets/mundo/24_dense_3d_tracking.jpg){ width="860" }
  <figcaption>Figure 17</figcaption>
</figure>

논문은 장면과 상호작용을 마음대로 구성할 수 있으니 다양하고 long-tail한 dense annotation 데이터를 대량으로 만들어 4D reconstruction이나 3D tracking 모델 학습에 쓸 수 있다고 본다.

## 9. 결론

MUNDO는 장면의 context view를 탐색하고 물리적으로 상호작용할 수 있는 world로 바꾼다. World state는 명시적이다. Agent가 실행 가능한 scene program을 복원하고 physics engine이 이를 실행한다. Video model은 결과를 원래 장면의 모습으로 그린다. Proxy world reconstruction과 camera-controlled video 생성에서 기존 방법을 앞서고 생성 영상은 지정한 물리를 따른다.

저자들은 결과가 특정 장면의 world model을 꼭 end-to-end로 학습할 필요는 없음을 시사한다고 쓴다. 구성 요소들이 scene program과 proxy frame으로만 소통하므로 vision-language model, 3D foundation model, video foundation model이 발전하면 MUNDO도 그 성과를 물려받을 수 있다. 또 외관을 생성으로 처리하면서 물리를 simulation에 맡기면 사실감을 포기하지 않고도 제어 가능한 world model을 만들 수 있다고 주장한다.

## 10. 한계

논문이 직접 밝힌 한계는 네 가지다(Appendix G).

- **Rigid body와 가정한 parameter:** 지금은 물체를 rigid body로만 simulation한다. 천이나 유체 같은 변형체는 정밀하게 다루기 어렵다. 질량, 마찰, 반발계수는 context view에서 관측되지 않으므로 agent가 그럴듯한 값을 정한다(예: 사과 0.20 kg, 의자 5.0 kg에 마찰 0.3). 관측된 움직임에서 이 값을 추정하는 것은 향후 과제다.
- **세밀한 상호작용:** 작은 물체는 복원한 점에 floater가 섞이고 box를 정확히 맞추기 어렵다. 손으로 작은 물체를 다루는 장면(dexterous manipulation)에서는 renderer가 없는 것을 지어내기 쉽다.
- **장기 memory:** 장기 memory가 없다. Context view가 정적인 장면은 지켜 주지만 동적인 변화가 오래 이어지거나 가려져 있던 곳이 보이면 디테일이 바뀔 수 있다.
- **효율:** 장면 하나를 복원하는 데 수십 분이 걸리고 renderer도 실시간과는 거리가 멀다. Few-step distillation이나 streaming inference가 interactive rendering으로 가는 방향으로 제시된다.

## 11. 마무리

| 구성 요소 | 역할 | 핵심 설계 |
|---|---|---|
| Proxy world | 장면의 state | 물체마다 category + upright 3D box(중심, 크기, yaw) + 물리 속성, 바닥·벽은 평면. 외관은 기록하지 않음 |
| Agentic reconstruction | Context view → 초기 proxy world | camera·depth(없으면 π³로 추정), agent가 고른 category로 Boxer 후보, SAM 3 보완, agent의 keep·merge·omit·add, render-and-compare + soft-ℓ1 edge fitting, 별도 reviewer |
| Scene program | 편집·실행 가능한 world | JSON에 layout, 물체, 병합·생략 근거, 질량·마찰·반발계수, 시간이 정해진 action |
| Physics engine | Transition $f$ | MuJoCo. Layout·정적 물체는 고정 collider, 움직이는 물체는 rigid body. 접촉하는 물체만 세밀한 형상 |
| Proxy video | Simulation → rendering interface | Category별 단색, 조명 없음, 16색 palette. 배치·움직임·camera 경로만 정함 |
| Renderer | Proxy video + context view → video | MiniMax H3 Ref2VA + rank 128 LoRA, joint attention, multimodal text encoder, reference image. 8개 source 약 4만 pair, 124 frame chunk |

## 참고문헌

- [MUNDO: Towards Customizable World Models (arXiv)](https://arxiv.org/abs/2611.37932)
- [MUNDO (Project Page)](https://mundo-world-model.github.io/)
- [Code World Model: Coding Agent as World Brain (arXiv)](https://arxiv.org/abs/2608.25927)
- [Code Video Model (Tech Report)](https://code-video-model.github.io/tech_report.pdf)
- [Programmable World Model (arXiv)](https://arxiv.org/abs/2609.10540)
- [AgentSTAR: Agentic Shape Tracking and Reconstruction from Monocular Videos (arXiv)](https://arxiv.org/abs/2609.24487)
- [LiteReality-Agent: An Agentic System for Interactable 3D Indoor Scene Reconstruction (arXiv)](https://arxiv.org/abs/2610.01863)
- [MiniMax H3 (Blog)](https://minimax.io/blog/minimax-h3)
- [Qwen3-VL Technical Report (arXiv)](https://arxiv.org/abs/2511.21631)
- [Cosmos World Foundation Model Platform for Physical AI (arXiv)](https://arxiv.org/abs/2501.03575)
