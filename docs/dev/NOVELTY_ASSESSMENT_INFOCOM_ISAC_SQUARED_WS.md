Ryan, **I think Lightspeed is a strong fit for ISAC², and the staged promotion ladder is the right architecture for this work. My recommendation is to preserve the full research program while giving the six-page submission a much more specific scientific center:**

> **How do the executed communications receiver and the compute deployment change which sensing method produces a correct, timely result?**

That question connects your receiver-stage ablations, algorithm work, native implementation, Spark/GB300 experiments, and eventual Aerial deployment. It also gives you a substantive answer to “How is this different from NVIDIA’s work?”

I would continue building the broader study. I would also establish a **workshop protocol that can finish independently of the entire implementation roadmap**. The submission should depend on a few decisive comparisons, with the broader development continuing around them.

Your deck already contains the ingredients for this framing, particularly H1–H3, the four observation stages, and the separation between the digital-twin paper and the later Aerial evaluation. Those are the parts I would bring to the front of tomorrow’s discussion. Lightspeed ISAC v1.1(1).pptx

## 1. The fit to the call is unusually direct

Based on the CFP you supplied, this workshop explicitly welcomes **reproducible experiments**, compute-aware sensing, hardware acceleration, edge inference, and systems work that considers sensing, communications, and computational cost together. An OTA campaign is not a stated prerequisite.

Your proposed study can address those dimensions in the same experiment:

| ISAC² emphasis | What Lightspeed can establish |
|---|---|
| Sensing quality | Detection at a fixed false-alarm operating point, with physical error where applicable |
| Communication performance | Executed PUSCH decoding, CRC/BLER, correctly decoded payload rate, and radio deadline outcomes |
| Computational cost | Native execution time, acquisition-to-decision latency, contention, transport, and selected energy measurements |
| Hardware/software co-design | How observation representation, sensing method, and placement interact |
| Cognition and contextual information | Whether pilot timing, allocation masks, and receiver state improve interpretation under changing conditions |
| Reproducibility | Paired channel realizations, actual receiver outputs, frozen models, and traceable experiment records |

The particularly strong feature is that these need not become separate sections reporting unrelated numbers. **The same sensing choice can affect accuracy, observation age, and the radio’s service-time tail.** That is the integration the call is asking for.

You also do not need to add reinforcement learning merely because the workshop has “cognition” in its title. A receiver-conditioned sensing method and an experimentally established compute-aware operating region already fit several listed topics. A closed-loop selector would be an additional contribution if you choose to implement and evaluate one.

The digital twin has a positive scientific purpose here: it lets you replay the **same channel, transmitted symbols, noise, and allocation** while changing the receiver stage or sensing method. That provides controlled comparisons that separate OTA captures cannot reproduce exactly.

## 2. The novelty comparison should cover the current NVIDIA portfolio

I reviewed the supplied papers alongside the current NVIDIA documentation and the newer DeepSig dApp papers. The main conclusion is that the strongest novelty sits in **the measured interaction between receiver processing, sensing decisions, and execution conditions**.

### What the closest work already establishes

| Closest work | Established contribution | The question Lightspeed can pursue |
|---|---|---|
| **NVIDIA dApps/cuSense** | Sensing from actual PUSCH channel estimates; native CUDA/TensorRT serving; live Aerial integration; sharing-mode and inference-latency measurements | How different stages of the same receiver change sensing, whether training can recover from those changes, and what sensing costs the radio under controlled load |
| **Aerial ISAC SDK 1.1** | SRS sensing, range–Doppler processing, detection/tracking, classical and learned clutter suppression, simulation, and replay | Whether algorithms retain their operating point and ranking when their input comes from an executed communications receiver and their decisions face a common deadline |
| **DeepSig CUDA-OCUDU and the newer dApp platform** | Accelerated PHY execution, access to resident data, multiple application insertion points, and measured interface behavior | The sensing consequences of those insertion points and the joint radio–sensing operating region |
| **NVIDIA’s training–simulation–deployment workflow** | A staged path from algorithm development to real-time execution | An ISAC-specific observation and evaluation contract that supports controlled promotion across receivers |

There are several details worth carrying into the manuscript.

**First, cuSense is a strong baseline.** The supplied paper uses the receiver’s PUSCH estimate after frequency interpolation, implements native preprocessing and TensorRT inference, and studies MIG, MPS, and time slicing. Its localization evaluation assumes a target is present; it explicitly does not evaluate missed detections or false alarms. Its reported 241 μs median starts at notification of the third slot, rather than at acquisition of the first contributing radio sample. Those distinctions support your proposed evaluation, but the paper should acknowledge the substantial system already demonstrated. 2512.06493v3(1).pdf

**Second, the released SDK broadens the comparison beyond cuSense.** NVIDIA now provides SRS detection and tracking, Sionna RT examples, replay, angle-processing examples, and NeuralMTI. Consequently, adding target-absent cases distinguishes Lightspeed from the cuSense localization experiment, but detection alone does not distinguish it from the current SDK. Your latest S6.15 comparison already anticipates this correctly. [GitHub](https://github.com/NVIDIA/aerial-isac-sdk?utm_source=chatgpt.com)

There is also useful support for your research question in NVIDIA’s own NeuralMTI documentation: it distinguishes the preprocessing used during training from the SDK detection chain, including antenna combination and timing/phase corrections. **Observation formation is a consequential part of the learning problem.** A controlled study of that relationship is timely and technically meaningful. [Hugging Face](https://huggingface.co/nvidia/aerial-isac-neural-mti?utm_source=chatgpt.com)

**Third, use the August DeepSig paper as the accelerated receiver foundation, while accounting for its September follow-ons.** The attached CUDA-OCUDU paper establishes the resident PHY and its performance. The subsequent dApp papers introduce resident applications, bounded observers, and interface measurements under live-cell load. That means the novelty argument should advance beyond making tensors accessible or showing that interface tails matter. The distinctive experiment is what happens to sensing quality and joint service when those capabilities are used. 2608.04338v1(1).pdf [arxiv.org](https://arxiv.org/abs/2609.07843?utm_source=chatgpt.com)

Finally, **MUSIC-lite is useful motivation for computation–accuracy tradeoffs, but it is a different implementation study**: approximate arithmetic in a CORDIC/SVD hardware design. I would cite it when motivating the computational design space, then use an appropriate common GPU implementation for your own classical comparisons. Its hardware area/power results would not be a useful direct performance target for Spark or GB300. 2407.04849v1.pdf

### My novelty judgment

I see a defensible and potentially strong **systems-and-experimental contribution**, with room for a substantive algorithmic contribution.

The strongest claim is:

> **Lightspeed determines whether sensing methods selected on ideal or pilot-derived channels retain their advantage when evaluated on executed receiver observations, under the acquisition and execution conditions of an accelerated RAN.**

I did not find that same controlled combination in the closest sources reviewed. That is a sound basis for positioning the study without making a broad “first GPU ISAC” claim.

## 3. H1–H3 already provide a coherent paper

Your hypotheses are considerably more focused than the full experiment registry. I would organize the submission around their causal relationship.

### H1: What does the communications receiver do to the sensing observation?

You already have the essential comparison:

```math
Y=g(HX+W), \qquad Z_2=\mathrm{LS}_{\mathrm{pilots}}(Y), \qquad Z_3=\mathcal{R}_{\mathrm{estimate}}(Y).
```

Here, $Z_2$ is the pilot-LS observation and $Z_3$ is the estimate actually produced by the executed receiver.

The scientific issue is that interpolation, filtering, precision, and representation can change the structures a sensing algorithm uses. Processing that helps demodulation may also improve sensing through denoising, or alter weak-target signatures. **The direction should be measured.**

The clean comparison holds the received realization and pilot support fixed, then evaluates the sensing consequences of the actual transformation. This is more informative than comparing a model fed ideal CFR with an unrelated model fed a different channel estimate.

I would explicitly distinguish two experiments:

- **Fixed-model sensitivity:** change the input stage while holding the downstream model fixed.
- **Recovery:** retrain or condition the model for the executed observation.

Together, these distinguish an addressable domain mismatch from information that the downstream algorithm can no longer use. A drop after switching inputs, by itself, does not establish irreversible information loss.

### H2: Does training on executed observations materially change the result?

Your three proposed training domains make sense:

1. Ideal-channel training.
2. Observation-matched training, including the declared sampling/noise/representation.
3. Receiver-executed training.

Evaluate all three on **the same held-out executed observations**.

That produces a useful answer to an industrial development question: how far can cheap offline training take the model, and when does incorporating the executed receiver change the selected method or operating point?

This is also where the promotion ladder earns its keep. If the cheaper training representation is sufficient over a declared operating region, that validates an efficient development route. If executed training changes performance substantially, you have identified where the extra fidelity matters.

### H3: Can a sensing method use the receiver’s context?

For the workshop, I would make the proposed method concrete:

> A causal sensing model conditioned on the observations’ sampling mask, actual timestamps, and available receiver state.

Then compare **the same architecture with and without that conditioning**, including unseen allocation patterns.

That experiment is easier to interpret than an unrestricted CNN-versus-GRU-versus-Transformer tournament. It asks whether the model needs to know how the network produced its observations.

You can still compare architectures. I would select one primary temporal architecture and use the others as controlled alternatives where they answer a specific question.

The paper’s argument then becomes connected:

> Receiver processing changes the sensing input; training and conditioning address that change; execution measurements determine whether the resulting method remains useful under radio load.

## 4. My recommended six-page experimental scope

The current source snapshot provides an important starting point: the accepted demonstration already includes the executed PUSCH chain, O2/O3 observations, the native sensing core, and paced processes. The newer digital-twin plan contains **51 implementation steps**, while the conference matrix contains **15 simulated experiment families plus OTA**. Those are appropriate dimensions for the broader program, but they need not all become dependencies of this submission. See the [supplied source archive](https://chatgpt.com/library?file_id=libfile_fde3_f-739e4ccfffac8191bf225f17aa77f6fd_9dc344905674819197f163371282680c&account_id=personal), especially `DEVELOPMENT_DIGITAL_TWIN.md`, `EVALUATION.md`, and `experiments/conference/MATRIX.md`.

I would select the following package.

### Primary signal and task

**Use PUSCH DM-RS as the primary sensing source**, because the executed-receiver path is already present.

Choose one primary task and operating point: timely target detection, with a physical-error condition if the selected task includes localization. Report localization error as a supporting result rather than allowing it to replace detection performance.

Use one primary cell configuration for the main ablations. Retain the existing 20 MHz configuration as the development anchor. For the OCUDU–Aerial comparison, choose a common supported configuration; if that requires 100 MHz, run both receivers at 100 MHz for that experiment.

This avoids turning bandwidth into another full experimental dimension while preserving the comparison you need.

### Primary sensing methods

I would keep three main methods:

- **A classical complex-valued chain**, using a declared clutter treatment and calibrated detector.
- **The cuSense-inspired CNN**, as your established learned reference.
- **One causal, receiver-conditioned model**, with its conditioning ablated.

That is enough to represent different ways of using the observation while leaving room to explain the result.

### Primary experiments

| Experiment | What changes | What remains fixed | Result it supports |
|---|---|---|---|
| **Receiver-stage effect** | Pilot LS versus executed estimate | Channel, noise, grant, pilot support, downstream method | H1 |
| **Training-domain effect** | Ideal, observation-matched, executed training | Held-out executed input and evaluation rule | H2 |
| **Context-conditioning effect** | Metadata/timing conditioning on versus off | Architecture, histories, training budget, test allocations | H3 |
| **Execution under load** | Radio/sensing overlap and selected placements | Frozen methods, offered workload, sensing deadline | Joint sensing–communications–compute result |
| **Aerial transfer check** | Receiver and host adapter | Common stimulus and frozen sensing core | Promotion evidence |

Several of these can share one multi-panel figure. They should not become five independent mini-papers.

The scene suite should actively vary the phenomena that explain your hypotheses: weak returns, changing background clutter, motion/stop intervals, and different allocation patterns. Your compute capacity is valuable here because it lets you obtain **independent realizations and controlled coverage**, rather than relying on a few attractive trajectories.

For the held-out analysis, keep scene/trajectory groups intact, calibrate thresholds on validation data, and report paired uncertainty across independent groups. Those choices make the ablations persuasive without consuming much manuscript space.

### What I would keep outside the submission’s critical path

I would retain these in the program, but give them a later publication or artifact role unless they directly support the selected claim:

- The full reference-signal sweep.
- Every clutter canceller and CFAR variant.
- All covariance/MUSIC variants.
- The joint channel-refinement objective.
- All functional splits.
- Software UE and core integration.
- Every memory path, sharing control, and lowering option.

Each of those can produce worthwhile work. The six-page issue is that each introduces another mechanism to explain and another set of controls to establish.

## 5. How to make the NVIDIA comparison decisive

There are two legitimate comparison levels, and I would keep their claims explicit.

### The PUSCH comparison

For the primary study, evaluate the **cuSense-inspired implementation on the same data and receiver observations** as the other methods. Identify it as a reproduction/adaptation, with its own training and configuration.

The published cuSense results provide context. The direct comparison comes from your matched experiment.

This gives a clear differentiation even without claiming that Lightspeed generally outperforms NVIDIA’s released sensing software.

### The released SDK comparison

Your S6.15 plan is particularly good. It proposes running the released SRS chain unchanged, with an `as_shipped` arm and an `at_point` arm that matches the evaluation conditions through supported settings.

The most informative intervention is:

> **Keep NVIDIA’s downstream sensing chain fixed and change only the observation it receives.**

That isolates the receiver question while using an external implementation.

For a direct comparison, match:

- SRS occasions and antenna observations.
- Coherent processing interval and physical history.
- Search region and target definition.
- The empirical false-alarm calibration rule.
- Timing boundaries.

The current SDK already supports simulation, replay, classical processing, and learned suppression, so this would be a meaningful comparison against its actual capabilities. [GitHub](https://github.com/NVIDIA/aerial-isac-sdk?utm_source=chatgpt.com)

**My recommendation:** make S6.15 a high-priority extension with an early decision date. If the SRS producer and unchanged SDK baseline run cleanly by December 12–15, include a compact corroborating experiment. If the advisor wants the paper to make a broad claim of improvement over the released SDK, then promote this to a required experiment and remove another axis to accommodate it.

A PUSCH-focused receiver study can stand on its own. A broader claim about NVIDIA’s sensing algorithms should be supported by the matching SRS experiment.

## 6. Your three-computer ladder is technically well motivated

There are two separate structures in your plan, and keeping them distinct will help the discussion.

### The promotion ladder

| Rung | Scientific role | Evidence to obtain |
|---|---|---|
| **DeepSig-OCUDU + simulated channels** | Controlled access to the executed receiver and its intermediate observations | Paired receiver-stage results and real decoding outcomes |
| **Aerial Framework** | Transfer into NVIDIA’s development/runtime path | A matched receiver comparison and a functioning sensing-core port |
| **Aerial Testbed** | Integration with the deployed radio system | HIL/OTA evaluation under the later protocol |

### The execution placements

| Placement | Experimental question |
|---|---|
| **One Spark, MPS** | What happens when the PHY and sensing share accelerator resources? |
| **GB300, shared execution and MIG** | What does isolation change at a common workload? |
| **Two Sparks over CX7** | When does separating computation justify the additional transport and observation age? |

The first structure is a development methodology. The second is an experimental factor. You can retain both without crossing every method, receiver, placement, split, and bandwidth.

Your distinction about **Aerial Framework’s current PUSCH reference path is correct**. It should be kept separate from the capabilities of the broader CUDA-Accelerated RAN/Testbed products and the sensing SDK. NVIDIA’s Framework documentation explicitly describes a PUSCH example and a progression from algorithm authoring through compiled execution and MAC/RU-emulated validation. [Aerial Framework](https://docs.nvidia.com/aerial/framework/latest/overview/index.html?utm_source=chatgpt.com)

The general staged workflow also has clear precedent in NVIDIA’s AI Aerial work, which moves a learned channel estimator from a digital twin to a real-time testbed. Your contribution can be the **ISAC-specific experiment and transfer evidence** carried through that workflow. [arxiv.org](https://arxiv.org/abs/2510.01533?utm_source=chatgpt.com)

### Where I agree with your efficiency argument

You have a strong technical case for performing most algorithm exploration in isolated, reproducible pipelines.

NVIDIA’s pyAerial documentation explicitly states that its Python-accessible components behave numerically identically to the corresponding cuPHY components because they invoke the same CUDA code. That supports the principle of separating algorithm evaluation from the full surrounding system. [Aerial CUDA-Accelerated RAN](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/pyaerial/overview.html?utm_source=chatgpt.com)

The useful way to apply that principle is to establish the relevant equivalence, then measure what changes at integration:

1. **Identical observation, identical model:** verify consistent inference through the different adapters/runtimes.
2. **Identical transmitted stimulus, different receiver:** measure how the produced estimates and sensing decisions change.
3. **Identical sensing workload, different execution conditions:** measure timing, queueing, drops, and radio interference.

These are different experiments. In particular, the second should not require equal decisions: legitimate receiver differences are part of what you want to study.

A full end-to-end stack belongs in an experiment when the claim depends on its scheduler, traffic behavior, UE interactions, or fronthaul. It does not need to be recreated for every receiver-stage or training-domain comparison.

For tomorrow, I would explain the platform choices through those scientific roles. That gives the academic grant work and the Aerial path a clear technical relationship.

## 7. How Spark and GB300 can make this substantially stronger

I agree that these machines open a serious architectural opportunity. I would use them to establish **which sensing capability remains feasible as the communications workload and sensing workload grow**.

The most interesting outcome would be a change in the preferred method:

- One method has the strongest standalone sensing quality.
- Another produces more correct decisions by the deadline under shared execution.
- Isolation or separation allows the more demanding method to retain its advantage.

That is a hypothesis to test, rather than a result to assume. It would connect algorithm choice directly to architecture.

### Measure actual overlap

Your planned S5.5 experiment is important here. The accepted demo provides a functioning baseline; the study should deliberately create overlap between sensing and PHY execution.

The plan already offers useful mechanisms: alter the sensing-window phase relative to the UL burst, or increase sensing work per window, and record actual overlap. This makes the load experiment an explanation of resource competition.

### Separate isolation from platform capacity

For GB300, include **shared execution and MIG on the same station**.

That comparison identifies the effect of partitioning on that hardware. Comparing Spark/MPS only against GB300/MIG would combine platform capacity and isolation in one change.

Then show the placements in two ways:

- At the **same absolute workload**, to compare service.
- Across a **load sweep**, to compare the feasible operating regions.

The distributed Spark arm can be a selected subset using the same frozen sensing finalists. It does not require repeating every algorithm-only ablation.

### Use one application deadline across placements

For architecture comparisons, I would use a common sensing deadline $D$, common correctness criteria, and a common false-alarm operating point.

Your primary endpoint can remain:

```math
P_{\mathrm{timely}}(D) = \mathrm{Pr}\!\left[ \text{correct sensing decision and }L\le D \mid \text{target present} \right],
```

where $L$ starts at the first contributing sample and ends at publication.

Report it beside radio BLER, correctly decoded payload rate, and radio deadline misses. Late or missing sensing results stay in the denominator.

The current documents allow deadlines to be calibrated by placement. Calibration is useful for characterizing each machine, but **the service target used to rank placements should remain common**. Otherwise the meaning of “timely” changes between systems.

Report post-window processing latency separately so readers can distinguish the cost of acquiring information from the cost of processing it. That also gives a clean boundary for comparisons with published serving latencies.

Energy per timely correct decision would be useful if the measurement path is ready. For the two-host arm, include both machines in the stated system boundary.

## 8. A six-page manuscript that can carry this argument

I would target **three main figures and one compact table**.

1. **Architecture figure:** the executed receiver, O2/O3 observations, common sensing core, and promotion ladder.
2. **Receiver/method figure:** paired receiver-stage effects, training-domain effects, and the conditioning ablation.
3. **Execution figure:** timely sensing versus offered load, with radio service shown alongside it.
4. **Table:** configurations and a compact Aerial transfer result, or the matched SDK comparison if that becomes central.

A workable page budget is:

| Content | Pages |
|---|---:|
| Introduction and closest related work | 0.85 |
| System and promotion ladder | 0.75 |
| Method and experimental protocol | 1.05 |
| Receiver and algorithm results | 1.25 |
| Execution and transfer results | 1.20 |
| Conclusion | 0.15 |
| References | 0.75 |
| **Total** | **6.00** |

The three contribution statements could be:

1. **A paired evaluation method** that connects simulated propagation to executed 5G receiver observations and real decoding outcomes.
2. **A receiver-conditioned sensing study or method** that quantifies the effects of observation stage, training domain, and sampling context.
3. **A joint operating-region evaluation** that determines which sensing methods satisfy the application target while preserving communications service.

Those contributions belong together. The broader radar and deployment registry can remain part of the released research platform and later papers.

A title that reflects this center would be:

**Lightspeed: A Receiver-Executed Digital Twin for Timely ISAC**

If the cross-receiver results become prominent:

**Lightspeed: Receiver-Conditioned ISAC Across GPU-Accelerated RANs**

## 9. What I would decide tomorrow, and how I would work toward December 29

I would ask the advisor to settle four things:

1. **Primary scientific claim:** receiver effects and their recovery, with execution under load as the systems consequence.
2. **Required baselines:** classical, cuSense-inspired, and one conditioned method; decide whether the released SRS SDK is mandatory.
3. **Required promotion evidence:** one matched Aerial Framework result, rather than completion of every integration mode.
4. **Submission dependencies:** a declared workshop subset that can be frozen and measured before the entire program finishes.

The newest plan sequences a great deal of implementation before final calibration and the campaign. For this deadline, I would create a selected protocol whose own dependencies can finish earlier.

| Date | Target |
|---|---|
| **December 9** | Agree on the claim, required comparisons, primary task, and figure questions. Begin the manuscript structure and methods. |
| **December 12** | Confirm that the research episodes and core comparator pipelines run; select the primary cell and temporal model. |
| **December 15** | Decide the exact role of SRS/SDK, Aerial transfer, and GB300 results. Schedule only the required borrowed-Spark measurements. |
| **December 18** | Freeze the workshop models, thresholds, comparisons, and evaluation protocol using validation evidence. |
| **December 21–22** | Complete the main held-out results and a full six-page draft. |
| **December 23–26** | Advisor review and focused reruns needed to resolve specific claims. |
| **December 27–28** | Final figures, references, page budget, and submission buffer. |
| **December 29** | Submission deadline supplied in the CFP. |

I would start writing the architecture and methods now. The results determine the findings; they do not need to determine whether the manuscript has a coherent structure.

For the advisor meeting, I would put it this way:

> “Lightspeed’s contribution is a controlled study of how the communications receiver and execution architecture determine usable ISAC performance. OCUDU gives us access to paired receiver stages. Aerial Framework lets us test transfer into NVIDIA’s runtime. Spark and GB300 let us determine when sharing, isolation, or separation changes the sensing method we should choose. The workshop paper will establish those relationships with matched experiments; the broader registry and OTA promotion remain the larger program.”

**I would keep pursuing the substantial study. I would make the six-page paper depend on a decisive receiver–sensing–compute result as soon as that result is ready.** That preserves the ambition of Lightspeed, gives each platform a clear purpose, and makes the December submission a concrete research contribution with a credible path into Aerial.

---

**Yes. Based on the ISAC² call you shared and the closest work we examined, Lightspeed has a defensible academic novelty case for that workshop.** I would support pursuing it as an original experimental systems paper.

The strongest contribution is the relationship your study investigates:

> **How does the communications receiver change the information available for sensing, and how do those changes interact with algorithm choice and execution architecture to determine whether sensing succeeds on time?**

That is a substantive research question. Your proposed experiments provide a way to answer it with controlled evidence.

## 1. The call explicitly supports this kind of contribution

The [call you shared](https://infocom2027.ieee-infocom.org/workshop-integrated-sensing-and-communication-cognition-isac2-program) welcomes “original, unpublished research papers, visionary studies, and experimental work.” It especially encourages jointly considering:

- Sensing quality.
- Communication performance.
- Computational cost.
- Validation through reproducible experiments or complete systems.

Your proposed study maps directly onto those requirements. It connects detection quality and false alarms to the observations produced by an executing receiver, then measures whether the sensing workload remains useful alongside communications processing.

**That gives the work both topical relevance and a plausible original contribution.** The academic case comes from the new relationships the experiments establish, rather than simply from working in an area listed in the CFP.

The call does not stipulate a new waveform, a new neural-network family, a theoretical result, or OTA validation as the required form of novelty. A carefully designed experimental investigation is explicitly within scope.

## 2. The scientific contribution goes beyond combining existing tools

Using established components is compatible with original research when their combination enables a previously unanswered question to be investigated convincingly.

Here is where I think your strongest academic contributions lie:

| Proposed contribution | New knowledge the study can establish | My assessment |
|---|---|---|
| **Paired receiver-stage evaluation** | Which receiver transformations change sensing performance, under what conditions, and by how much | Strong central experimental contribution |
| **Training on receiver-executed observations** | When ideal or observation-matched training transfers, and when the executed receiver must be represented during training | Substantive methodological and empirical contribution |
| **Timing and receiver-state conditioning** | Whether knowledge of how observations were produced improves performance on unseen allocations | A credible algorithmic contribution if isolated through ablation |
| **Joint sensing and radio evaluation** | Which sensing methods remain useful under communications load, and how placement changes that choice | Strong systems contribution |
| **Promotion across OCUDU and Aerial** | Whether the observation contract, method, and conclusions transfer across receiver implementations | Supporting methodology, strengthened considerably by measured transfer |

The general idea that “receiver processing affects sensing” is broad. Your opportunity is to establish the **specific mechanisms and design consequences** in an executing 5G receiver.

For example, the study could establish that a particular transformation improves one sensing method but harms another; that training on the executed estimate recovers a substantial part of a performance change; or that allocation-aware conditioning preserves performance when the pilot history changes.

Those are findings another researcher can use to decide **where to obtain observations, how to train a sensing method, and how to deploy it**. That is the academic value.

### The paired experiment is particularly important

Holding the channel realization, transmitted waveform, noise, and grant fixed while comparing pilot-LS observations with the receiver’s executed estimate gives you unusually clean attribution.

You can separate:

1. What changed because of receiver processing.
2. What changed because the model was trained for a different representation.
3. What changed because the execution environment delayed or dropped the decision.

That separation makes the study much stronger than a collection of accuracy and latency measurements from unrelated configurations.

## 3. The distinction from NVIDIA is academically defensible

The closest NVIDIA paper establishes a substantial platform: GPU-accelerated dApps, live Aerial integration, multiple serving options and sharing modes, and cuSense localization from PUSCH channel estimates. Its principal contributions are the framework and the demonstrated sensing application. [arxiv.org](https://arxiv.org/abs/2512.06493?utm_source=chatgpt.com)

The current Aerial ISAC SDK broadens that foundation with SRS sensing, detection and tracking, simulation, replay, angle-processing examples, and learned clutter suppression. Those capabilities need to be credited in your positioning. [GitHub](https://github.com/NVIDIA/aerial-isac-sdk?utm_source=chatgpt.com)

**Your question remains distinct:** how do sensing conclusions change when the receiver observation, training representation, and execution conditions are varied in a controlled way?

The reasonable reviewer objection would be:

> “Is this another implementation of existing sensing methods on a different GPU?”

Your answer should identify the experiment and its finding:

> “We hold the propagation and transmitted realization fixed, expose the observations produced at different stages of the executing receiver, and measure how receiver processing and training-domain choice affect sensing. We then determine whether those sensing gains survive the execution conditions imposed by communications processing.”

That answer identifies an original investigation. It gives the reader something more specific than a platform substitution.

The same reasoning applies to the newer DeepSig dApp work. It already establishes application interfaces and measures their timing behavior. Lightspeed can use those advances as the foundation for studying **the sensing outcome and the cost to communications service**. [arxiv.org](https://arxiv.org/abs/2609.07843?utm_source=chatgpt.com)

You also do not have to establish that Lightspeed universally beats NVIDIA. A publishable contribution can explain when a released method transfers, when it needs a different observation or training representation, and which deployment preserves its useful performance.

Your proposed experiment that holds NVIDIA’s sensing chain fixed while changing its input observation is especially persuasive because it makes the comparison easy to interpret.

## 4. The systems question gives the paper its networking relevance

The receiver-stage study is already meaningful signal-processing research. The joint execution study connects it particularly well to this workshop’s networking and computing interests.

The key question becomes:

> **Does the sensing method we would choose from standalone accuracy remain the method we should deploy when the radio and sensor share resources?**

A compact way to express the proposed investigation is:

```math
m^\star(r,p,\lambda,D) = \arg\max_m P_{\mathrm{timely}}(m,r,p,\lambda;D),
```

subject to a common false-alarm target and an acceptable radio-service requirement, where:

- $r$ is the receiver or observation stage.
- $p$ is the execution placement.
- $\lambda$ is the offered workload.
- $D$ is the sensing deadline.

This is a statement of the research question, not a claim that the optimization notation is itself novel. The contribution is establishing **how the preferred method changes across those conditions, and explaining why**.

That is where Spark and GB300 become scientifically valuable. They let you intervene on sharing, isolation, and separation, rather than merely report that a larger processor finishes sooner.

For example, a method could deliver the strongest standalone sensing quality yet lose its advantage in timely detection under shared execution. An isolation configuration could preserve that advantage while maintaining the radio’s deadline behavior. Alternatively, the experiment could establish a region in which shared execution is sufficient and separation offers no useful benefit.

Either kind of well-supported result informs system design. **The study does not need to be organized around a predetermined winner.**

## 5. A digital-twin study is appropriate for the claim you are making

For these questions, the twin is a research instrument with a specific advantage: **controlled, repeatable interventions**.

It allows you to ask what happens to the same physical realization when you change the observation stage, receiver implementation, sensing method, or execution arrangement. The actual receiver and sensing implementation can execute while the propagation stimulus remains reproducible.

That is well aligned with the call’s emphasis on reproducible experiments.

NVIDIA’s own development approach also uses staged progression from digital-twin evaluation to real-time implementation. Your ladder follows an established engineering logic while adding an ISAC-specific investigation and evaluation contract. [arxiv.org](https://arxiv.org/abs/2510.01533?utm_source=chatgpt.com)

For this workshop paper, I would assess the evidence against the claims:

- A receiver-processing claim needs matched receiver observations.
- A training-domain claim needs common held-out evaluation.
- A contention claim needs actual overlapping execution and radio outcomes.
- A transfer claim needs a measured move across the relevant receiver or runtime boundary.

Those are the experiments that establish the scientific argument. Adding a core network or a software UE is useful when it affects the phenomenon being investigated. It is not automatically an additional source of novelty.

## 6. What would make me regard the submission as academically convincing?

For this six-page paper, I would look for **one clear primary finding supported by a small, coherent set of experiments**.

A convincing package would contain:

1. **A matched baseline.** An established sensing method evaluated on the same observations and task.
2. **A result that reveals something consequential.** A receiver-stage effect, a training-transfer result, or a change in which method meets the joint service requirements.
3. **An ablation that explains the result.** For example, separating receiver processing from training mismatch, or metadata conditioning from architecture size.
4. **Evidence of the systems consequence.** Timely sensing alongside actual decoding and radio deadline outcomes.
5. **A design conclusion with a declared scope.** Something another researcher can use when selecting an observation, model, training procedure, or deployment.

You do not need every planned algorithm and deployment mode to establish that package. A single carefully explained receiver effect, its recovery or mitigation, and a joint execution result could provide a substantial core for this call.

A new sensing architecture could strengthen the paper. It is also academically legitimate for the main contribution to be a rigorous characterization that changes how existing methods should be evaluated or deployed.

## My academic judgment

**The proposed novelty stands up for ISAC².** Relative to the closest work we examined, there is a clear research space around:

> **Receiver-conditioned sensing quality and its interaction with the execution conditions of an accelerated communications system.**

The distinction to preserve is between **a defensible proposed contribution** and **a demonstrated finding**. Your existing demonstration establishes the experimental capability. The ablation campaign establishes the knowledge that capability produces.

That is the normal evidentiary step from a strong research design to a paper; it does not require reinventing Lightspeed or completing the entire program before submission.

For your advisor discussion, I would state it plainly:

> “The novelty is a controlled investigation of how an executing communications receiver changes ISAC, how sensing methods can account for that change, and which methods remain useful under radio-service constraints. That directly addresses the workshop’s joint sensing, communications, and computation emphasis.”

**I would defend that as a legitimate original contribution to this workshop and recommend submitting a focused paper around it.**
