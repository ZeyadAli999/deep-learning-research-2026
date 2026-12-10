# Presenter notes and directed defense

Speaker ownership is proposed for rehearsal. Each presenter should confirm their slot and describe only their actual contribution. Rewan Mosaad covers the problem and V1 design, Zeyad Said covers the evidence and benefit predictor, and Khaled Mohamed covers the evaluation and conclusions. These speaking assignments do not establish CRediT roles.

| Slide | Time | Presenter | Why this slide is here |
|---|---|---|---|
| 1 | 0:00–0:35 | Rewan | Introduce the one question connecting both experiments. |
| 2 | 0:35–1:30 | Rewan | Show the real view ordering using an original geometric example and define both flip directions. |
| 3 | 1:30–2:35 | Rewan | Establish equal cost before discussing accuracy. Includes a 25-second optional demonstration. |
| 4 | 2:35–4:00 | Rewan | Separate threshold transfer from allocation and hand off to V1 evidence. |
| 5 | 4:00–4:55 | Zeyad | Present noise calibration's average gain and two adverse conditions. |
| 6 | 4:55–6:00 | Zeyad | Show the matched entropy/random result, the fixed-three lead and harmful flips. |
| 7 | 6:00–7:00 | Zeyad | Connect the V1 evidence to the signed outcome and acknowledge the prior formulation. |
| 8 | 7:00–8:00 | Zeyad | Explain identity-only features, development isolation and the two ablations. |
| 9 | 8:00–9:00 | Khaled | Define the disjoint test populations and how the two architectures relate. |
| 10 | 9:00–9:55 | Khaled | Explain the independent seal and label gates and define the computation units. |
| 11 | 9:55–11:00 | Khaled | Explain both adverse primary effects and distinguish seed markers from the paired intervals. |
| 12 | 11:00–12:00 | Khaled | State the supported conclusions and limits before handing over to the graders. |

## Main talk

**1 — Rewan, 0:00–0:35.** “Suppose we can afford three model evaluations per image. We can give three evaluations to everyone, or reserve extra work for some images. The question is who should get it. We studied that question in two experiments. First we measured where uncertainty did and did not help. Then we registered a test of whether a model can predict the benefit of more views. The second result still awaits steward scoring.” Pause briefly after the question.

**2 — Rewan, 0:35–1:30.** “Start with the sail illustration. Identity is the image as received. The other views show a horizontal flip and small shifts, in the same order as our actual evaluation. In the benchmark we shift by two pixels with reflection at the frame edge. A selected image gets all four extra views and we average its class probabilities before taking the winning class. That average can repair a mistake, or it can change a correct identity answer into a wrong one. Both changes are part of the outcome. An unchanged correctness state counts as zero even if the predicted class changes.” Point to each flip direction. The sail is an original vector illustration and has no model output. Cite Shanmugam et al., ICCV 2021.

**3 — Rewan, 1:30–2:35.** “We count an image through the backbone once for each view. Identity uses 120 passes for a chunk of 120. At a budget of three per image, there are 240 passes left. Four additional views per upgrade buys 60 upgrades. The two colored rows spend the same amount even though they choose different recipients. The fixed-three comparison also spends 360. It gives identity and the next two views to every image, so it changes both the bundle and the distribution of passes.” If the dashboard is open, demonstrate one move from budget 2 to 3 within 25 seconds. Otherwise use the tile rows and Backup A. Cite the V2 Experiment Matrix.

**4 — Rewan, 2:35–4:00.** “V1 asked two questions. H1 asked about spending. The same held-out training IDs supply clean and noisy calibration views. We fit a separate entropy median for each and keep both thresholds fixed at test time. We ask which yields smaller absolute distance from three passes per image. Signed drift then tells us which direction the policy misses. H2 asked about recipients. Both policies use the same images, backbone and views, and upgrade 60 per chunk. Only the ordering changes. The random arm uses complementary masks so each image is selected exactly once across them, giving the uniform expectation for an additive metric. The test slice contains 2,400 screened official IDs under motion blur, defocus blur, pixelation and JPEG at severities two and four.” Pause to distinguish the two tests. **Handoff:** “Zeyad will show what changed in each test and where entropy fell short.” Cite the accepted V1 protocol and Task 07.

**5 — Zeyad, 4:00–4:55.** “Follow the target line at three. Clean calibration overspent at 4.165 passes and noise calibration underspent at 2.220. Across the registered conditions the absolute drift fell by 0.3844 passes per image. The adjusted interval lies above zero. That average leaves failures visible. For defocus blur at severity two, drift increased from 0.403 to 1.374. Pixelation at severity two also worsened. A median makes half the calibration images trigger. Shift can move the fraction on the other side of that threshold. The hard quota on the previous slide solves a separate problem from fitting a better threshold.” Cite Task 07 paired effects and condition summary.

**6 — Zeyad, 4:55–6:00.** “Now the three markers share the same pass count. Entropy scores 72.059 percent against 71.420 for expected random. The prespecified paired gain is 0.6389 percentage points, with an adjusted interval of about 0.55 to 0.73. This establishes that entropy was useful relative to random on this slice. Fixed-three reached 72.264 percent and was higher descriptively. There is no registered inferential claim for that comparison. Notice the flips below the plot. Entropy finds more corrections and more newly wrong predictions than random. An uncertainty score can find images whose predictions change, even when those changes do not all help.” Cite Task 07 policy macro and paired effects.

**7 — Zeyad, 6:00–7:00.** “This is the bridge to V2. Give an upgrade a value of plus one when it repairs the prediction, minus one when it breaks the prediction, and zero otherwise. Its average predicted value is the probability of help minus the probability of harm. An example can have high uncertainty and a mediocre predicted net gain if it has a substantial chance of harm. With a fixed number of equal-price upgrades, ranking by estimated gain maximizes the sum of those estimates. Whether the estimates transfer is an empirical question. ARoute already writes the same signed correctness difference. Its implemented language-model ranking uses predicted help divided by a predicted incremental cost. We test explicit subtraction of harm for a fixed vision action.” [ARoute, Sections 2.1 and 3.2–3.4](https://arxiv.org/html/2611.13209v1)

**8 — Zeyad, 7:00–8:00.** “Every predictor sees entropy, the largest probability, the top-two gap and predicted class. These all come from identity. The multinomial model fits the three outcomes on development examples whose label is available. We keep both clean and noisy copies of an ID together and standardize the continuous features from the fit split. We use 3,500 fit IDs and 1,500 validation IDs to select regularization. At test time the fitted score is frozen. Help-only uses the same fitted probabilities, just the help term. Entropy-only fits the same type of target using one feature. These ablations ask different questions about what a score adds.” **Handoff:** “Khaled will explain the disjoint benchmark and how the registered comparison can be checked.” Cite the registered V2 Predictor and Task 14.

**9 — Khaled, 8:00–9:00.** “We keep the original three ResNet-20 checkpoints and add independently trained MobileNetV2-0.5 models at the same three numerical seed labels. Each V2 policy comparison uses the same backbone and test IDs. The 7,200 new official IDs exclude all V1 exposure and the pinned duplicate list. We evaluate 15 corruption types at five severities. The primary test uses 45 conditions from nine types absent from V1 scoring and predictor development. Only weather is an entirely new family relative to both. Because the studies use different IDs and different condition mixes, their raw accuracy means cannot estimate a change caused by switching policies.” Cite V2 Protocol and Phase A.

**10 — Khaled, 9:00–9:55.** “Each image and condition has five cached views for each checkpoint. We counted 16.2 million actual image-view forwards. A three-pass allocator still spends 360 logical passes on a chunk. All 450 shards passed independent verification before labels were staged. The scorer completed. The complete run used 67.2 GPU account-meter minutes across both accounts. These are separate measurements. An online latency claim would need to time batching, transforms, transfers and ranking.” Cite the authenticated Task 15 record. If asked, distinguish the original timeout from the steward’s one-time acceptance of its exact verifier receipt.

**11 — Khaled, 9:55–11:00.** “Zero is the dotted line. Both adjusted intervals are on its left. Signed benefit cost 0.1542 percentage points on ResNet-20 and 0.1048 on MobileNetV2-0.5 relative to entropy. Those are the two registered tests at three passes on the 45 new conditions. Open circles show seed effects. One MobileNet seed effect is slightly positive. The intervals instead resample chunks, using the same positions across all comparisons, conditional on these models. The seed SD and both types of interval are on Backup F. These are small mean differences, and both adjusted intervals support a disadvantage in the registered scope.” Cite Task 15 primary.json.

**12 — Khaled, 11:00–12:00.** “Signed benefit avoided harmful upgrades, but it passed over more helpful upgrades. That imbalance accounts for the accuracy loss on both backbones. It performed favorably on the two source-noise types and lost accuracy on new types. That pattern is consistent with limited transfer. It cannot identify a cause. Fixed-three also led on the new types. The oracle shows room to improve assignment under the same quota, using outcomes we cannot see when choosing. Take this together with V1: calibration and an exact quota solve different problems, and a better-motivated score still needs a test under shift.” Close before 12:00 and open the directed defense.

## Offline fallback and backup cues

- **Demo, 25 seconds within slide 3.** Open ShiftLab locally before presenting and navigate to Interactive Demo. Show the synthetic marker. Select 2 and then 3, and point to the movement from 30 to 60 upgraded images. Compare the two selections at 3 and read the same 360 passes. Use fullscreen or zoom so the two lists are visible. Keep this example marked synthetic. If the reviewed official dashboard build is available, prepare Statistical Analysis as a second tab for the directed defense. Use the two architecture rows and the zero line. The PDF remains the live-talk fallback.
- **Fallback.** Open slide 3 in the PDF, point to the two rows and give the `120 + 4 × 60 = 360` explanation. Backup A shows the entire one-to-five budget grid. This uses the same time slot without a browser. Keep the PDF locally available.
- **Backup B.** Point to the two adjusted intervals and distinguish the actual units and the training-seed SD.
- **Backup C.** Explain why the four masks reproduce uniform expected additive counts and why whole chunks are resampled.
- **Backup D.** Acknowledge ARoute's signed derivation and show the distinct action and implemented score.
- **Backup E.** Separate the numerical precision paths and cost definitions. Ask the presenter named by the examiner to describe their part.
- **Backup F.** Read the exact seed-specific effects, sample SDs and both intervals. Point to the small positive MobileNet seed effect and to the separate adverse macro interval.

## Five-minute directed rehearsal

| Defense time | Proposed first responder | Question |
|---|---|---|
| 0:00–1:20 | Rewan | What insight does this add given ARoute and learned TTA? |
| 1:20–2:50 | Zeyad | Derive the quota and explain why extra views cannot leak into a score. |
| 2:50–4:20 | Khaled | What variation does your bootstrap capture, and why are both aggregate V2 effects adverse despite one positive MobileNet seed? |
| 4:20–5:00 | Directed member | What specific part of the project can you verify from your own work and its evidence? |

The times are allocations, not a measured rehearsal. Each member should rehearse a concise answer and keep the supporting backup slide ready. Answer the grader's directed question first and let other members supplement only if invited.
