# project_guidelines — extracted from the instructor PDF

**Provenance:** Text extracted from the uploaded original PDF. This is for Codex source reading; it is **not** the editable LaTeX template nor a faithful image/table reproduction. Refer to original PDF when precise page layout matters.

---

<PARSED TEXT FOR PAGE: 1 / 9>

Course code – Deep Learning Research Paper Project                                            Semester


               Deep Learning Research Paper Project
                   Guidelines, Grading Rubric and Venue-Submission Bonus
                  Course code • Semester • Instructor: Professor • TA: TA


In one paragraph. Each team writes a deep learning research paper held to the bar of a top-tier
main track (NeurIPS, ICML, ICLR, ACL and peers), with a workshop at one of those venues as
the fallback. The paper is graded out of 12 marks. Actually submitting it to an eligible venue
earns a separate bonus of 0–10 marks, outside the 12. How the bonus enters the final course
grade: set by the professor .


1    Marks at a glance

 Component                   Code     Criterion                                                Marks
                               R1     Structure                                                   1
 Report (2)
                               R2     Content and writing                                         1
                               T1     Novelty and positioning                                     1
 Theory (4)                    T2     Method design and technical soundness                       2
                               T3     Experimental design                                         1
                               I1     Implementation and reproducibility                          1
 Implementation & Results
                               I2     Experimental rigor                                          2
 (4)
                               I3     Results analysis                                            1

 Presentation & Teamwork       P1     Presentation (team mark)                                    1
 (2)                           P2     Individual contribution (per member)                        1
 Total                                                                                           12


 Code    Venue-submission bonus (outside the 12)                                              Points
    B1   Venue tier: highest tier actually submitted to (workshop of an eligible venue = 3,   0/3/6
         main track = 6)
    B2   Submission quality, from the professor’s pre-submission review (the sign-off)          0–3
    B3   Acceptance, if the decision arrives before the grade deadline                          0–1
         Maximum (main track 10, workshop 7)                                                    10


Why the split looks like this: methodology (T2) and rigor (I2) carry double weight because
unsound methods and weak experiments are the most common reasons strong venues reject papers.
Experiments are planned under Theory (T3) and carried out under Implementation (I2), so no work
is graded twice. P2 is individual, so one strong member cannot carry the team.


2    Topic, target venue and novelty

Any deep learning topic qualifies: architectures, optimization, generalization, representation
and self-supervised learning, generative models, reinforcement learning, NLP, vision, speech, graphs,
efficiency and compression, robustness, interpretability, fairness, deep learning for science, and more.
Accepted project types.


                                                    1

<PARSED TEXT FOR PAGE: 2 / 9>

Course code – Deep Learning Research Paper Project                                                 Semester


 (a) A new method, or a principled modification of an existing one.
 (b) An empirical study that answers a clearly stated question.
    (c) A reproducibility study that tests a published claim and extends it.
 (d) An analysis or interpretability study that explains why a model behaves as it does.
    (e) A theoretical result with empirical validation.
    (f) A non-trivial adaptation of deep learning to a new domain or dataset.

Choose a target venue and a fallback workshop in the proposal. Pick them by deadline:
the venue’s submission deadline should fall inside the submission window (Section 9). ACL Rolling
Review runs several cycles a year, which makes NLP topics easy to time. Workshop deadlines usually
fall roughly one to two months before the conference itself. Always confirm dates, page limits and
rules in the venue’s current call for papers; this handout states no dates for any venue.
What counts as novel at each tier.

 Tier                 Counts as novel

 Main track           A new method or insight that others would act on, backed by convincing evidence.
 Workshop             A meaningful extension; a non-trivial adaptation to a new domain; a careful study that
                      tests a published claim under new conditions; a well-analysed negative result.
 Course level         A reproduction with a small modification; a hyperparameter study without a question
                      behind it. Gradable, but not publishable.
 Not acceptable       Re-running a tutorial, a public notebook or existing code; work already published by a
                      team member; work submitted for credit in another course.


Scope to the compute you have. Available compute: GPUs / cloud credits . Small-scale
experiments with careful design score higher than large, unrigorous ones: rigor over scale.


3      Deliverables and timeline

 When           Milestone               What you hand in                                      Graded

 Week 2         Team formation          Team list (3–4 members) on LMS .                      No
 Week 4         Proposal                1 page in the course template: problem, hypothesis,   Feedback only
                                        related work you build on, datasets, baselines,
                                        compute plan, target venue and fallback workshop.
 Week 8         Mock review             Draft with preliminary results. The TA returns a      Feedback only
                                        conference-style review (Section 7).
 Week 12        Final paper and code    Named course version of the paper (PDF and            R1–R2,
                                        LaTeX source), code repository, peer evaluation       T1–T3, I1–I3
                                        from every member.
 Week 13        Presentation            Talk and Q&A (Section 5).                             P1, P2
 After          Sign-off and            Anonymised venue version, professor sign-off, proof   B1, B2
 grading        submission              of submission. Window closes at the grade
                                        deadline, date .
 By date        Decision                Acceptance notice, if it arrives in time.             B3




                                                      2

<PARSED TEXT FOR PAGE: 3 / 9>

Course code – Deep Learning Research Paper Project                                           Semester


4     Paper requirements

    • LaTeX only. Start from the provided course template (report_template/main.tex). Over-
      leaf is fine. Word or Google Docs submissions are not graded.
    • Layout. Write in the course template, or directly in the official style file of your target venue
      (the template explains both). The sections/ files copy into any official template unchanged.
    • Length. At most 8 pages of main text, Introduction through Conclusion. Limitations, Author
      Contributions, the LLM-use statement, references and appendices do not count. Pages beyond
      the limit are not read, as at a conference.
    • Required sections, in this order. Abstract; Introduction (ending with an explicit list of
      contributions); Related Work; Method; Experimental Setup; Results and Analysis (main results,
      ablations, analysis); Conclusion; Limitations (mandatory, as at ACL venues); Author Contri-
      butions (course version only); LLM-Use Statement; References; Appendix A: Reproducibility
      Checklist; further appendices as needed.
    • Two versions from one source. The template’s \anonymoustrue switch produces the
      anonymised version for submission. The named version, with Author Contributions, is the one
      graded.
    • Reproducibility checklist (Appendix A of the template, modelled on the NeurIPS paper
      checklist): claims, limitations, assumptions and proofs, experimental details, error bars,
      compute, code and data, licences, broader impact, LLM use.
    • Code. A Git repository with a README giving setup and one command per table or figure,
      an environment file, fixed seeds and configuration files. Tag the commit you submit.
    • References. BibTeX only. Every entry must be a real paper, cited correctly. Check each one
      against the publisher’s page or the arXiv record; invented references are an integrity violation
      (Section 10).

    • LLM use. Policy for this course: allowed for editing and coding help / other . Disclose any
      use in the LLM-Use Statement. You are responsible for every word, number and citation,
      and an LLM can never be an author. For the venue submission, the venue’s own LLM policy
      applies.


5     Presentation and team policy

    • Teams of 3–4 members, formed by week 2 .

    • Talk: 12 minutes plus 5 minutes of Q&A. Every member presents a part. Slides in any tool
      (Beamer recommended).
    • Q&A is directed. Graders put questions to specific members, mostly about the parts each
      member claims in the Author Contributions statement. This is the main evidence for P2.
    • Author Contributions statement. List each member with their roles from the CRediT
      taxonomy (Conceptualization, Methodology, Software, Investigation, Formal analysis, Data
      curation, Visualization, Writing – original draft, Writing – review & editing), with one line on
      what they built or wrote.
    • Peer evaluation. Each member submits a confidential evaluation of every teammate on
      LMS with the final paper.



                                                   3

<PARSED TEXT FOR PAGE: 4 / 9>

Course code – Deep Learning Research Paper Project                                                       Semester


    • Individual adjustment ( on / off ). If Q&A, the contribution statement, the repository
      history and the peer evaluations together show a member contributed substantially less, the
      professor may scale that member’s T and I marks. P2 is always individual.


6     Grading scale and detailed rubric

Every criterion is scored on the four-level scale that NeurIPS and ICLR reviewers use for soundness,
presentation and contribution (4 excellent, 3 good, 2 fair, 1 poor). Here each level is tied to a
publication tier:


                      Level     Name          Meaning
                        4       Excellent     Meets the main-track bar of a top venue
                        3       Good          Meets the workshop bar of a top venue
                        2       Fair          A solid course project, not yet publishable
                        1       Poor          Major flaws
                        0       Missing       Not present or not attempted


                                              level
      marks for a criterion = weight ×                   e.g. T2 (weight 2) at level 3 gives 1.5 marks.
                                                4
The criteria and the bar are the conferences’ own. Only the expected scope (compute, size of the
contribution) is scaled to a one-semester project.


Report (2 marks)

Criterion        4 – Main-track bar         3 – Workshop bar       2 – Course level         1 – Poor

R1 Structure     Course or official         Template and sections A required section        Not in LaTeX or not
(1)              template, unmodified;      correct; minor issues missing or misplaced      in the template;
                 all required sections in   (an unreferenced      (e.g. no Limitations),    several sections
                 order; within the page     figure, inconsistent  page limit exceeded, or   missing; unreadable
                 limit; every figure and    citation style, small several formatting        figures.
                 table numbered,            layout problems).     problems.
                 captioned and
                 referenced; consistent
                 BibTeX citations.

R2 Content       After the abstract and     Clear overall;         The main point is        Hard to follow; claims
and writing      introduction a reader      contributions stated   recoverable but takes    and contributions
(1)              can state the problem,     but some vague;        effort; contributions    unclear; citation
                 the contribution and       occasional unclear     not stated explicitly;   errors.
                 the main result; each      passages or notation   verbose or
                 contribution bullet is     slips.                 disorganised sections.
                 specific and backed by
                 a section; precise prose
                 and consistent
                 notation; every
                 reference real and
                 correctly attributed.




                                                         4

<PARSED TEXT FOR PAGE: 5 / 9>

Course code – Deep Learning Research Paper Project                                                          Semester


Theory: novelty and methodology (4 marks)

Criterion        4 – Main-track bar         3 – Workshop bar          2 – Course level         1 – Poor

T1 Novelty      A new method or             A meaningful              A reproduction with a    No new contribution
and             insight a main-track        extension, a              small modification;      (re-runs a tutorial or
positioning (1) reviewer would call         non-trivial adaptation,   related work is a list   existing code); related
                original; related work      or a careful test of a    with no clear            work missing or
                covers the closest and      published claim under     statement of             misleading.
                most recent prior work      new conditions;           difference.
                and states precisely        differences from prior
                what is different.          work stated clearly.

T2 Method        Specified precisely        Sound and well            Understandable but       Vague, or technically
design and       enough to                  motivated; minor gaps     under-specified, or      flawed in a way that
technical        re-implement from the      in specification or       some choices             invalidates the claims.
soundness (2)    paper alone (equations,    justification that do     unjustified; a technical
                 algorithm or               not undermine the         error that does not
                 pseudo-code); every        claims.                   invalidate the main
                 design choice                                        claim.
                 motivated;
                 assumptions stated;
                 derivations and proofs
                 correct; cost discussed
                 where relevant.

T3               Explicit research          Questions and             Experiments not tied     No coherent
Experimental     questions or               experiments linked;       to stated questions;     experimental plan;
design (1)       hypotheses, each           reasonable baselines      weak or few baselines;   comparisons that
                 mapped to an               and at least one          no ablation.             cannot support the
                 experiment; the            ablation; small                                    claims.
                 strongest relevant         omissions.
                 baselines; ablations
                 that isolate each
                 component; justified
                 metrics and datasets;
                 protocol fixed before
                 looking at test results.




                                                         5

<PARSED TEXT FOR PAGE: 6 / 9>

Course code – Deep Learning Research Paper Project                                                           Semester


Implementation and results (4 marks)

Criterion       4 – Main-track bar          3 – Workshop bar         2 – Course level           1 – Poor

I1 Implemen-    Repository runs from        Runs with minor fixes;   Code present but           Code missing, does not
tation and      the README in a             most details reported;   incomplete or              run, or does not match
reproducibil-   clean environment; one      one or two results       undocumented; key          the paper.
ity (1)         command per table or        hard to regenerate.      details
                figure; seeds, configs                               (hyperparameters,
                and environment file;                                splits) missing.
                hyperparameters, data
                splits and compute
                (hardware, hours)
                reported in the paper;
                readable code.

I2              Baselines tuned with        Fair comparisons and     Single runs, or baseline   Unfair comparisons,
Experimental    the same budget as          multiple seeds; minor    numbers copied from        test-set leakage, or
rigor (2)       the method; at least 3      issues (one baseline     papers under different     results that cannot
                seeds (or a justified       under-tuned, spread      settings; ablations        support any claim.
                alternative) with mean      missing in one table).   partial.
                ± std or confidence
                intervals; significance
                tested where
                differences are small;
                clean
                train/validation/test
                separation with no
                tuning on test;
                ablations run and
                reported.

I3 Results      Every claim in the          Claims mostly            Results reported           Claims overstated or
analysis (1)    abstract and                supported; some          without analysis (“the     contradicted by the
                introduction backed by      analysis beyond the      table shows X is           paper’s own results; no
                a specific result;          tables; limitations      better”); generic          limitations.
                explains why the            stated.                  limitations.
                method works or fails
                (error analysis,
                qualitative examples,
                failure cases); specific,
                honest limitations;
                negative results
                reported.




                                                          6

<PARSED TEXT FOR PAGE: 7 / 9>

Course code – Deep Learning Research Paper Project                                                     Semester


Presentation and teamwork (2 marks)

Criterion         4 – Main-track bar       3 – Workshop bar        2 – Course level       1 – Poor

P1                Conference-talk         Clear and on time;       Understandable but     Hard to follow; major
Presentation      quality: a clear        minor issues in pacing   disorganised,          parts missing or
(1, team)         problem → idea →        or visuals.              text-heavy or over     unprepared.
                  evidence story;                                  time.
                  readable figures; on
                  time; every member
                  presents; slides
                  support the talk rather
                  than repeat the paper.

P2 Individual     Answers questions on     Answers most            Answers only partially; Cannot explain their
contribution      their own part and on    questions correctly;    contribution modest or own claimed work;
(1, per member)   the overall method       contribution            only partly confirmed. contribution not
                  correctly and            confirmed.                                      confirmed.
                  confidently; a
                  substantial
                  contribution,
                  confirmed by the
                  repository history and
                  peer evaluations.




7     How papers are reviewed

    1. Two graders (the professor and the TA) score every criterion independently, without seeing
       each other’s scores, using the review form (review_form/review_form.tex).
    2. A criterion’s level is the mean of the two graders’ levels. If they differ by more than one level,
       they discuss and agree on a level, as area chairs do. The total is rounded to the nearest 0.25.
    3. Each team receives a written review in conference format: summary, strengths, weaknesses,
       questions for the authors, limitations and ethics, scores and a readiness recommendation. The
       mock review in week 8 uses the same form.

    4. Rebuttal ( on / off ): within 5 days, a team may submit one page correcting factual errors
       in the review. Graders may revise their scores.


8     Submission readiness

The readiness recommendation follows from the levels the paper earns on the science criteria (T1–T3
and I1–I3), not from the total.


 Recommendation          Condition

 Main track              Every T and I criterion at level 3 or above, and T + I ≥ 7 of 8 marks (average
                         level 3.5 or more); R1 and R2 at level 3 or above.
 Workshop                Every T and I criterion at level 3 or above; R1 and R2 at level 3 or above.
 Not this cycle          Any T or I criterion below level 3. Revise and aim for the next deadline.


The recommendation informs the professor’s sign-off but does not replace it.




                                                         7

<PARSED TEXT FOR PAGE: 8 / 9>

Course code – Deep Learning Research Paper Project                                                  Semester


9     Venue-submission bonus (0–10, outside the 12)

 Component              How it is scored                                                            Points

 B1 Venue tier          Highest tier actually submitted to, counted once. Main track of an          0/3/6
                        eligible venue = 6; official workshop of an eligible venue = 3.

 B2 Submission          Scored at sign-off. 3 = fully compliant with the venue’s rules and           0–3
 quality                judged competitive for acceptance; 2 = compliant, with weaknesses
                        reviewers will likely raise; 1 = compliant but unlikely to be accepted,
                        still useful for real reviews; 0 = desk-rejected for format, anonymity or
                        page-limit violations.

 B3 Acceptance          Accepted (main track, ACL Findings, or workshop), with the decision          0–1
                        arriving before the grade deadline.

 Maximum                Main track 6 + 3 + 1 = 10; workshop 3 + 3 + 1 = 7.                            10


Eligible venues. Machine learning: NeurIPS, ICML, ICLR. NLP: ACL, EMNLP, NAACL (through
ACL Rolling Review). Vision: CVPR, ICCV, ECCV. General AI: AAAI, IJCAI. Official workshops
co-located with any of these also count. Any other venue needs the professor’s approval in advance.
Posting a preprint on arXiv alone is not a submission.
Rules.

    • Professor sign-off is required before submitting. The professor reviews the anonymised
      version (this sets B2) and is listed as a co-author. The TA is also listed if they contributed
      substantially. Submitting without sign-off earns no bonus.
    • Author order and list. Students first, in an order the team agrees on by contribution; the
      professor last. Most venues do not allow authors to be added or removed after the deadline, so
      settle the list before submitting.
    • Proof of submission. Send the TA the submission ID (OpenReview, CMT or Softconf), the
      confirmation email and the PDF exactly as submitted. That PDF must be substantially the
      paper graded in this course.
    • Window. From the start of the project until the grade deadline, date . A paper rejected
      from a main track and then submitted to a workshop counts once, at its highest tier.
    • Venue policies apply: dual submission (archival versus non-archival workshops), anonymity,
      LLM use, code of ethics and any reviewing duties. Some venues require at least one author of
      each submission to serve as a reviewer.
    • If accepted, most venues require at least one author to register, and many require the paper
      to be presented in person. Travel and registration funding: department policy .


10     Integrity and penalties

    • Fabricated or manipulated results: 0 on every T and I criterion, no bonus, and referral
      under the university’s academic-integrity policy.
    • Invented or misattributed references (including ones generated by an LLM): 0 on R2 and
      T1, and no bonus.
    • Plagiarism of text or code without attribution: handled under the university’s policy.
    • Submitting to a venue without sign-off , or listing anyone as an author without their
      consent: no bonus.

                                                     8

<PARSED TEXT FOR PAGE: 9 / 9>

Course code – Deep Learning Research Paper Project                                          Semester


  • Over the page limit: pages beyond the limit are not read.

  • Late submission: late policy .


11    Pre-submission checklist

Course submission (week 12 )                         Venue submission

□ Compiles from the LaTeX source                     □ Professor sign-off obtained

□ Main text within 8 pages                         □ Built with \anonymoustrue: no names, affilia-
                                                   tions or acknowledgements; self-citations in the
□ Contributions listed at the end of the Introduc- third person
tion, each backed by a result
                                                   □ Code link anonymised (e.g. anony-
□ Limitations section written                      mous.4open.science)
□ Author Contributions with CRediT roles           □ Venue’s current template and page limit applied
□ LLM-Use Statement written                          (check the call for papers)
□ Every reference checked against its source         □ Venue checklist completed (e.g. NeurIPS paper
                                                     checklist, ACL Responsible NLP checklist)
□ At least 3 seeds, mean ± std reported
                                             □ Dual-submission policy checked
□ Reproducibility checklist (Appendix A) an-
swered                                       □ Every author has an OpenReview profile, if the
                                             venue uses OpenReview; create these early, since
□ Repository link works; README regenerates
                                             approval of new profiles can take up to about two
every table and figure; commit tagged
                                             weeks
□ Peer evaluation submitted by every member
                                             □ Reviewing duties for authors checked
                                                     □ Proof of submission sent to the TA




                                                 9